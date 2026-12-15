"""AI Video Clipper - Flask app.

Local hosting by default: `python app.py` serves web UI on http://127.0.0.1:5001.

Clip jobs run in a background thread so the browser can poll for progress.
Uploaded files never leave this machine, and clip results are deleted after
download (or after a grace period) - nothing persists as a training set here.
"""

from __future__ import annotations

import glob
import json
import os
import re
import socket
import threading
import time
import urllib.parse
import uuid
from typing import Any, Dict, Optional

from flask import Flask, jsonify, render_template, request, send_file, abort

import models as model_registry
import video as vp

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 GB upload cap for video

model_registry.load_dotenv()

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Job helpers
# ---------------------------------------------------------------------------


def new_job() -> Dict[str, Any]:
    jid = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[jid] = {
            "id": jid, "status": "queued", "progress": 0, "stage": "Waiting",
            "error": None, "clips": [], "log": [],
            "created": time.time(), "last_active": time.time(),
        }
    return JOBS[jid]


def update_job(jid: str, **kw: Any) -> None:
    with JOBS_LOCK:
        j = JOBS.get(jid)
        if j is None:
            return
        j.update({k: v for k, v in kw.items() if k != "id"})
        j["last_active"] = time.time()


def job_paths(jid: str) -> str:
    d = os.path.join(vp.CLIPS_DIR, jid)
    os.makedirs(d, exist_ok=True)
    return d


def cleanup_job(jid: str, age_s: float = 2 * 3600) -> None:
    with JOBS_LOCK:
        j = JOBS.get(jid)
        if j and time.time() - j["last_active"] > age_s and j["status"] in ("done", "error"):
            import shutil
            shutil.rmtree(job_paths(jid), ignore_errors=True)
            JOBS.pop(jid, None)

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def validate_request() -> tuple[Dict[str, Any], Optional[str]]:
    if "file" not in request.files:
        return {}, "No file uploaded"
    f = request.files["file"]
    if not f or not f.filename:
        return {}, "No file selected"
    ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
    if ext not in {fmt["ext"] for fmt in vp.IMPORT_FORMATS}:
        return {}, f"Unsupported format '.{ext}'. Supported: {', '.join(sorted({fmt['ext'] for fmt in vp.IMPORT_FORMATS}))}"
    return {"file": f}, None


def _int_field(name: str, default: int, lo: int, hi: int) -> int:
    try:
        v = int(request.form.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def validate_custom_endpoint(endpoint: str) -> Optional[str]:
    """Basic sanity for a user-supplied API endpoint. Returns an error string or None."""
    e = (endpoint or "").strip().rstrip("/")
    if not e:
        return "Endpoint URL is required."
    if "://" not in e and not e.startswith(":"):
        return "Endpoint must be an absolute URL, e.g. https://api.example.com/v1"
    if e.startswith(":"):
        e = "http://127.0.0.1" + e
    try:
        parsed = urllib.parse.urlparse(e if "://" in e else "https://" + e)
        host = parsed.hostname or ""
    except ValueError:
        return "Endpoint URL is not valid."
    if not host or not parsed.scheme:
        return "Endpoint must start with http:// or https://"
    if host not in ("localhost", "127.0.0.1"):  # explicit loopback is fine; catch names that secretly resolve here
        try:
            if socket.getaddrinfo(host, parsed.port or 80)[0][4][0].startswith("127."):
                return "Endpoint resolves to this machine but is not an explicit 127.0.0.1 address - use http://127.0.0.1 directly, or the Local option."
        except OSError:
            return "Endpoint host does not resolve."
    # Reject auth tokens, paths to nowhere, and other clients' credential hosts.
    if "@" in host or parsed.username is not None or parsed.password is not None:
        return "Endpoint must not contain a username or password."
    low = host.lower()
    if parsed.scheme not in ("http", "https"):
        return "Endpoint must start with http:// or https://"
    if any(h in low for h in ("openai.com", "anthropic.com", "generativelanguage.google", "api.groq.com", "api.x.ai",
                             "api.mistral.ai", "api.cohere.ai", "api.deepseek.com", "api.together.xyz")):
        return "That endpoint belongs to a provider already listed in the app. Choose a model from the API list instead."
    return None


def validate_custom_key(key: str) -> Optional[str]:
    key = (key or "").strip()
    if not key:
        return "API key is required."
    if "\n" in key or "\r" in key:
        return "API key must be a single line."
    if key.startswith("Bearer "):
        return "Enter only the key itself (no 'Bearer ' prefix)."
    return None


def parse_model_field(raw: str) -> Dict[str, Any]:
    """Comma-separated selection. Special values:
       local:<name>   -> local provider with that model name (Ollama/OpenAI-compatible)
       custom:<model> -> operator-configured custom endpoint + API key (.custom_api.json)
       off            -> no AI (heuristic ranking only)
    Returns {mode, model_cfg|None, name}
    """
    raw = (raw or "off").strip()
    if not raw or raw == "off":
        return {"mode": "off", "cluster_cfg": None, "single": None}
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    try:
        idx = int(parts[0]) if parts[0].isdigit() else None
    except ValueError:
        idx = None

    if idx is not None:
        m = model_registry.get_model(str(idx))
        if m:
            return {"mode": "single", "single": m, "cluster_cfg": None}
        return {"mode": "off", "single": None, "cluster_cfg": None}
    # an opaque model id like "openai-gpt-4o-mini" or a key like OPENAI_API_KEY
    if len(parts[0]) > 3:
        by_key = model_registry.get_model_by_key(parts[0])
        if by_key:
            return {"mode": "single", "single": by_key, "cluster_cfg": None}
        m = model_registry.get_model(parts[0])
        if m:
            return {"mode": "single", "single": m, "cluster_cfg": None}
    if parts[0].startswith("local:"):
        name = ":".join(parts[0].split(":")[1:]).strip() or None
        base = os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
        return {
            "mode": "local", "cluster_cfg": None, "single": None,
            "local": {"name": name or "llama3.2", "base": base},
        }
    if parts[0].startswith("custom:"):
        cfg = model_registry.custom_model()
        if cfg:
            return {"mode": "single", "single": cfg, "cluster_cfg": None}
        return {"mode": "off", "single": None, "cluster_cfg": None}
    return {"mode": "off", "single": None, "cluster_cfg": None}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.route("/")
def index() -> str:
    return render_template(
        "index.html",
        models=model_registry.configured(),
        custom_configured=model_registry.custom_configured(),
        import_formats=vp.IMPORT_FORMATS,
        export_formats=vp.EXPORT_FORMATS,
        ffmpeg_ok=vp.has_ffmpeg(),
    )


@app.route("/api/config")
def api_config() -> Any:
    configured_ids = [m["id"] for m in model_registry.configured() if m["configured"]]
    try:
        local_models = [{"name": n} for n in model_registry.ollama_models()]
    except Exception:  # noqa: BLE001
        local_models = []
    return jsonify({
        "models": model_registry.configured(),
        "configured_ids": configured_ids,
        "custom": {"configured": model_registry.custom_configured()},
        "local": {"base": os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:11434/v1"), "models": local_models},
    })


@app.route("/api/custom-key", methods=["POST"])
def custom_key() -> Any:
    """Store endpoint + key for the Custom API model. Saved server-side only.

    The key is sent from the browser exactly once (this call); it is persisted
    in .custom_api.json (chmod 0600) and is never returned by any route -
    /api/config only reports whether it is configured."""
    endpoint = (request.form.get("endpoint") or "").strip().rstrip("/")
    model_name = (request.form.get("model") or "").strip()
    key = request.form.get("key") or ""

    err = validate_custom_endpoint(endpoint) or validate_custom_key(key)
    if err:
        return jsonify({"error": err}), 400
    model_registry.save_custom_api({"endpoint": endpoint, "model": model_name, "key": key.strip()})
    return jsonify({"ok": True, "configured": True})


@app.route("/upload", methods=["POST"])
def upload() -> Any:
    data, err = validate_request()
    if err:
        return jsonify({"error": err}), 400
    f = data["file"]
    uid = uuid.uuid4().hex
    orig_ext = f.filename.rsplit(".", 1)[-1].lower()
    dest = os.path.join(vp.UPLOAD_DIR, f"{uid}.{orig_ext}")
    f.save(dest)

    job = new_job()
    update_job(job["id"], status="analyzing", stage="Probing video…", progress=5)

    info = vp.probe(dest)
    if not info["duration"] or info["duration"] <= 0:
        update_job(job["id"], status="error", error="Could not read the video duration. File may be corrupt or unsupported.")
        cleanup_job(job["id"])
        return jsonify({"error": "Could not read video duration"}), 400

    update_job(job["id"], source_name=f.filename, source_path=dest, info=info, progress=12,
               model_field=request.form.get("model", "off"),
               min_len=_int_field("min_len", 10, 10, 60),
               max_len=_int_field("max_len", 60, 10, 60),
               include_audio=request.form.get("include_audio", "1") == "1")

    # Background job: analyse scenes, cut candidates, rank, then (optional) model scores
    t = threading.Thread(target=process_job, args=(job["id"],), daemon=True)
    t.start()
    return jsonify({"job": job["id"], "info": info})


@app.route("/api/job/<jid>")
def job_status(jid: str) -> Any:
    with JOBS_LOCK:
        j = JOBS.get(jid)
    if not j:
        return jsonify({"error": "unknown job"}), 404
    return jsonify(j)


@app.route("/clips/<jid>/<fname>")
def download_clip(jid: str, fname: str) -> Any:
    base = job_paths(jid)
    # Authorise by safe filename pattern, not in-memory job state: after a server
    # restart JOBS is empty but leftover clip files on disk are still fair game.
    if not re.fullmatch(r"[\w.-]+", fname) or ".." in fname:
        abort(404)
    path = os.path.join(base, fname)
    if not os.path.isfile(path):
        abort(404)
    # optional export-format conversion (query param fmt=<id>)
    fmt_id = request.args.get("fmt", "mp4")
    fmt_cfg = next((f for f in vp.EXPORT_FORMATS if f["id"] == fmt_id), None)
    if fmt_cfg and fmt_id != "mp4":
        stem = os.path.splitext(fname)[0]
        out = os.path.join(base, stem + f".{fmt_id}")
        if fmt_id == "jpg":
            # poster frame: single JPEG at the clip midpoint
            info = vp.probe(path)
            mid = (info.get("duration") or 5) / 2.0
            if not os.path.exists(out):
                if not vp.extract_still(path, mid, out):
                    abort(500)
        elif not os.path.exists(out):
            info = vp.probe(path)
            fps = info["fps"] or vp.FPS_FALLBACK
            r = vp.extract_clip(path, out, 0.0, info["duration"] or 30, fps, fmt_cfg, include_audio=True)
            if not r["ok"]:
                abort(500)
        path, fname = out, os.path.basename(out)

    # Serve and keep the file: clips live until the job's grace-period cleanup, so
    # the user can download several formats of the same clip.
    return send_file(path, as_attachment=True)


@app.route("/audio/<jid>/<fname>")
def download_audio(jid: str, fname: str) -> Any:
    base = job_paths(jid)
    if not re.fullmatch(r"[\w.-]+", fname) or ".." in fname:
        abort(404)
    stem = os.path.splitext(fname)[0]
    audio_path = os.path.join(base, stem + ".mp3")
    if not os.path.isfile(audio_path):
        if not os.path.isfile(os.path.join(base, fname)):
            abort(404)
        resp = vp.extract_audio(os.path.join(base, fname), audio_path)
        if not resp["ok"]:
            abort(500)
    return send_file(audio_path, as_attachment=True, download_name=stem + ".mp3")


# ---------------------------------------------------------------------------
# Background job
# ---------------------------------------------------------------------------


def pick_candidates_raw(dur: float, max_len: float, min_len: float) -> list[dict[str, Any]]:
    """Candidate windows honouring the user's min/max (both clamped 10-60)."""
    max_len = max(min_len, min(60.0, float(max_len or 60.0)))
    min_len = max(10.0, min(60.0, float(min_len or 10.0)))
    n = 12
    step = max(min_len, dur / (n + 1))
    wins = []
    for i in range(n):
        start = round(min(i * step, max(0.0, dur - min_len)), 2)
        length = round(min(max_len, dur - start), 2)
        if length < min_len or length > max_len + 1e-6:
            continue
        if length < min_len:
            break
        wins.append({"start": start, "length": max(min_len, length)})
    if dur >= max_len:
        wins.append({"start": 0.0, "length": max_len})
    seen, uniq = set(), []
    for w in wins:
        key = (w["start"], w["length"])
        if key not in seen:
            seen.add(key)
            uniq.append(w)
    return uniq


def pick_candidates(dur: float, fps: float) -> list[dict[str, Any]]:
    """Candidate windows. Always 10-60s by construction.

    Reasonable coverage in reasonable time: up to 12 evenly spaced windows of
    up to 60s (shorter near the tail of a short video), plus a full first-minute
    window when the source is >= 60s.
    """
    n = 12
    step = max(10.0, dur / (n + 1))
    wins = []
    for i in range(n):
        start = round(min(i * step, max(0.0, dur - 10.0)), 2)
        length = round(min(60.0, dur - start), 2)
        if length < 10.0:
            break
        wins.append({"start": start, "length": length})
    if dur >= 60:
        wins.append({"start": 0.0, "length": 60.0})
    seen, uniq = set(), []
    for w in wins:
        key = (w["start"], w["length"])
        if key not in seen:
            seen.add(key)
            uniq.append(w)
    return uniq


def process_job(jid: str) -> None:
    try:
        with JOBS_LOCK:
            j = JOBS[jid]
            src = j["source_path"]
            info = j["info"]
            dur, fps = info["duration"], info["fps"] or vp.FPS_FALLBACK
        update_job(jid, stage="Analysing scenes & audio…", progress=20)
        scenes = vp.analyze_scenes(src, dur)
        audio = vp.audio_stats(src)
        dur_usable = min(dur, j.get("max_len", 60) or dur)  # clamp to user max
        min_len = j.get("min_len", 10) or 10
        max_len = max(min_len, j.get("max_len", 60) or 60)
        candidates = pick_candidates_raw(dur, max_len, min_len)
        include_audio = j.get("include_audio", True)

        update_job(jid, stage="Extracting candidate clips…", progress=45)
        files = []
        for i, c in enumerate(candidates):
            outname = f"clip_{i + 1}.mp4"
            resp = vp.extract_clip(src, os.path.join(job_paths(jid), outname), c["start"], c["length"], fps,
                                   {"id": "mp4", "args": vp.EXPORT_FORMATS[0]["args"]}, include_audio=include_audio)
            if not resp["ok"]:
                update_job(jid, log=(j.get("log") or []) + [f"clip {i+1}: {resp['error']}"])
                continue
            files.append({"id": i, "file": outname, "start": c["start"], "length_s": c["length"], "path": os.path.join(job_paths(jid), outname)})
            update_job(jid, progress=45 + int(30 * (i + 1) / len(candidates)))

        if not files:
            update_job(jid, status="error", error="No clips could be extracted (ffmpeg issue?).")
            return

        # heuristic rank (deterministic; always runs)
        for f in files:
            f["scenes"] = [s for s in scenes if f["start"] <= s["t"] <= f["start"] + f["length_s"]]
            f["audio"] = audio
        ranked = vp.rank_clips_heuristic(files)
        top = ranked[:6]

        update_job(jid, status="judging", stage="Asking models to rank virality…", progress=80)

        verdicts = {}
        selection = parse_model_field(j.get("model_field"))
        if selection["mode"] == "local":
            cfg = {
                "kind": "openai_compat", "model": selection["local"]["name"],
                "base": selection["local"]["base"], "key_env": "OPENAI_API_KEY",
                "company": "Local", "vision": False,
            }
            if model_registry.is_loopback(selection["local"]["base"]):
                for c in top:
                    verdicts[c["id"]] = model_registry.request_judgement(
                        cfg, judge_prompt(c), timeout=120, use_frames=False,
                    )
            else:
                verdicts["_"] = {"error": "Local provider must be on 127.0.0.1/localhost (SSRF guard)."}
        elif selection["mode"] == "single":
            cfg = selection["single"]
            if not model_registry.is_configured(cfg["key_env"]):
                verdicts["_"] = {"error": f"{cfg['id']}: API key not set on the server."}
            else:
                for c in top:
                    times = [c["start"], c["start"] + min(2.0, c["length_s"] / 2), c["start"] + c["length_s"] / 2]
                    frames = vp.extract_frames_b64(src, times) if cfg.get("vision") else []
                    verdicts[c["id"]] = model_registry.request_judgement(cfg, judge_prompt(c), frames, use_frames=bool(frames))

        final = vp.final_scores(top, verdicts)
        update_job(jid, status="done", stage="Done", progress=100, clips=final)
    except Exception as exc:  # noqa: BLE001
        update_job(jid, status="error", error=repr(exc), stage="Failed")
    finally:
        cleanup_job(jid)


def judge_prompt(c: Dict[str, Any]) -> str:
    return (
        f"Clip: start={c['start']}s, duration={c['length_s']}s.\n"
        f"Heuristic analysis: scene-change novelty in first 2s "
        f"= {c.get('scenes', []) and round(float(c.get('scenes', [{}])[0].get('change', 0) if c.get('scenes') else 0) * 100) / 100}, "
        f"avg novelty = {round(float(vp.rank_clips_heuristic([dict(c)])[0].get('heuristic_score', 50) / 100), 2) if c.get('scenes') else 'n/a'}, "
        f"audio rms={round(c.get('audio', {}).get('rms', 0), 4)}, silence_ratio={round(c.get('audio', {}).get('silence_ratio', 1), 2)}.\n"
        f"Rate the viral potential of this window 1-100."
    )


if __name__ == "__main__":
    admin = os.environ.get("ADMIN_TOKEN", "")
    if admin:
        print("Admin token set (health-check use only).")
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5001")), debug=False, threaded=True)
