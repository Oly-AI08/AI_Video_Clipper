"""Video pipeline: probing, scene analysis, clip extraction, virality ranking.

Everything here shells out to the ffmpeg binary bundled with imageio-ffmpeg
(as a subprocess with a fixed argv list - no shell interpolation).  We probe
with `ffprobe` if available, otherwise parse `ffmpeg -i` output.

Clip durations are enforced in *frames*: the user asks for 10-60 seconds, we
convert using the video's real frames-per-second and round to a whole number of
frames, then pass the exact frame count to ffmpeg with `-frames:v`, so the
output duration is exact (e.g. 10.000s at 30fps = 300 frames).
"""

from __future__ import annotations

import base64
import glob
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import imageio_ffmpeg
    _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # noqa: BLE001
    _FFMPEG = shutil.which("ffmpeg") or "ffmpeg"

FPS_FALLBACK = 30.0

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(PROJECT_DIR, "uploads")
CLIPS_DIR = os.path.join(PROJECT_DIR, "clips")
for _d in (UPLOAD_DIR, CLIPS_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Format tables
# ---------------------------------------------------------------------------

IMPORT_FORMATS = [
    {"ext": "mp4",   "name": "MP4 (H.264)",             "mime": "video/mp4"},
    {"ext": "mov",   "name": "MOV (H.264/H.265)",       "mime": "video/mp4"},
    {"ext": "m4v",   "name": "M4V",                     "mime": "video/mp4"},
    {"ext": "webm",  "name": "WebM (VP9/H.264)",        "mime": "video/webm"},
    {"ext": "mkv",   "name": "MKV (H.264/H.265)",       "mime": "video/mp4"},
    {"ext": "avi",   "name": "AVI (MPEG-4)",            "mime": "video/avi"},
    {"ext": "mpeg",  "name": "MPEG (MPEG-1/2)",         "mime": "video/mpeg"},
    {"ext": "mpg",   "name": "MPG (MPEG-1/2)",          "mime": "video/mpeg"},
    {"ext": "flv",   "name": "FLV (Flash Video)",       "mime": "video/x-flv"},
    {"ext": "wmv",   "name": "WMV (Windows Media)",     "mime": "video/x-ms-wmv"},
]
EXPORT_FORMATS = [
    {"id": "mp4",     "label": "MP4 (H.264 / most compatible)",      "args": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]},
    {"id": "webm",    "label": "WebM (VP8, web-friendly)",             "args": ["-c:v", "libvpx", "-b:v", "2M", "-c:a", "libvorbis", "-b:a", "128k"]},
    {"id": "gif",     "label": "GIF (loopable meme format)",          "args": ["-vf", "fps=12,scale=480:-1", "-c:v", "gif"]},
    {"id": "mov",     "label": "MOV (H.265 / Apple ecosystem)",       "args": ["-c:v", "libx265", "-crf", "28"]},
    {"id": "mkv",     "label": "MKV (container, all codecs)",         "args": ["-c:v", "libx264", "-pix_fmt", "yuv420p"]},
    {"id": "avi",     "label": "AVI (MPEG-4)",                        "args": ["-c:v", "mpeg4", "-q:v", "3"]},
    {"id": "mpeg",    "label": "MPEG-2 (legacy)",                     "args": ["-c:v", "mpeg2video", "-q:v", "3"]},
    {"id": "flv",     "label": "FLV (H.264/MP3, legacy)",               "args": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "mp3", "-b:a", "128k"]},
    {"id": "wmv",     "label": "WMV (Windows Media Video)",              "args": ["-c:v", "msmpeg4v2", "-q:v", "3"]},
    {"id": "jpg",     "label": "JPG (poster frame)",                  "args": ["-c:v", "mjpeg", "-frames:v", "1"]},
]
AUDIO_TRACK_MIN_RMS = 1e-4

STATIC_DIR = os.path.join(PROJECT_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# ffmpeg helpers
# ---------------------------------------------------------------------------


def run_ffmpeg(args: List[str], timeout: int = 600) -> Tuple[int, str, str]:
    """Run ffmpeg with an explicit argv list. No shell involved."""
    proc = subprocess.run(
        [_FFMPEG, "-hide_banner", "-y", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def has_ffmpeg() -> bool:
    try:
        return os.path.exists(_FFMPEG) and os.access(_FFMPEG, os.X_OK)
    except Exception:  # noqa: BLE001
        return False


def _parse_duration(text: str) -> Optional[float]:
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = re.search(r"duration\s*=\s*(\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else None


def probe(path: str) -> Dict[str, Any]:
    """Return duration (s), width, height, fps, has_audio for a video file."""
    info: Dict[str, Any] = {
        "duration": None, "width": 0, "height": 0, "fps": FPS_FALLBACK, "has_audio": False
    }
    ffprobe = os.path.join(os.path.dirname(_FFMPEG), "ffprobe")
    if os.path.exists(ffprobe):
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-print_format", "json",
             "-show_streams", "-show_format", path],
            capture_output=True, text=True, timeout=120,
        )
        if proc.returncode == 0:
            try:
                data = json.loads(proc.stdout)
                dur = data.get("format", {}).get("duration")
                if dur:
                    info["duration"] = float(dur)
                for st in data.get("streams", []):
                    if st.get("codec_type", "").startswith("video"):
                        info["width"] = int(st.get("width") or 0)
                        info["height"] = int(st.get("height") or 0)
                        rate = st.get("avg_frame_rate") or st.get("r_frame_rate")
                        if rate:
                            try:
                                info["fps"] = float(rate)
                            except ValueError:
                                pass
                    elif st.get("codec_type", "").startswith("audio"):
                        info["has_audio"] = True
            except json.JSONDecodeError:
                pass
    if not info["duration"]:
        # last resort: probe via ffmpeg (duration in output of `-i`)
        rc, _, err = run_ffmpeg(["-i", path])
        info["duration"] = _parse_duration(err or "")
        if not info["fps"] or info["fps"] == FPS_FALLBACK:
            m = re.search(r"(\d+(?:\.\d+)?)\s*fps", err or "")
            if m:
                info["fps"] = float(m.group(1))
        info["has_audio"] = info["has_audio"] or bool(
            re.search(r"Audio:|aac|mp3|opus|flac", err or "", re.IGNORECASE)
        )
    return info


def _safe(caption: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", caption or "clip").strip("_") or "clip"


def build_command(
    input_path: str,
    out_path: str,
    start_s: float,
    length_s: float,
    fps: float,
    fmt: Dict[str, Any],
    audio: bool,
) -> List[str]:
    """Assemble the ffmpeg argv list for one clip.

    duration is converted to a whole number of frames so the cut is exact.
    """
    frames = max(1, int(round(length_s * fps)))
    cmd = ["-ss", f"{start_s:.3f}", "-i", input_path, "-frames:v", str(frames)]
    # Audio: most formats take AAC; MPEG-1/2 take mp2; FLV and WebM carry their
    # own compliant audio codecs (mp3 / vorbis) inside "args".
    if audio and fmt["id"] not in ("gif", "jpg") and "-c:a" not in fmt["args"]:
        if fmt["id"] in ("mpeg",):
            cmd += ["-c:a", "mp2", "-b:a", "192k"]
        else:
            cmd += ["-c:a", "aac", "-ac", "1", "-ar", "44100", "-b:a", "128k"]
    elif audio is False or fmt["id"] in ("gif", "jpg"):
        cmd += ["-an"]
    cmd += fmt["args"]
    cmd += ["-r", f"{fps:.6f}"]
    cmd += ["-y", out_path]
    return cmd


def extract_clip(
    input_path: str,
    out_path: str,
    start_s: float,
    length_s: float,
    fps: float,
    fmt: Dict[str, Any],
    include_audio: bool,
) -> Dict[str, Any]:
    """Extract one clip. Returns {ok, path, bytes, error?}."""
    cmd = build_command(input_path, out_path, start_s, length_s, fps, fmt, include_audio)
    if not has_ffmpeg():
        return {"ok": False, "error": "ffmpeg binary not available"}
    try:
        rc, _, err = run_ffmpeg(cmd)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "ffmpeg timed out"}
    if rc == 0:
        return {"ok": True, "path": out_path, "bytes": os.path.getsize(out_path)}
    # webm fallback: if the primary VP8 attempt fails (e.g. flags rejected),
    # retry with plain VP8 settings and Vorbis audio.
    if fmt.get("id") == "webm":
        fb = dict(fmt)
        fb["args"] = ["-c:v", "libvpx", "-b:v", "1M", "-c:a", "libvorbis", "-b:a", "128k"]
        cmd = build_command(input_path, out_path, start_s, length_s, fps, fb, include_audio)
        try:
            rc, _, err = run_ffmpeg(cmd)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "ffmpeg timed out"}
        if rc == 0:
            return {"ok": True, "path": out_path, "bytes": os.path.getsize(out_path)}
    return {"ok": False, "error": err[-500:]}


def extract_audio(input_path: str, out_path: str) -> Dict[str, Any]:
    cmd = ["-i", input_path, "-vn", "-acodec", "mp3", "-b:a", "128k", "-y", out_path]
    if not has_ffmpeg():
        return {"ok": False, "error": "ffmpeg binary not available"}
    rc, _, err = run_ffmpeg(cmd)
    if rc != 0:
        return {"ok": False, "error": err[-500:]}
    return {"ok": True, "path": out_path, "bytes": os.path.getsize(out_path)}


# ---------------------------------------------------------------------------
# Thumbnails & frames (for the browser and for vision models)
# ---------------------------------------------------------------------------


def extract_still(path: str, t: float, out_path: str) -> bool:
    cmd = ["-ss", f"{t:.3f}", "-i", path, "-frames:v", "1", "-vf",
           "scale='min(640,iw)':-2", "-q:v", "6", "-y", out_path]
    rc, _, _ = run_ffmpeg(cmd)
    return rc == 0 and os.path.exists(out_path)


def extract_frames_b64(path: str, times: List[float], max_w: int = 768) -> List[str]:
    """Extract frames as base64 JPEGs for vision models. Best effort."""
    out = []
    for i, t in enumerate(times):
        tmp = os.path.join(STATIC_DIR, f"_frame_{int(time.time())}_{i}.jpg")
        if extract_still(path, t, tmp):
            with open(tmp, "rb") as fh:
                out.append(base64.b64encode(fh.read()).decode("ascii"))
            try:
                os.remove(tmp)
            except OSError:
                pass
    return out


# ---------------------------------------------------------------------------
# Scene analysis (local heuristics)
# ---------------------------------------------------------------------------


def analyze_scenes(path: str, full_dur: float) -> List[Dict[str, Any]]:
    """Scene boundaries from luma differences on decimated frames.

    Returns a list of {t, change} at 1 fps.  `change` is a 0-1 novelty measure
    (1.0 = an abrupt visual jump like a cut).  Purely heuristic - good enough
    for "high energy" ranking, and always runs even if the LLM disagrees.
    """
    if not has_ffmpeg():
        return []
    tag = f"_probe_{int(time.time())}"
    probe_pattern = os.path.join(STATIC_DIR, f"{tag}_%03d.jpg")
    n_frames = min(600, max(1, int(full_dur)))  # cap so pathological files can't flood disk
    cmd = ["-i", path, "-vf", "scale=160:-2,fps=1", "-frames:v", str(n_frames),
           "-f", "image2", "-y", probe_pattern]
    rc, _, _ = run_ffmpeg(cmd)
    if rc != 0:
        return []
    names: List[str] = []
    try:
        names = sorted(glob.glob(os.path.join(STATIC_DIR, f"{tag}_*.jpg")))
        if not names:
            return []
        changes: List[Dict[str, Any]] = []
        prev = None
        for name in names:
            t = int(os.path.basename(name).rsplit("_", 1)[-1].split(".")[0])
            img = _load_gray(name)
            if img is None or prev is None:
                prev = img
                continue
            d = float(np.mean(np.abs(img.astype(np.int16) - prev.astype(np.int16))) / 255.0)
            changes.append({"t": t, "change": d})
            prev = img
        return changes
    finally:
        for name in names:
            try:
                os.remove(name)
            except OSError:
                pass


def _load_gray(path: str) -> Optional[np.ndarray]:
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    except Exception:  # noqa: BLE001
        return None


def _load_audio_mono(path: str, max_frames: int = 4000) -> Optional[np.ndarray]:
    try:
        import soundfile as sf
    except ImportError:
        return None
    dmp = os.path.join(STATIC_DIR, f"_audio_{int(time.time())}.wav")
    try:
        rc, _, _ = run_ffmpeg(["-i", path, "-ac", "1", "-ar", "16000", "-y", dmp])
        if rc != 0:
            return None
        data, _ = sf.read(dmp, always_2d=False)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if data.size > max_frames * 256:
            idx = np.linspace(0, data.size - 1, max_frames * 256).astype(np.int64)
            data = data[idx]
        return data
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            os.remove(dmp)
        except OSError:
            pass


def audio_stats(path: str) -> Dict[str, Any]:
    """Cheap audio energy stats (used in virality heuristics)."""
    data = _load_audio_mono(path)
    if data is None or data.size < 2:
        return {"present": False, "rms": 0.0, "peak": 0.0, "silence_ratio": 1.0}
    rms = float(np.sqrt(np.mean(data ** 2)))
    peak = float(np.max(np.abs(data)))
    frame = 800  # 50ms at 16kHz
    hop = 800
    steps = max(1, (data.size - frame) // hop)
    loud = 0
    for i in range(steps):
        seg = data[i * hop : i * hop + frame]
        if np.sqrt(np.mean(seg ** 2)) > AUDIO_TRACK_MIN_RMS:
            loud += 1
    return {
        "present": True,
        "rms": rms,
        "peak": peak,
        "silence_ratio": 1.0 - loud / steps,
    }


# ---------------------------------------------------------------------------
# Softmax helper
# ---------------------------------------------------------------------------


def softmax(x: List[float], temperature: float = 1.0) -> List[float]:
    x = np.asarray(x, dtype=float) / temperature
    x = x - x.max()
    e = np.exp(x)
    return (e / e.sum()).tolist()


# ---------------------------------------------------------------------------
# Virality ranking (the honest, documented heuristic)
# ---------------------------------------------------------------------------


def rank_clips_heuristic(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rank clips 0-100 for viral potential using *documented* signals.

    This is not magic - no one can reliably* predict virality.  What we CAN do is
    rank on measurable "hook" signals used by short-form analytics:

      * visual novelty inside the first 2s     (is the open a hook?)
      * scene-change density                   (keeps eyes on screen)
      * audio energy (non-silence) + peak      (voice/music drives completion)
      * pace: values that trend toward ~0.3-0.7 novelty (mid-paced loops)
      * penalty for pure-still openings
      * BONUS only when a sentence of speech is detected (silence_ratio low)

    The LLM judges (when selected) overlay a qualitative pass on the same clip
    and can adjust within a band; the heuristic keeps results deterministic.
    """
    if not candidates:
        return []
    raw = []
    for c in candidates:
        as_, apeak = c.get("audio", {}).get("rms", 0.0), c.get("audio", {}).get("peak", 0.0)
        sc = c.get("scenes", [])
        if sc:
            first2 = [s["change"] for s in sc if s["t"] <= 2.0] or [0.0]
            open_hook = float(np.mean(first2))  # 0-1
            density = float(np.mean([s["change"] for s in sc]))  # 0-1
            pace = 1.0 - abs(0.5 - density) * 1.5  # peak at ~0.33-0.67
        else:
            open_hook, density, pace = 0.3, 0.3, 0.7

        silent = c.get("audio", {}).get("silence_ratio", 1.0)
        audio_score = (1.0 - silent) * 0.7 + min(1.0, apeak * 4) * 0.3
        if c.get("audio", {}).get("present"):
            audio_score = audio_score * 0.8 + 0.2  # having a track at all is a bonus

        length_penalty = 1.0 - abs(c["length_s"] - 30) / 60.0 * 0.3  # 15-45s sweet spot
        still_penalty = 0.75 if open_hook < 0.08 else 1.0

        score = (
            0.35 * open_hook + 0.25 * density + 0.2 * audio_score
            + 0.1 * pace + 0.1 * length_penalty
        ) * still_penalty
        c["heuristic_score"] = round(100 * float(np.clip(score, 0, 1)), 1)
        raw.append(c)

    raw.sort(key=lambda x: x["heuristic_score"], reverse=True)
    final = []
    for i, c in enumerate(raw):
        c["rank"] = i + 1
        final.append(c)
    return final


def default_llm_verdict(c: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "score": int(c["heuristic_score"]),
        "rationale": "Heuristic estimate only - no model selected or model unavailable.",
        "caption": f"Did you catch {c['length_s']}s of this? #clip #{c.get('rank', 1)}",
        "hashtags": ["clip", "viral", "foryou", "shorts"],
        "attention_grabber": None,
        "platform_tips": ["Post at peak hours", "Add on-screen captions"],
    }


def final_scores(candidates: List[Dict[str, Any]], verdicts: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Blend heuristic 0-100 with LLM verdict 0-100 (50/50 when both exist)."""
    blended = []
    for c in candidates:
        h = c.get("heuristic_score", 0.0)
        v = verdicts.get(c["id"], {}).get("score")
        if isinstance(v, (int, float)):
            v = float(np.clip(v, 0, 100))
            s = round(0.5 * h + 0.5 * v, 1)
        else:
            v = h
            s = h
        c["final_score"] = s
        c["model_score"] = v
        c["verdict"] = verdicts.get(c["id"]) or default_llm_verdict(c)
        blended.append(c)
    blended.sort(key=lambda x: x["final_score"], reverse=True)
    for i, c in enumerate(blended):
        c["rank"] = i + 1
    return blended
