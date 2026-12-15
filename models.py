"""Model registry and client for AI video clipper.

Providers are talked to over three wire protocols:
  - openai_compat : POST {base}/chat/completions   (OpenAI, Groq, xAI, Mistral,
                    DeepSeek, Together, Ollama, any local OpenAI-compatible server)
  - anthropic     : POST {base}/messages          (Anthropic Messages API)
  - gemini        : POST {base}/models/{model}:generateContent
  - cohere        : POST {base}/chat               (Cohere API v1, best effort)
  - bedrock       : boto3 client                  (Amazon Nova; requires boto3)

All outbound hosts come from this registry, an operator-set loopback environment
variable, or an operator-configured custom endpoint (.custom_api.json).  API keys
are read from the environment or from that local file.  The web UI can store a
custom key exactly once (it is the only input the UI ever accepts) and the value
is never sent back to the browser and never leaves this process.

Model IDs move quickly in this industry.  IDs below are correct for the most
recent public offerings; if a provider renames a model, update the "model"
string here (and the UI label, if you like) and restart.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

DEFAULT_TIMEOUT = 90  # seconds


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MODELS: List[Dict[str, Any]] = [
    {
        "id": "openai-gpt-4o-mini",
        "company": "OpenAI",
        "model": "gpt-4o-mini",
        "kind": "openai_compat",
        "base": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "vision": True,
        "blurb": "Fast and cheap, strong at catchy hook lines.",
    },
    {
        "id": "anthropic-claude-3-5-sonnet",
        "company": "Anthropic",
        "model": "claude-3-5-sonnet-20241022",
        "kind": "anthropic",
        "base": "https://api.anthropic.com/v1",
        "key_env": "ANTHROPIC_API_KEY",
        "vision": True,
        "blurb": "Careful, specific feedback with concrete caption ideas.",
    },
    {
        "id": "google-gemini-1-5-flash",
        "company": "Google",
        "model": "gemini-1.5-flash",
        "kind": "gemini",
        "base": "https://generativelanguage.googleapis.com/v1beta",
        "key_env": "GEMINI_API_KEY",
        "vision": True,
        "blurb": "Very low cost, solid quick reads.",
    },
    {
        "id": "meta-llama-3-2-3b",
        "company": "Meta (via Groq)",
        "model": "meta-llama/llama-3.2-3b",
        "kind": "openai_compat",
        "base": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "vision": False,
        "blurb": "Fast lightweight Llama through Groq.",
    },
    {
        "id": "xai-grok-2-mini",
        "company": "xAI",
        "model": "grok-2-mini",
        "kind": "openai_compat",
        "base": "https://api.x.ai/v1",
        "key_env": "XAI_API_KEY",
        "vision": True,
        "blurb": "Good at punchy social-style copy.",
    },
    {
        "id": "mistral-small-3",
        "company": "Mistral AI",
        "model": "mistral-small-3.1",
        "kind": "openai_compat",
        "base": "https://api.mistral.ai/v1",
        "key_env": "MISTRAL_API_KEY",
        "vision": False,
        "blurb": "European open-weight favourite.",
    },
    {
        "id": "cohere-command-r",
        "company": "Cohere",
        "model": "command-r",
        "kind": "cohere",
        "base": "https://api.cohere.ai/v1",
        "key_env": "COHERE_API_KEY",
        "vision": False,
        "blurb": "Concise, grounded summaries (API v1; best effort).",
    },
    {
        "id": "deepseek-chat",
        "company": "DeepSeek",
        "model": "deepseek-chat",
        "kind": "openai_compat",
        "base": "https://api.deepseek.com/v1",
        "key_env": "DEEPSEEK_API_KEY",
        "vision": False,
        "blurb": "Strong reasoning at low cost.",
    },
    {
        "id": "alibaba-qwen-2-5-7b",
        "company": "Alibaba (via Together)",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "kind": "openai_compat",
        "base": "https://api.together.xyz/v1",
        "key_env": "TOGETHER_API_KEY",
        "vision": False,
        "blurb": "Popular open Qwen model via Together.",
    },
    {
        "id": "amazon-nova-micro",
        "company": "Amazon (Bedrock)",
        "model": "amazon.nova-micro-v1.0",
        "kind": "bedrock",
        "base": "",
        "key_env": "AWS_BEDROCK",  # presence flag only; real creds come from AWS_*
        "vision": False,
        "blurb": "Requires boto3 and AWS credentials.",
    },
]

# Aliases: model "id" -> key to look up the env var for its auth header.
OPENAI_COMPAT_BY_ENV = {
    "OPENAI_API_KEY": "Bearer {key}",
    "GROQ_API_KEY": "Bearer {key}",
    "XAI_API_KEY": "Bearer {key}",
    "MISTRAL_API_KEY": "Bearer {key}",
    "DEEPSEEK_API_KEY": "Bearer {key}",
    "TOGETHER_API_KEY": "Bearer {key}",
}

# All env vars we will ever read.  Operators set these in the shell or .env.
# The web UI only ever sees *whether* each is set, never its value.
KNOWN_KEY_ENVS = set(OPENAI_COMPAT_BY_ENV) | {"ANTHROPIC_API_KEY", "GEMINI_API_KEY", "COHERE_API_KEY"}

# ---------------------------------------------------------------------------
# Custom API model (operator-configured endpoint + key)
#
# Stored in an optional "<this dir>/.custom_api.json" file.
#   { "endpoint": "https://...",  "model": "my-model",  "key": "sk-..." }
# The route that writes it (POST /api/custom-key in app.py) stores the key
# from the browser exactly once so a session needs no key handling afterwards;
# jobs run server-side with the saved key.  The UI only ever sees whether the
# file is present (custom_configured()) - never the endpoint or the key value.
# ---------------------------------------------------------------------------

CUSTOM_API_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".custom_api.json")


def load_custom_api() -> Optional[Dict[str, str]]:
    """Return the saved custom config {endpoint, model, key}, or None."""
    try:
        with open(CUSTOM_API_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:  # noqa: BLE001 - corrupt file: don't crash the app
        print(f"custom_api: ignoring unreadable {CUSTOM_API_PATH}: {exc}", flush=True)
        return None
    if isinstance(data, dict) and data.get("endpoint") and isinstance(data.get("key"), str) and data.get("key"):
        return {"endpoint": str(data["endpoint"]).rstrip("/"), "model": str(data.get("model") or "").strip(), "key": data["key"]}
    return None


def save_custom_api(cfg: Dict[str, str]) -> None:
    """Persist {endpoint, model, key} chmod 0600 atomically (tmp + os.replace)."""
    d = os.path.dirname(CUSTOM_API_PATH)
    tmp = os.path.join(d, ".custom_api.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, CUSTOM_API_PATH)


def custom_configured() -> bool:
    return load_custom_api() is not None


def custom_model() -> Optional[Dict[str, Any]]:
    """OpenAI-compatible cfg for the saved custom endpoint, or None.

    The custom api is a user-supplied server that talks the OpenAI wire protocol
    ({endpoint}/chat/completions), which is what nearly all hosted open-weight
    and compatibility layers speak.  The key is applied in _headers()."""
    data = load_custom_api()
    if not data:
        return None
    return {
        "id": "custom-api",
        "company": "Custom API",
        "model": data["model"] or None,  # some servers ignore / unmarshal
        "base": data["endpoint"],
        "kind": "custom",
        "key_env": "CUSTOM_API_KEY",  # not an env var: resolved from the store in _headers
        "vision": False,
        "blurb": "Your own endpoint + key, OpenAI-compatible chat/completions.",
    }


def is_configured(env_key: str) -> bool:
    if env_key == "AWS_BEDROCK":
        return bool(os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"))
    if env_key == "CUSTOM_API_KEY":
        return custom_configured()
    return bool(os.environ.get(env_key))
    if env_key == "AWS_BEDROCK":
        return bool(os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"))
    return bool(os.environ.get(env_key))


def configured() -> List[Dict[str, Any]]:
    out = []
    for m in MODELS:
        out.append({**m, "configured": is_configured(m["key_env"])})
    return out


def get_model(model_id: str) -> Optional[Dict[str, Any]]:
    for m in MODELS:
        if m["id"] == model_id:
            return m
    return None


def get_model_by_key(key_env: str) -> Optional[Dict[str, Any]]:
    """Find the first registry model configured from a specific env var (e.g. OPENAI_API_KEY)."""
    for m in MODELS:
        if m["key_env"] == key_env:
            return dict(m)
    return None


JUDGE_SYSTEM = (
    "You are a short-form video analyst for a creator tool. You are given frames from "
    "one candidate clip plus audio statistics and a heuristic breakdown. Judge how "
    "likely the clip is to stop a viewer scrolling and get shared (viral potential) "
    "for platforms like TikTok, Reels and Shorts.\n"
    "Reply with ONE JSON object only, exactly these keys:\n"
    '{"score": <int 1-100>, "rationale": "<2-3 sentences>", '
    '"caption": "<one ready-to-post caption under 180 characters>", '
    '"hashtags": ["<3-6 hashtags>"], "attention_grabber": "<first 2 seconds hook tip or null>", '
    '"platform_tips": ["<1-3 tips>"]}\n'
    "Do not wrap the JSON in markdown. No commentary outside the JSON."
)


def load_dotenv() -> None:
    """Minimal .env reader: KEY=VALUE lines, no expansion, no shell, no eval."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip("'\"").strip()
                if key and key not in os.environ:
                    os.environ.setdefault(key, value)
    except FileNotFoundError:
        pass


# ---------------------------------------------------------------------------
# Request builders (each returns (url, headers, body))
# ---------------------------------------------------------------------------


def _headers(kind: str, key_env: str) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if kind == "custom":
        data = load_custom_api()
        if not data:
            raise RuntimeError("No custom API endpoint/key configured.")
        headers["Authorization"] = f"Bearer {data['key']}"
    elif kind == "anthropic":
        headers["x-api-key"] = os.environ[key_env]
        headers["anthropic-version"] = "2023-06-01"
    elif kind == "gemini":
        headers["x-goog-api-key"] = os.environ[key_env]
    elif kind == "cohere":
        headers["Authorization"] = f"Bearer {os.environ[key_env]}"
    elif key_env in OPENAI_COMPAT_BY_ENV:
        headers["Authorization"] = OPENAI_COMPAT_BY_ENV[key_env].format(key=os.environ[key_env])
    return headers


def _text_payload(model: Dict[str, Any], user_text: str) -> Dict[str, Any]:
    if model["kind"] == "anthropic":
        return {
            "model": model["model"],
            "max_tokens": 800,
            "temperature": 0.4,
            "system": JUDGE_SYSTEM,
            "messages": [{"role": "user", "content": [{"type": "text", "text": user_text}]}],
        }
    if model["kind"] == "gemini":
        return {
            "contents": [{"role": "user", "parts": [{"text": JUDGE_SYSTEM + "\n\n" + user_text}]}],
        }
    if model["kind"] == "cohere":
        return {"model": model["model"], "message": JUDGE_SYSTEM + "\n\n" + user_text, "temperature": 0.4}
    # openai_compat and all local endpoints
    payload = {
        "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user_text}],
        "max_tokens": 800,
        "temperature": 0.4,
    }
    if model.get("model"):
        payload["model"] = model["model"]
    return payload


def _with_frames(model: Dict[str, Any], payload: Dict[str, Any], frame_b64: List[str]) -> Dict[str, Any]:
    """Merge base64 JPEG frames into a payload the model can see."""
    kind = model["kind"]
    if kind == "anthropic":
        existing = payload["messages"][0]["content"]
        text_block = existing[0] if existing else {"type": "text", "text": ""}
        blocks = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}}
            for b in frame_b64
        ]
        blocks.append(text_block)  # text must stay in the content blocks
        payload["messages"][0]["content"] = blocks
        return payload
    if kind == "gemini":
        parts = payload["contents"][0]["parts"]  # text already the first part
        for b in frame_b64:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b}})
        return payload
    # openai_compat family
    content = [{"type": "text", "text": payload["messages"][1]["content"]}]
    for b in frame_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
    payload["messages"][1]["content"] = content
    return payload


# ---------------------------------------------------------------------------
# Bedrock (Amazon Nova) via boto3 - optional dependency
# ---------------------------------------------------------------------------

BEDROCK_PROMPT = (
    f"<role>{JUDGE_SYSTEM}</role>\nYou are analysing a short video clip."
)


def _call_bedrock(model_cfg: Dict[str, Any], user_text: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    try:
        import boto3  # noqa: F401  (intentional lazy import: boto3 is optional)
    except ImportError as exc:
        raise RuntimeError("Amazon Bedrock needs 'pip install boto3' in the venv.") from exc
    runtime = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))
    body = json.dumps({
        "modelId": model_cfg["model"],
        "inferenceConfig": {"maxTokens": 800, "temperature": 0.4},
        "messages": [{"role": "user", "content": [{"type": "text", "text": user_text}]}],
    }).encode("utf-8")
    resp = runtime.invoke_model(modelId=model_cfg["model"], body=body)
    raw = resp["body"].read().decode("utf-8", "replace")
    try:
        return json.loads(raw).get("output", {}).get("message", {}).get("content", raw)
    except Exception:
        return raw


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def request_judgement(
    model_cfg: Dict[str, Any],
    user_text: str,
    frame_b64: Optional[List[str]] = None,
    timeout: int = DEFAULT_TIMEOUT,
    use_frames: bool = True,
) -> Dict[str, Any]:
    """Call one configured model; return a normalised dict with .error on failure."""
    model_cfg = dict(model_cfg)
    try:
        if model_cfg["kind"] == "bedrock":
            text = _call_bedrock(model_cfg, user_text, timeout=timeout)
        else:
            url = model_cfg["base"] + (
                f"/models/{model_cfg['model']}:generateContent"
                if model_cfg["kind"] == "gemini"
                else "/chat" if model_cfg["kind"] == "cohere"
                else "/messages" if model_cfg["kind"] == "anthropic"
                else "/chat/completions"
            )
            headers = _headers(model_cfg["kind"], model_cfg["key_env"])
            payload = _text_payload(model_cfg, user_text)
            if use_frames and model_cfg.get("vision") and frame_b64:
                payload = _with_frames(model_cfg, payload, frame_b64)
            text = _http_post(url, headers, payload, timeout)

        parsed = parse_json_verdict(text)
        return {"ok": True, "raw": text[:4000], **parsed}
    except Exception as exc:  # noqa: BLE001  - every failure becomes a user-facing message
        return {"ok": False, "error": f"{model_cfg['company']}: {type(exc).__name__}: {exc}"}


def _http_post(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int) -> str:
    import requests  # imported here so this module imports even if requests is missing

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    candidates = (
        data.get("choices", [{}])[0].get("message", {}).get("content")
        or data.get("candidates", [{}])[0].get("message", {}).get("content")
        or data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text")
        or data.get("text")
        or data.get("message")
    )
    if isinstance(candidates, list):  # anthropic may return content as a list of blocks
        candidates = "".join(
            c.get("text", "") if isinstance(c, dict) else str(c) for c in candidates
        )
    if not isinstance(candidates, str):
        candidates = json.dumps(data)[:4000]
    return candidates


# ---------------------------------------------------------------------------
# Verdict parsing (lenient: never let a model response crash the request)
# ---------------------------------------------------------------------------


def parse_json_verdict(text: str) -> Dict[str, Any]:
    if isinstance(text, dict):
        if "error" in text or "score" in text:
            return dict(text)
        text = json.dumps(text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    m = re.search(r"\"score\"\s*:\s*(\d{1,3})", text)
    score = int(m.group(1)) if m else None
    return {"score": score, "rationale": text[:2000]}


def ollama_models(port: int = 11434, timeout: int = 5) -> List[str]:
    """List models visible to a local Ollama server (loopback only, by construction)."""
    import requests

    try:
        tags = requests.get(f"http://127.0.0.1:{port}/api/tags", timeout=timeout).json()
        names = tags.get("models", [])
        if names:
            return sorted(str(n) for n in names)
        resp = requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=timeout)
        return sorted(m.get("id", m.get("model", "?")) for m in resp.json().get("data", []))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Ollama at 127.0.0.1:{port} not reachable: {exc}")


def is_loopback(url: str) -> bool:
    """Only loopback URLs are allowed for 'local' providers (anti-SSRF)."""
    return url.startswith("http://127.0.0.1") or url.startswith("http://localhost")
