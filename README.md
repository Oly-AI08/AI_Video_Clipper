# AI Video Clipper

A self-hosted web app that imports a video, cuts the most promising 10–60 second
clips, ranks them by predicted virality, and lets you download each clip as video
or audio-only (MP3), in a choice of export formats.

Built with Flask + a bundled static ffmpeg binary — no system ffmpeg install needed.

## Quick start

```bash
cd /home/oly/ai-video-clipper
./.venv/bin/python app.py          # serves on http://127.0.0.1:5001
```

Open http://127.0.0.1:5001 in a browser.

## Model choices

- **No model** — heuristic-only ranking (always available).
- **API models** (server-side keys required): OpenAI (GPT-4o-mini), Anthropic
  (Claude 3.5 Sonnet), Google (Gemini 1.5 Flash), Meta (Llama 3.2 via Groq),
  xAI (Grok-2-mini), Mistral (small-3.1), Cohere (Command-R), DeepSeek
  (deepseek-chat), Alibaba (Qwen 2.5 via Together), Amazon (Nova via Bedrock).
- **Custom API** — your own endpoint + API key (OpenAI-compatible
  `/chat/completions`), saved server-side via the form under "Custom API" in the
  model dropdown.
- **Local**: any Ollama or OpenAI-compatible server on loopback (default
  `http://127.0.0.1:11434` — change with `LOCAL_BASE_URL`).

### API keys

Built-in models take keys from the environment only (never via the web UI):

```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GEMINI_API_KEY=...
GROQ_API_KEY=...
XAI_API_KEY=...
MISTRAL_API_KEY=...
COHERE_API_KEY=...
DEEPSEEK_API_KEY=...
TOGETHER_API_KEY=...
# Bedrock: AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_REGION (boto3)
```

These can be exported in your shell or placed in a `.env` file (python-dotenv is
not installed; use `set -a` / `export` in your shell, or modify `app.py`). The
Custom API key is the one exception: enter it once in the web UI's "Custom API"
form, which stores it server-side.

Local providers are restricted to loopback addresses as an SSRF guard. The Custom
API option stores its endpoint and key in `.custom_api.json` (chmod 0600) beside
`models.py`; the key is sent from the browser to the server exactly once and is
never returned to the browser, logged, or exposed in `/api/config`. Endpoints that
resolve to this machine (other than an explicit `127.0.0.1`) are rejected, and the
built-in providers' hosts are blocked as a "configure in the app instead" guard.
Delete the file to clear the stored key. If this folder is ever put under git,
add `.custom_api.json` to `.gitignore`.

## Formats

- **Import (10)**: MP4, MOV, M4V, WebM, MKV, AVI, MPEG, MPG, FLV, WMV
- **Export (10)**: MP4, WebM, GIF, MOV, MKV, AVI, MPEG, FLV, WMV, JPG (poster frame)
  - WebM uses VP8 + Vorbis; FLV uses H.264 + MP3 — the compliant codec combos for
    those containers, so converted files open correctly in players.

## Virality ranking

**This is a heuristic, not a guarantee.** Each clip gets a 0–100 score:

1. **Visual novelty** — scene-change detection across the clip (frames where the
   image changes sharply indicate hook potential). Higher = more cuts/hooks.
2. **Pace** — average scene-change strength; fast, punchy edits score higher.
3. **Audio energy** — RMS level and silence ratio; energetic, non-silent clips rank
   higher.
4. **Length penalty** — clips in the preferred 10–60 s band lose points as they
   approach the 60 s cap.
5. **Model blend** (optional) — when an API/local model is selected, its judgement
   of the same criteria is blended 50/50 with the heuristic.

The static 30 s test pattern used during development scores ~25/100 — correctly
low, since a test card has no real hooks. Real footage with cuts, motion and
energy will score higher.

## Clip rules

- Clips are chosen between your minimum and maximum length, both clamped to
  **10–60 seconds**.
- Extraction is frame-exact (`-frames:v`), so durations match what you asked for.

## Architecture

- `app.py` — Flask routes (including `POST /api/custom-key` to store the Custom
  API endpoint + key), upload handling, background job thread
- `models.py` — model registry, API adapters (OpenAI-compatible, Anthropic,
  Gemini, Cohere, Bedrock), local provider, verdict parsing
- `video.py` — ffmpeg helpers: probe, clip extraction, audio extraction, frame
  thumbnails, scene analysis, heuristic ranking
- `templates/index.html` — single-page UI
- Uploads and clips are kept on this machine; only frames (and only when a model
  is selected) are sent to a model provider. Clips are cleaned up ~2 h after the
  job finishes.

## Known limitations

- VP8-based WebM conversion is slower than MP4 (typically a few seconds for a
  30 s clip, not minutes like VP9 was).
- Virality scoring is an informed heuristic; there is no way to guarantee a clip
  will go viral.
- Only English is supported in the UI.
