# Open WebUI → OpenRouter Pipe

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Version](https://img.shields.io/badge/version-2.10.0-blue.svg)](https://github.com/rbb-dev/Open-WebUI-OpenRouter-pipe)
[![Open WebUI Compatible](https://img.shields.io/badge/Open%20WebUI-0.14.0%2B-green.svg)](https://openwebui.com/)

**520+ AI models. Chat, image, video, and live multi-model Fusion with full access to your knowledge bases and tools — all from your Open WebUI.**

GPT-6 Astra Pro, Claude Fable 5.1, Gemini 3.8, Grok 4.6 — the open-weight frontier too, with DeepSeek V4.1, Kimi K3 and GLM 5.3 — plus FLUX.2, GPT Image 2.5, Seedream 5.0, Riverflow, Sora 2, Veo 3.1, Kling v3 and Wan 3.0 for pictures and video. Text, images, and video generation through OpenRouter's unified API, plus live multi-model Fusion deliberation that runs inside your Open WebUI — panels that draw on your knowledge bases and tools, not just the open web. One key, one bill, every model that matters.

<p align="center">
  <img align="top" width="49%" alt="chat" src="https://github.com/user-attachments/assets/c937443b-f1be-4091-9555-b49789f16a97" />
  <img align="top" width="49%" alt="generation" src="https://github.com/user-attachments/assets/27681655-c494-408d-bc1a-b09e3d09f4c7" />
</p>
<p align="center">
  <img alt="Pipe Dashboard walkthrough" src="docs/images/dashboard_video.gif" />
</p>


---

## What this is (in one minute)

* **OpenRouter Integration Subsystem for Open WebUI** — not a standalone service. Open WebUI loads it as a Function / Pipe.
* **Multimodal-aware routing adapters** — inspects the payload (text + images/files/audio/video) and picks the endpoint and format the target model supports.
* **Responses-first endpoint routing** — builds canonical requests and routes between `/responses` and `/chat/completions` based on model rules, fallbacks, or attachments.
* **Native image and video generation** — exposed as regular chat models with per-model knobs.
* **Fusion** — multi-model deliberation (a panel of models plus a judge), rendered as a live, theme-aware in-chat panel. The built-in engine runs the deliberation inside the pipe, so every panelist has access to the user's knowledge bases, tools, and tool servers — not just web search.
* **OpenRouter server tools** — `web_search`, `web_fetch`, `datetime`, `advisor`, `subagent`, and `model search` behind one OWUI filter, with a per-request cost cap.
* **Operator controls via valves** — routing, limits, storage, security, telemetry, and templates.

---

## What You Get

🎯 **Every Model, One Place**
440+ chat models, 29 video models, 52 image-output models. All variants (`:nitro`, `:thinking`, `:exacto`, `:free`) and OpenRouter presets (`@preset/...`).

🎨 **Image Generation, Inline**
52 image models — Recraft, Sourceful Riverflow, Black Forest Labs FLUX.2, ByteDance Seedream, Gemini Image, GPT Image, Qwen, Krea, xAI Grok Imagine, Microsoft MAI, Meta Muse. Type a prompt, get an image. Each model brings its own settings panel, offering exactly what that model accepts.

🎬 **Video Generation**
29 video models — Veo 3.1, Sora 2 Pro, Kling, Wan, Hailuo, Seedance, FLUX Video, Runway Aleph, HeyGen Avatar, xAI Grok Imagine. Type a prompt, get a video that plays inline. Every setting a model publishes becomes a control — duration, aspect ratio, resolution, audio, frames, negative prompt, and the provider-specific ones each model names for itself, from an avatar's voice and expressiveness to an upscaler's enlargement factor.

💡 **Per-Model Help, Built In**
Type `help` (literally just that word, nothing else) in a chat against any image or video model — the pipe responds with curated, model-specific guidance: what it's best for, every knob the filter exposes, and tips/pitfalls for that specific model. A different answer for every one of the 81 generation models.

🧬 **Fusion — Many Models, One Answer, Live**
Ask once; a *panel* of up to 8 models answers in parallel, a *judge* weighs their answers — consensus, disagreements, gaps, blind spots — and the final answer is written from that analysis. The pipe renders the whole deliberation as a **live, theme-aware panel** in the chat: each model's answer and thinking streaming in, the judge's breakdown, and the final answer as it is written.

Two engines, one switch: OpenRouter's hosted Fusion, or the pipe's built-in engine. On the built-in engine, panelists, judge, and synthesizer run as ordinary pipe requests, each with full access to the chatting user's workspace — knowledge bases, personal and workspace tools, tool servers, and the pipe's web tools. Hosted Fusion can only search the open web; the built-in engine deliberates over your data. Every inner call is cost-attributed and budget-capped, and a failed panelist costs you one card, not the whole run.

🖼️ **Multimodal That Actually Works**
Drop in images, PDFs, audio, video. The pipe figures out what each model supports — `/responses` vs `/chat/completions`, file vs RAG, streaming vs not.

🔧 **OpenRouter Server Tools**
Web Search, Web Fetch, Datetime, **Advisor** (let a model consult a higher-intelligence model mid-answer), **Subagent** (delegate self-contained sub-tasks to a worker model an admin chooses), and **Model Search** (let the model browse OpenRouter's catalog) — OpenRouter's server-side tools (run on their infrastructure, not yours, no client-side code). Any model can call them. Bundled into one toggleable filter; calls render as styled cards with citations, with a per-request cost cap to bound the agent loop.

🛡️ **Zero Data Retention (ZDR) Controls**
Filter to ZDR-only models. Enforce ZDR routing when privacy demands it. Video models always treated as not-ZDR.

🎨 **Complete Integration**
Model icons + descriptions + capabilities sync automatically. Per-chat cost display. Per-user cost attribution. Feels native because it is.

---

## What's New

- **Fusion, two engines** — multi-model deliberation (up to 8 panel models plus a judge), rendered as a **live, theme-aware HTML panel** that streams every model's answer and thinking, the judge's analysis, and the final answer. Switch between OpenRouter's hosted engine and the pipe's built-in engine, which gives every panelist full access to the user's knowledge bases, tools, and tool servers. Preset, panel, judge, and tool-budget knobs via the filter.
- **Native image generation** — 52 image-output models (Sourceful, FLUX, Seedream, Gemini Image, GPT Image, Recraft, Qwen, Krea, xAI Grok Imagine, Microsoft MAI, Meta Muse), each with its own settings panel built from the options that model publishes to OpenRouter.
- **Video generation** — 29 OpenRouter video models with per-model filters and inline `<video>` rendering.
- **OpenRouter Web Tools** — Web Search + Web Fetch + Datetime + **Advisor** + **Subagent** + **Model Search** as one toggleable filter; tool-execution cards with citations, plus a per-request `SERVER_TOOLS_MAX_COST_USD` cap that bounds the server-tool agent loop; an internal Fusion turn is one such request per panel member plus the judge and the synthesis, each sent the whole cap, so the turn's ceiling is that multiple.
- **Provider routing filters** — admin + user-controlled routing, fallbacks, ZDR, sort order.
- **Router settings** — the Auto, Pareto, Switchyard and Jev routers each get settings generated from the options OpenRouter publishes: admin defaults, and the limits users may change in their own chats.
- **Dropped models leave Open WebUI** — the entry of a model OpenRouter no longer lists is removed once three complete checks in a row all miss it (`REMOVE_DROPPED_MODELS_AFTER_READS` sets the number; `0` keeps every entry). Presets, models a setting names (not the picker's sort order) and models marked `disable_model_metadata_sync` are never removed.
- **Direct Uploads filter** — bypass OWUI RAG; forward chat attachments as `input_file` to OpenRouter.

---

## For IT & Operations

⚡ **Production Hardened**
Rate limiting, circuit breakers, request admission, graceful degradation. About 7,000 pytest tests, all four generated bundles (readable and compressed, each with and without plugins).

🔐 **Security First**
Encrypted credential storage. SSRF protection with HTTPS-only remote fetches by default. No secrets in logs. Capability-gated filter attach (image and video models cannot accidentally enable tools they don't support).

📊 **Cost & Attribution**
Track spending per user, per session, per model. Optional Redis export for billing integration. Per-user concurrency caps for video and image generation.

📝 **Audit Trail**
Optional encrypted session logs for incident response. Request identifiers flow through to OpenRouter for end-to-end attribution.

🏢 **Enterprise Controls**
Provider routing policies, ZDR enforcement, retention controls, per-model access (admin curated), tool/feature kill switches via valves.

---

## Quick Start

**1. Install**

In Open WebUI: **Admin Panel** → **Functions** → **+** → **Import from Link**

Pick one:

**Readable bundle (easy to audit/edit):**
```
https://github.com/rbb-dev/Open-WebUI-OpenRouter-pipe/releases/latest/download/open_webui_openrouter_pipe_bundled.py
```

**Compressed bundle (routine installs; smaller payload, faster upload, same runtime behavior):**
```
https://github.com/rbb-dev/Open-WebUI-OpenRouter-pipe/releases/latest/download/open_webui_openrouter_pipe_bundled_compressed.py
```

Both are automatically generated from the same modular source code on every release.

<details>
<summary>Alternative: bleeding-edge from dev branch</summary>

For the latest development commits (may be unstable):

**Readable bundle:**
```
https://github.com/rbb-dev/Open-WebUI-OpenRouter-pipe/releases/download/dev/open_webui_openrouter_pipe_bundled.py
```

**Compressed bundle:**
```
https://github.com/rbb-dev/Open-WebUI-OpenRouter-pipe/releases/download/dev/open_webui_openrouter_pipe_bundled_compressed.py
```

</details>

**2. Enable**

Toggle the pipe **ON** (the switch next to the function name).

**3. Add Your API Key**

Click the **⚙️ gear icon** on the pipe → paste your [OpenRouter API key](https://openrouter.ai/keys) → **Save**.

**4. Select a Model**

Back in the chat, click the model dropdown — you'll see all OpenRouter chat, image, and video models. Pick one.

**5. Chat!**

For image generation, just describe what you want. For video, type a prompt and the pipe submits, polls, downloads, and renders inline. For chat models with reasoning, the `<think>` tokens stream live.

That's it.

## Requirements

- Open WebUI 0.14.0+
- An [OpenRouter](https://openrouter.ai/) account
- `WEBUI_SECRET_KEY` configured (required for encrypted credential storage)
- Python packages: Open WebUI installs them for you from the pipe's `requirements:` line. If you run with
  `ENABLE_PIP_INSTALL_FRONTMATTER_REQUIREMENTS=false`, bake them into your image instead — none of
  `imageio`, `imageio-ffmpeg`, `lz4`, `pyzipper` or `cairosvg` is among Open WebUI's own dependencies. Installing the
  stub loader (`open_webui_openrouter_pipe.py`) by hand means installing the release archive its `requirements:`
  line names, and nothing else.

---

## Documentation

Every document in [`docs/`](docs/README.md):

**Get started**
- [Valves & Configuration Atlas](docs/valves_and_configuration_atlas.md) — every valve, verified defaults
- [Image Generation](docs/openrouter_image_generation.md) — models, filters, per-model knobs
- [Video Generation](docs/openrouter_video_generation.md) — models, async lifecycle, resume behaviour
- [OpenRouter Fusion](docs/openrouter_fusion.md) — multi-model deliberation + the live panel
- [Server Tools](docs/openrouter_server_tools.md) — Web Search, Web Fetch, Datetime, Advisor, Subagent, Model Search, legacy Image Gen
- [Direct Uploads](docs/openrouter_direct_uploads.md) — bypass OWUI RAG, forward as `input_file`
- [Provider Routing](docs/openrouter_provider_routing.md) — admin + user routing filters
- [Routers](docs/openrouter_routers.md) — settings for the Auto, Pareto, Switchyard and Jev routers
- [Variants & Presets](docs/model_variants_and_presets.md) — `:nitro`, `:exacto`, `@preset/...`
- [Telemetry & Cost Attribution](docs/openrouter_integrations_and_telemetry.md) — identifiers, headers, exports
- [Error Handling & UX](docs/error_handling_and_user_experience.md) — what users see, troubleshooting
- [Web Search: OWUI vs OpenRouter](docs/web_search_owui_vs_openrouter_search.md) — when to use which

**Security & compliance**
- [Security & Encryption](docs/security_and_encryption.md) — credential storage, SSRF, hardening
- [Zero Data Retention](docs/openrouter_zdr.md) — ZDR filtering and enforcement
- [Persistence, Encryption & Storage](docs/persistence_encryption_and_storage.md) — what's stored, retention, ops
- [Session Log Storage](docs/session_log_storage.md) — encrypted incident-response archives
- [Request Identifiers & Abuse Attribution](docs/request_identifiers_and_abuse_attribution.md) — multi-user, privacy

**Operations & performance**
- [Concurrency Controls & Resilience](docs/concurrency_controls_and_resilience.md) — admission, breaker, tuning
- [Streaming Pipeline & Emitters](docs/streaming_pipeline_and_emitters.md) — streaming lifecycle, perf tradeoffs
- [Testing, Bootstrap & Operations](docs/testing_bootstrap_and_operations.md) — test harness, dev runbooks
- [Production Readiness Report](docs/production_readiness_report.md) — assessment-style doc

**Engineering deep dives**
- [Developer Guide & Architecture](docs/developer_guide_and_architecture.md) — systems map, contributor reference
- [Model Catalog & Routing Intelligence](docs/model_catalog_and_routing_intelligence.md) — catalog refresh, routing logic
- [History Reconstruction & Context](docs/history_reconstruction_and_context.md) — context restoration on resume
- [Multimodal Ingestion Pipeline](docs/multimodal_ingestion_pipeline.md) — image/audio/video processing
- [Task Models & Housekeeping](docs/task_models_and_housekeeping.md) — task model wiring, sweepers
- [Tooling & Integrations](docs/tooling_and_integrations.md) — plugin/tool integration patterns

Plus [`CHANGELOG.md`](CHANGELOG.md) — audit trail of changes.

---

## Contributing & forking

If you fork this, run the same checks CI does before pushing: `ruff check`, `pyright`, `pytest`, and `python scripts/strip_prose.py --check`. CI validates the source plus all four generated bundles (readable and compressed, each with and without plugins) across five test modes on every push.

A fork also points the `requirements:` line in `open_webui_openrouter_pipe.py` at its own release archive. Otherwise Open WebUI keeps installing the package from this repository.

For code review, start with the pytest suite in `tests/` — broad coverage across chat, image, video, tools, filters, persistence, and the streaming pipeline.

---

## License

MIT — use it, fork it, ship it.
