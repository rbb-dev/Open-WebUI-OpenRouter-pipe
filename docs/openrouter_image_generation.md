# OpenRouter Image Generation

This pipe exposes OpenRouter's fifty-two (52) native image-output models as
selectable chat models in Open WebUI. You pick an image model in the chat
header (just like any other LLM), type a prompt, and the pipe routes the
request on what that model declares it produces: a model that returns only
images goes to OpenRouter's dedicated image endpoint, and one that returns
both text and images goes to chat completions with
`modalities: ["image", "text"]`. Either way the image comes back inline as
base64, is persisted to OWUI file storage, and is rendered with
`![alt](url)` markdown. There is no polling; both transports answer
synchronously.

OpenRouter is migrating image models onto a dedicated image endpoint one at
a time, and a migrated model refuses the chat transport outright. The pipe
therefore routes on the model's declared output modalities: a model that
emits only images goes to the dedicated endpoint, while a multimodal model
that also emits text stays on chat completions. No catalog field predicts
which models have migrated, so the routing follows the modality rather than
a per-model list.

The feature is on by default (`ENABLE_OPENROUTER_IMAGE_GENERATION=True`).
If you want to disable it, set that valve to `False` in Admin → Functions
→ OpenRouter pipe → Valves; previously-registered pure-image-only models
will be removed from the dropdown immediately.

> **Note:** This document covers the **native image-output models**
> integration (Sourceful Riverflow, Black Forest Labs FLUX, ByteDance
> Seedream, Google Gemini Image, OpenAI GPT-5 Image, etc.). It is
> distinct from the **legacy `openrouter_image_gen` filter** which wires
> the OpenAI Responses-API `image_generation_call` server tool — that
> remains controlled by `ENABLE_IMAGE_GENERATION` /
> `AUTO_INSTALL_IMAGE_GEN_FILTER` / `AUTO_ATTACH_IMAGE_GEN_FILTER`
> valves and is unchanged by this feature.

## Table of contents

- [Quickstart](#quickstart)
- [Image models](#image-models)
- [Pure-image-only vs multimodal](#pure-image-only-vs-multimodal)
- [Per-model deep dive](#per-model-deep-dive)
- [What settings a model offers](#what-settings-a-model-offers)
- [What the settings panel looks like](#what-the-settings-panel-looks-like)
- [The `help` command](#the-help-command)
- [Output rendering and message format](#output-rendering-and-message-format)
- [Pricing and cost display](#pricing-and-cost-display)
- [Configuration valves (admin)](#configuration-valves-admin)
- [Errors and troubleshooting](#errors-and-troubleshooting)
- [Architecture overview](#architecture-overview)
- [Limitations and non-goals](#limitations-and-non-goals)

---

## Quickstart

### For end users

1. Open a chat in Open WebUI.
2. In the model picker, choose any image-output model (e.g.
   `Sourceful: Riverflow V2 Pro`, `Black Forest Labs: FLUX.2 Pro`,
   `Google: Nano Banana 2 (Gemini 3.1 Flash Image Preview)`,
   `OpenAI: GPT-5 Image`).
   Image models look like normal chat models — they are not in a
   separate menu.
3. (Optional) Open the Integrations menu (puzzle-piece icon below the
   prompt input). Each image model has one settings row of its own,
   auto-attached and default-on.
4. (Optional) Click its settings icon to adjust the model's options
   before you send. Most of what you see there is what that model
   accepts — two models rarely offer the same set, and a model that does
   not accept an aspect ratio will not list it. A model that publishes
   size tiers shows them as **Resolution**; **Output size** is there when
   the model publishes sizes, and on a model that publishes no settings at
   all. Models that answer only with an image
   also carry **Provider options**, **Reference images** and
   **Reference image links**; a model that answers with text as well takes
   its references from the message itself, so those three are left off.
5. (Optional) Attach images. They are sent as references for the model to
   work from, newest last, unless you change **Reference images**.
6. Type your prompt and press send.
7. The chat shows the generated image inline (typically 5–30 seconds).
   The image renders as a normal image attachment that you can right-
   click to download, copy, or open full-size. On models whose providers
   render in passes, the status line reports each preview as it arrives —
   for a request that asks for one image and carries no input reference
   (see [Previews, not partial results](#previews-not-partial-results) for
   the two cases that suppress it).

### Model-specific help in chat

Typing the literal word `help` (no other text) into a chat against any
image model returns a curated model-specific help blurb covering:

- What the model is best known for
- Tips and pitfalls (how to prompt, when to use vs alternatives)
- The controls this model publishes and what they do, listed together
  with the always-present ones above that this model carries

It quotes no prices: what a model charges is on OpenRouter's pricing page.

This is the fastest way to learn a model without leaving the chat. Try
it on each image model — the answers are different for every one. A
routing variant of an image model (`:free`, `:nitro`, `@preset/…`, …) shows
the same curated card as the model it is built from.

On a Fusion panel turn whose text is exactly `help`, an image-model member
**answers**: that card is its draft, carried into the panel item, the judge
prompt and the synthesis material like any other. It is not a failed
member.

On any other Fusion panel, judge or synthesis turn, an image-model member is
**not diverted into this adapter** either: it answers the question as an
ordinary chat call, so a picture-only model quoted in a panel cannot start a
billed image job, hand the panel a job card in place of an opinion, or record
a cost against the person. `_inject_image_modalities` still runs, so such a
member's chat call carries `modalities:["image"]` and it can still return a
picture in its answer. A **top-level** turn on the same model still generates
normally.

### For administrators

Out-of-the-box defaults are sensible for most deployments:

```
ENABLE_OPENROUTER_IMAGE_GENERATION = True
AUTO_INSTALL_IMAGE_FILTERS = True       # one settings row per image model
AUTO_ATTACH_IMAGE_FILTERS  = True       # attaches each row to its own model
AUTO_DEFAULT_IMAGE_FILTERS = True       # those settings are on-by-default per chat
DISABLE_BUILTIN_TOOLS_ON_MEDIA_MODELS = True   # see below
```

#### Built-in tools on image and video models

A model that answers with a picture or a clip and no text cannot make a tool
call. Offering it Open WebUI's built-in tools — web search, code execution and
the rest — usually ends in a turn that fails or comes back empty, and the cause
is hard to spot because the model's `Built-in tools` box still looks ticked.

A model that answers with text *as well as* pictures is a different case, and the
distinction is the one that matters here: it is a chat model that can draw. It
can read what it is given, hold it in context, and answer about it, so there is
no reason to stop offering it tools. A router such as `openrouter/auto`, which
publishes a picture among its possible outputs, and a fixed model such as
`google/gemini-2.5-flash-image`, are both left alone.

The one text-answering model the rule still reaches is one that cannot call tools
at all. `Built-in tools` is a question about tool calling, and the catalog answers
it per model: if the row's own `supported_parameters` name neither `tools` nor
`tool_choice`, there is nothing on that model for the box to enable, and it is
unticked even though the model emits text. Gemini's image row is the worked
example.

With `DISABLE_BUILTIN_TOOLS_ON_MEDIA_MODELS` on, which is the default, the pipe
unticks that box on each such model at the moment it first adds it. The box is
unticked rather than the tools quietly withheld, so the state is visible on the
model's page.

If you want tools on one of these models, tick the box back on for it. Your
choice is kept: the pipe fills this setting in only where a model has none yet,
and never overwrites one you made. Turning the valve off stops the pipe setting
it on any model.

This needs `UPDATE_MODEL_CAPABILITIES` on, since that is the switch that lets
the pipe write to a model's capability boxes at all.

#### File context on image and video models

`UPDATE_MODEL_CAPABILITIES` also unticks Open WebUI's `File context` box on
image and video models, and it does so whatever
`DISABLE_BUILTIN_TOOLS_ON_MEDIA_MODELS` is set to. Left on — which is Open
WebUI's own default — an attachment makes Open WebUI run an extra billed
round-trip that turns the conversation into search queries and pastes the
retrieved text into what was meant to be a picture or clip prompt. That round
trip buys nothing for a model that would never have read the document: it answers
with a picture, not with words.

A model that emits text does read the document, so it is exempt, and the exemption
does not depend on the tools valve. A text+image model can be handed a file, hold
it in context alongside the picture it is about to produce, and describe what it
finds there; clearing the box on it trades a working feature for a billed RAG
round trip whose text goes into a prompt the model reads. So the box is cleared
only on models whose catalog row lists no `text` in `output_modalities` — the pure
image models and the video models. A router that publishes a picture among its outputs
while answering with words — `openrouter/auto` — emits `text` too, so it is exempt on the
same terms as any other chat model that can draw.

As with the tools box, the pipe fills it in only where a model has no setting yet,
so a box you tick yourself is left alone. The `Files` box inside `Built-in tools` follows
from the same untick rather than from the valve, and the pipe records which of those boxes
it filled under the model's own `openrouter_pipe` metadata, so a box you set by hand is
neither recorded as the pipe's nor changed by it. A row filled by an earlier version
carries no such record and is left exactly as it is.

There is one visible side effect on video models, and it is the desired one:
once `File context` is off, attachments the model was sent stay in the chat as
normal attachments instead of being taken out of the request.

If the per-model filters do not appear in the Integrations menu, check:

- `AUTO_INSTALL_IMAGE_FILTERS` and `AUTO_ATTACH_IMAGE_FILTERS` are both
  `True`.
- The pipe has been called at least once with a logged-in user.
- Open WebUI Admin → Functions lists one entry per image model, each named
  after the model it belongs to. A model whose options have never been read
  from OpenRouter has no entry; the next catalogue refresh retries.

If a panel is installed but out of date, check `AUTO_INSTALL_IMAGE_FILTERS`
again: while it is off the pipe leaves an installed panel exactly as it is, and
writes a warning to its log naming any panel whose stored version no longer
matches what this release would install.

**Access control for non-admin users.** Pure-image-only models (FLUX,
Sourceful Riverflow non-multimodal, Seedream) are inserted PRIVATE by
default per the standard `NEW_MODEL_ACCESS_CONTROL` valve (default
`admins`). Non-admin users will not see image-only models in the picker
until an admin explicitly grants access via Admin → Models →
[image model row] → Access. Multimodal models (gpt-5-image, gemini-
image variants) follow the standard chat-catalog access policy.

**Auto-default re-assert.** All applicable image filters are
re-defaulted to enabled on every catalog metadata sync, which runs on a
catalog or settings change rather than on every model-list build. If you manually disable an image filter
for a chat, the next sync will re-default it. Set
`AUTO_DEFAULT_IMAGE_FILTERS=False` to opt out of the re-assert.

**Web Tools / Web Search guard.** The `OR Web Tools` filter (web
search + web fetch + datetime) and the `OR Web Search` overlay are
**capability-gated to skip picture-only models** — a model that
returns pictures and no text has no endpoint that accepts tool use,
and would fail with an HTTP 404 "No endpoints found that support tool
use" if web search were attached. A model that returns **text as
well as** pictures is a chat model that can draw, and it keeps both
this overlay and the Image Generation toggle, which is decided from
the same four facts. The same guard applies to video-generation
models.

See [Configuration valves](#configuration-valves-admin) for the
image-specific valves; the master `MODEL_CATALOG_REFRESH_SECONDS`
TTL is shared with the video and chat catalogs, and the image list
backs off on the chat catalogue's ladder after a failed fetch (5, 10,
20, 40, 80, 160 seconds, capped by that interval) rather than waiting
out the flat one.

---

## Image models

| Model id | Display name | Output | Best known for |
|----------|--------------|:----:|----------------|
| `black-forest-labs/flux.2-flex` | Black Forest Labs: FLUX.2 Flex | image only | Mid-tier FLUX.2 |
| `black-forest-labs/flux.2-klein-4b` | Black Forest Labs: FLUX.2 Klein 4B | image only | Smallest FLUX.2 (4B parameters); draft and volume work |
| `black-forest-labs/flux.2-max` | Black Forest Labs: FLUX.2 Max | image only | Highest FLUX.2 tier |
| `black-forest-labs/flux.2-pro` | Black Forest Labs: FLUX.2 Pro | image only | Flagship FLUX.2; photorealism and prompt adherence |
| `bytedance-seed/seedream-4.5` | ByteDance Seed: Seedream 4.5 | image only | Image-only with sampling controls |
| `google/gemini-2.5-flash-image` | Google: Nano Banana (Gemini 2.5 Flash Image) | text + image | Standard Gemini multimodal |
| `google/gemini-3-pro-image` | Google: Nano Banana Pro (Gemini 3 Pro Image) | text + image | Most capable Gemini image model |
| `google/gemini-3-pro-image-preview` | Google: Nano Banana Pro (Gemini 3 Pro Image Preview) | text + image | Top tier of Gemini 3 with native image output |
| `google/gemini-3.1-flash-image` | Google: Nano Banana 2 (Gemini 3.1 Flash Image) | text + image | Pro-level quality at Flash speed |
| `google/gemini-3.1-flash-image-preview` | Google: Nano Banana 2 (Gemini 3.1 Flash Image Preview) | text + image | Fast Gemini 3.1; 512 tier for quick iteration |
| `google/gemini-3.1-flash-lite-image` | Google: Nano Banana 2 Lite (Gemini 3.1 Flash Lite Image) | text + image | Fastest Gemini image model |
| `krea/krea-2-large` | Krea: Krea 2 Large | image only | Rawer, less house-styled output |
| `krea/krea-2-medium` | Krea: Krea 2 Medium | image only | Krea's balanced default |
| `krea/krea-2-medium-turbo` | Krea: Krea 2 Medium Turbo | image only | Distilled Krea 2 Medium for fast iteration |
| `microsoft/mai-image-2.5` | Microsoft: MAI-Image-2.5 | image only | Photoreal work served via Azure AI Foundry |
| `microsoft/mai-image-2.5-pro` | Microsoft: MAI-Image-2.5 Pro | image only | Larger MAI-Image-2.5, served via Azure |
| `openai/gpt-5-image` | OpenAI: GPT-5 Image | text + image | Flagship multimodal; text and inline images per turn |
| `openai/gpt-5-image-mini` | OpenAI: GPT-5 Image Mini | text + image | Lighter GPT-5 Image, same multimodal output |
| `openai/gpt-5.4-image-2` | OpenAI: GPT-5.4 Image 2 | text + image | Updated GPT-5.4 generation |
| `openai/gpt-image-1` | OpenAI: GPT Image 1 | image only | Up to 16 reference images for edits |
| `openai/gpt-image-1-mini` | OpenAI: GPT Image 1 Mini | image only | Faster GPT Image 1 at reduced latency |
| `openai/gpt-image-2` | OpenAI: GPT Image 2 | image only | OpenAI's newest image model |
| `qwen/qwen-image-3` | Qwen: Qwen Image 3 | image only | Text and detail down to ~10px |
| `qwen/qwen-image-3-pro` | Qwen: Qwen Image 3 Pro | image only | Larger Qwen 3 with more world knowledge |
| `recraft/recraft-v3` | Recraft: Recraft V3 | image only | Typography champion; tuned for long-form text |
| `recraft/recraft-v4` | Recraft: Recraft V4 | image only | Design-taste rebuild; 1024x1024; ~10s/image |
| `recraft/recraft-v4-pro` | Recraft: Recraft V4 Pro | image only | Print-ready 2048x2048 (~30s/image) |
| `recraft/recraft-v4-pro-vector` | Recraft: Recraft V4 Pro Vector | image only | High-fidelity SVG finals |
| `recraft/recraft-v4-vector` | Recraft: Recraft V4 Vector | image only | True SVG output; scales without quality loss |
| `recraft/recraft-v4.1` | Recraft: Recraft V4.1 | image only | Aesthetic refresh of V4; 1024x1024; ~10s/image |
| `recraft/recraft-v4.1-pro` | Recraft: Recraft V4.1 Pro | image only | Print-ready 2048x2048 with V4.1 aesthetics |
| `recraft/recraft-v4.1-pro-vector` | Recraft: Recraft V4.1 Pro Vector | image only | Highest-fidelity SVG finals |
| `recraft/recraft-v4.1-utility` | Recraft: Recraft V4.1 Utility | image only | General-purpose (non-aesthetic) tier; 1024x1024 |
| `recraft/recraft-v4.1-utility-pro` | Recraft: Recraft V4.1 Utility Pro | image only | General-purpose at 2048x2048 |
| `recraft/recraft-v4.1-vector` | Recraft: Recraft V4.1 Vector | image only | V4.1 aesthetics, SVG output |
| `sourceful/riverflow-v2-fast` | Sourceful: Riverflow V2 Fast | image only | Faster Riverflow V2, at lower quality |
| `sourceful/riverflow-v2-pro` | Sourceful: Riverflow V2 Pro | image only | Sourceful's top tier; custom font rendering |
| `sourceful/riverflow-v2.5-fast` | Sourceful: Riverflow V2.5 Fast | image only | Speed-optimized Riverflow 2.5; JPEG, up to 2K |
| `sourceful/riverflow-v2.5-pro` | Sourceful: Riverflow V2.5 Pro | image only | Most powerful Riverflow 2.5; brand and marketing finals |
| `x-ai/grok-imagine-image-quality` | SpaceXAI: Grok Imagine Image Quality | image only | Photoreal 1K/2K; 14 ratios including tall phone screens |
| `bytedance-seed/seedream-5-0-lite` | ByteDance Seed: Seedream 5.0 Lite | image only | Widest framing range here (18 ratios, incl. the tall phone shapes); 2K or 4K; up to 14 references and 4 variations |
| `bytedance-seed/seedream-5-0-pro` | ByteDance Seed: Seedream 5.0 Pro | image only | Production tier: same 18 ratios and 14 references, one image per request, tops out at 2K |
| `meta/muse-image` | Meta: Muse Image | image only | Agentic multi-pass generation and editing; publishes no settings at all, so the prompt is the whole interface |
| `microsoft/mai-image-2.6` | Microsoft AI: MAI-Image-2.6 | image only | Precision MAI tier; web grounding lets it consult the web for real places, products and current subjects |
| `microsoft/mai-image-2.6-flash` | Microsoft AI: MAI-Image-2.6 Flash | image only | Low-latency MAI tier with identical settings to the precision one, for interactive work |
| `openai/gpt-image-2.5-flare` | OpenAI: GPT Image 2.5 Flare | image only | Speed tier of GPT Image 2.5; same controls as Sunburst, with partial-image streaming |
| `openai/gpt-image-2.5-sunburst` | OpenAI: GPT Image 2.5 Sunburst | image only | Precision tier of GPT Image 2.5; six quality steps, transparent backgrounds, 16 references, 10 variations |
| `recraft/recraft-v4-styles` | Recraft: Recraft V4 Styles | image only | Style transfer from reference images rather than adjectives; at least one reference is required |
| `recraft/recraft-v4-styles-pro` | Recraft: Recraft V4 Styles Pro | image only | Higher-fidelity Styles tier for finished work; same interface as the base tier |
| `recraft/recraft-v4-styles-pro-vector` | Recraft: Recraft V4 Styles Pro Vector | image only | Higher-fidelity SVG output with style transfer; cleaner geometry than the base vector tier |
| `recraft/recraft-v4-styles-vector` | Recraft: Recraft V4 Styles Vector | image only | SVG output with style transfer, for logos and icons that must survive resizing |
| `x-ai/grok-imagine-image-2.0` | xAI: Grok Imagine Image 2.0 | image only | Compact surface: 14 framings incl. tall phone shapes, two quality steps, 1K or 2K, no provider parameters |

Pick model selection rules of thumb:

- **Long-form text or precise text-at-position in images** → Recraft V3
  (every Recraft variant takes `text_layout` for explicit placement, and
  V3 is the one tuned to render full sentences/paragraphs cleanly).
- **Print-ready high-resolution finals** → Recraft V4/V4.1 Pro
  (2048x2048 with design-taste output), or a model that publishes a 4K
  tier: Riverflow V2.5 Pro, Riverflow V2 Pro/Fast, Seedream 4.5, Nano
  Banana Pro or Nano Banana 2.
- **Transparent or opaque backgrounds** → Riverflow 2.5 Pro/Fast, GPT
  Image 1/1 Mini or GPT-5 Image/Image Mini (**Background**: auto,
  transparent or opaque). GPT Image 2 and GPT-5.4 Image 2 offer auto and
  opaque only.
- **Vector (SVG) output for logos/icons** → Recraft V4/V4.1 Vector
  variants (true `<svg>`, scales infinitely).
- **Ultrawide / ultratall layouts (4:1, 1:4, 8:1, 1:8)** → the Gemini
  3.1 Flash Image line: GA, preview and Lite each publish all four. Qwen
  Image 3 and 3 Pro take 4:1 and 1:4.
- **Tall phone-screen ratios (9:19.5, 9:20)** → xAI Grok Imagine Image
  Quality (14 ratios) or Seedream 4.5 (18 ratios); those two are the only
  recorded models publishing them. Seedream 4.5 also reaches 4K and up to
  10 images a request, Grok 1K/2K and exactly one.
- **An `auto` ratio, letting the model choose the frame shape** → widely
  published: the four FLUX.2 variants, both MAI-Image-2.5 models, GPT
  Image 1/1 Mini/2, every Recraft variant, every Riverflow variant,
  Seedream 4.5 and Grok Imagine Image Quality all offer it.
- **Multiple variations per request** → Seedream 4.5 or any of the GPT
  Image models (up to 10 per call), or Qwen Image 3/3 Pro and the Recraft
  variants (up to 6). Grok Imagine Image Quality
  makes one image per request, so it draws no such control.
- **Fast iteration and drafts** → Gemini 3.1 Flash Image Preview at 512
  (far fewer pixels than 1K), FLUX.2 Klein 4B, Riverflow V2.5 Fast, or
  Recraft V4.1 Utility.
- **Photorealism / hero shots** → FLUX.2 Pro/Max, Riverflow V2.5 Pro,
  Gemini 3 Pro Image, Recraft V4.1 Pro, or Microsoft MAI-Image-2.5.
- **Color-palette-driven design (corporate brand colors)** → any
  Recraft variant, through its `controls` setting; Recraft's own API
  reference documents what that setting accepts.
- **Want commentary alongside the image (chat-style)** → multimodal
  text+image models (GPT-5 Image, Gemini Image variants).
- **Regeneration with the same prompt and seed** → any model that
  publishes a seed: the four FLUX.2 variants, Seedream 4.5, the three
  Krea 2 variants, and Qwen Image 3 and 3 Pro. OpenRouter says a repeat
  should come back the same and does not guarantee that determinism for
  every provider.
- **Don't know which to pick** → pick the family (FLUX, Seedream, Krea, Qwen Image,
  Gemini Image) and let the model list narrow it. `openrouter/auto` is a chat router:
  it is not one of these models and asking it for a picture returns the routed model's
  text answer, so choose a model below for a picture.

---

## Pure-image-only vs multimodal

OpenRouter image-output models split into two categories that this pipe
handles differently:

### Pure-image-only

These models answer with a picture and no text. Examples: all 4 Sourceful
Riverflow variants, all 4 FLUX.2 variants, ByteDance Seedream 4.5.

- **Where they come from**: OpenRouter's own list of models that output
  pictures. The list is re-read on every catalog refresh, so a model
  OpenRouter withdraws disappears from the picker on the next sync
  **unless the chat catalogue also lists it — chat provenance keeps it,
  and only `/models` stopping to list it retires the row**. One it adds
  appears without anything being configured. A sweep that comes back
  empty retires nothing at all, and a fetch that raised changes nothing;
  both are described under the empty-sweep note further down. A model that
  stays withdrawn also loses its Open WebUI entry, after
  `REMOVE_DROPPED_MODELS_AFTER_READS` complete checks in a row, and only
  while the pipe reads this list (`ENABLE_OPENROUTER_IMAGE_GENERATION`, or an
  install or attach setting of the image panels, is on); see
  [Model Catalog & Routing Intelligence](model_catalog_and_routing_intelligence.md).
- **Multimodal dedupe**: if a model has `text` in `output_modalities`,
  `register_image_models` skips it (those stay in the chat catalog).
- **Master-disable**: setting `ENABLE_OPENROUTER_IMAGE_GENERATION=False`
  drops the models registered while it was on, so nothing the administrator
  hid stays selectable, along with the published contracts of exactly
  those models — the narrowing is to the ids the registry can still route
  to, so a multimodal row keeps its contract. The drop happens on the next
  model-list build — the next time Open WebUI asks the pipe for its models —
  and runs ahead of the catalogue refresh window, so it does not wait on
  `MODEL_CATALOG_REFRESH_SECONDS`. The models are already gone from that
  same model list. This valve governs which models are *offered*, not what
  is *read*: it does not stop the pipe reading the image list when an image
  filter valve is on, because the Image Generation tool's own panel is built
  from the same published-contract sweep, and the two tool valves pay for it
  independently of this one. With all four image filter valves off, nothing
  is read at all.

### Multimodal (text + image)

Models with both `text` AND `image` in `output_modalities` — GPT-5
Image variants, Gemini Image variants. These already appear in the
chat catalog via the standard `/api/v1/models` endpoint and are NOT
re-registered as image-only. They answer with both a picture and text.

- **Settings**: these models get their own settings row too, built from
  what they publish, exactly like the image-only ones.
- **`openrouter/auto` and `openrouter/auto-beta`**: routers, not image models. Their
  catalogue rows carry `output_modalities: ["text", "image"]` because the model
  OpenRouter routes to may answer with a picture, but the row also says
  `tokenizer: "Router"` and its price is variable. The pipe treats a row like that as a
  chat model: no `modalities` is sent, the image controls are not offered, the image
  filter is not attached, and "help" asks the router itself. They stay in the chat
  catalog and take part in routing, but they do not take part in image generation
  through this pipe. Open WebUI behaves the same way on its own connection, and it
  never sends `modalities`.

  Upgrading has two visible effects on a router row, both of which the sync
  settles on its own. The per-model image panel it was given before this change is
  removed on the next sync, from the model's filters and from their default-on
  list both, because a panel left attached keeps writing controls for a contract the
  router does not have. And a row that synced before this change carries `File
  context` and `Built-in tools` cleared by the pipe's own earlier pass; the sync
  takes that pair back on the next refresh as well, so the boxes return on their
  own, while boxes a model-editor save wrote keep every tick. Nothing else on the
  row moves beyond that pair, the `Files` flag seeded with it, and the reclaim's
  record in `openrouter_pipe`.

## Per-model deep dive

This section is written-up prose about most of the models. It does not
cover all of them. Qwen Image 3 and Qwen Image 3 Pro, the three Krea 2
tiers, GPT Image 1, GPT Image 1 Mini and GPT Image 2, Nano Banana Pro
(Gemini 3 Pro Image), Nano Banana 2 (Gemini 3.1 Flash Image), Nano Banana 2
Lite (Gemini 3.1 Flash Lite Image) and MAI-Image-2.5 Pro have no entry
below yet.

Every model answers `help`, written up here or not. Send `help` in a chat
with the model and the reply describes it and lists the controls its own
panel draws. Skip to a model that matches your use case, or read them all
to get a feel for the catalog.

### OpenAI: GPT-5 Image

> **id**: `openai/gpt-5-image` · **multimodal**

OpenAI's flagship multimodal text+image model — generates both text
response AND inline images per turn. Best for chat-style image
generation where you want commentary alongside the visual.

- **Multimodal output:** model decides when to emit images based on
  prompt — be explicit ("Generate an image of...") for reliability.
- **Already in chat catalog** — its own settings panel attaches like any
  other image model's.
- **Images arrive inside the completion itself**, so they land in the
  same turn as the text rather than as a separate step.

### OpenAI: GPT-5 Image Mini

> **id**: `openai/gpt-5-image-mini` · **multimodal**

The lighter GPT-5 Image, with the same multimodal text+image output.
Best for high-volume image generation, drafts, and iteration where
top-tier quality isn't required.

- Same prompting style as GPT-5 Image — be explicit about wanting
  images in the prompt.
- Ideal for prototyping and bulk runs.
- Its settings panel carries whatever this model publishes; type `help` to
  it to see the list.

### OpenAI: GPT-5.4 Image 2

> **id**: `openai/gpt-5.4-image-2` · **multimodal**

Updated GPT-5.4 generation of multimodal text+image output. Improved
prompt adherence and visual fidelity over GPT-5 Image.

- Successor to GPT-5 Image — it still answers with both text and
  pictures in one turn, at better quality.
- Use for production deliverables that need the latest OpenAI image
  model.

### Google: Nano Banana (Gemini 2.5 Flash Image)

> **id**: `google/gemini-2.5-flash-image` · **multimodal**

Google's standard Gemini multimodal text+image model. Best for
prompt-following tasks with cinematic composition and natural-looking
output. Outputs both text and image.

- Multimodal: model decides emission based on prompt; be explicit.
- Strong at photoreal scenes and prompt-faithful composition.

### Google: Nano Banana Pro (Gemini 3 Pro Image Preview)

> **id**: `google/gemini-3-pro-image-preview` · **multimodal**

The top tier of Gemini 3 with native image output. Highest fidelity
Gemini image model OpenRouter exposes; best for hero shots and
high-detail outputs.

- Top-of-the-line variant — reserve for finals.
- Multimodal text+image output.

### Google: Nano Banana 2 (Gemini 3.1 Flash Image Preview)

> **id**: `google/gemini-3.1-flash-image-preview` · **multimodal**

The fast Gemini 3.1 with native image output, four extra aspect
ratios (1:4, 4:1, 1:8, 8:1) for ultrawide and tall layouts, and a 512
low-res tier for quick iteration. The Gemini 3.1 Flash Image line is the
only one offering all four ratios — Qwen Image 3 and 3 Pro publish 1:4
and 4:1 — and the 512 tier is on this model and the GA release, not on
the Lite.

- Set aspect from this model's own aspect-ratio control; the values it
  offers are the ones this model published.
- 512 renders far fewer pixels than 1K — good for prompt iteration.

### Microsoft: MAI-Image-2.5

> **id**: `microsoft/mai-image-2.5` · **pure-image-only**

Microsoft's high-quality image generation model served via Azure AI
Foundry — photorealistic and artistic output from text prompts with
optional reference-image input. Best for general-purpose photoreal
work on Azure-backed infrastructure.

- Multimodal input: accepts reference images alongside the text prompt
  for editing/guidance.

### Sourceful: Riverflow V2 Pro

> **id**: `sourceful/riverflow-v2-pro` · **pure-image-only**

Sourceful's top tier — pure image-only output with custom font
rendering (`font_inputs`) and up to ten reference images for
image-to-image work. Strongest for marketing assets requiring exact text
rendering at scale.

- **PURE-image-only** — does NOT output text.
- **4.5MB request size limit** — pass image URLs instead of base64 to
  avoid bloat.

### Sourceful: Riverflow V2 Fast

> **id**: `sourceful/riverflow-v2-fast` · **pure-image-only**

Faster variant of Riverflow V2 — same Sourceful extension
(`font_inputs`), at lower quality. Best for iteration before committing
to a Pro render.

- Same caveats as Riverflow V2 Pro: pure-image-only, 4.5MB request
  limit, image URLs preferred.
- Use Fast for prompt iteration and font/reference tuning; switch to
  Pro for finals.

### Sourceful: Riverflow V2.5 Pro

> **id**: `sourceful/riverflow-v2.5-pro` · **pure-image-only**

The most powerful variant of Sourceful's Riverflow 2.5 lineup — a
unified text-to-image and image-to-image family. Best for top-tier
control and quality-sensitive outputs: brand assets, marketing finals,
and work that benefits from the new 2.5 self-scoring and background
controls.

- Publishes a **Background** choice (auto, transparent or opaque) and
  an output format, alongside 1K, 2K and 4K sizes.

### Sourceful: Riverflow V2.5 Fast

> **id**: `sourceful/riverflow-v2.5-fast` · **pure-image-only**

The speed-optimized variant of Sourceful's Riverflow 2.5 lineup — best
for production deployments and latency-critical workflows. Same unified
text-to-image and image-to-image family as Pro. It is the narrower
of the two listings.

- PURE-image-only — does NOT output text.
- Use Fast for iteration and high-volume production; switch to V2.5
  Pro for quality-sensitive finals.
- Publishes the same **Background** choice (auto, transparent or opaque)
  as V2.5 Pro, but only 1K and 2K sizes and only JPEG output, and it
  takes fewer reference pictures per request. Switch to Pro for PNG or
  WebP, for 4K, or for more references than Fast will take.

### Black Forest Labs: FLUX.2 Pro

> **id**: `black-forest-labs/flux.2-pro` · **pure-image-only**

Black Forest Labs' flagship FLUX.2 model — pure-image-only with strong
photorealism and prompt adherence. Best for high-quality deliverables.
**Supports seed for regeneration from the same prompt.**

- PURE-image-only — does NOT output text.
- Seed support lets you ask for a regeneration with the same prompt +
  seed. OpenRouter says a repeat should come back the same and does not
  guarantee that for every provider.
- No Sourceful-only or Gemini-only extensions.

### Black Forest Labs: FLUX.2 Max

> **id**: `black-forest-labs/flux.2-max` · **pure-image-only**

Highest-tier FLUX.2 — best fidelity in the Black Forest Labs lineup.
Pure-image-only with seed support. Reserve for hero shots and finals
where Pro isn't enough.

- PURE-image-only — does NOT output text.
- Seed lets you ask for a regeneration from the same prompt.
- Use for finals only.

### Black Forest Labs: FLUX.2 Flex

> **id**: `black-forest-labs/flux.2-flex` · **pure-image-only**

Mid-tier FLUX.2, sitting between Pro and Klein 4B. Pure-image-only with
seed support. Best for general production work.

- PURE-image-only.
- Seed support; balanced quality vs Pro/Max.

### Black Forest Labs: FLUX.2 Klein 4B

> **id**: `black-forest-labs/flux.2-klein-4b` · **pure-image-only**

Smallest FLUX.2 variant (4B parameters). Pure-image-only with seed
support. Best for high-volume / draft work.

- PURE-image-only — does NOT output text.
- Seed support.
- Fine detail is where the smaller model shows — use for iteration, not
  finals.

### ByteDance Seed: Seedream 4.5

> **id**: `bytedance-seed/seedream-4.5` · **pure-image-only**

ByteDance Seed's image-only model. Pure-image-only output; a seed and a
batch of up to 10 images per request give you several varied takes on one
prompt to choose between.

- PURE-image-only — does NOT output text.
- **Publishes a seed and up to 10 images per request** — ask for several
  takes at once and pick the one you want. OpenRouter publishes no range
  for the seed and does not promise the same seed repeats an image.

### Recraft: Recraft V3

> **id**: `recraft/recraft-v3` · **pure-image-only**

Recraft's typography champion — released October 2024, 20B parameters.
The only AI image model that can render long-form text
(full sentences/paragraphs) reliably AND place text at exact positions
inside the image. ~1K resolution output, pure-image-only.

- PURE-image-only — does NOT output text in chat.
- **Publishes the full Recraft set**: `style`, `controls` and
  `text_layout` — the same three every Recraft variant takes.
- For text rendering: put exact wording in quotes in the prompt AND
  use `text_layout` to place each line exactly where you want it.
- `text_layout` uses normalized 0-1 coordinates; bbox is 4 corner
  [x,y] points (TL, TR, BR, BL).
- Image-to-image: only one input image supported.
- Style names: see [Recraft style list](https://www.recraft.ai/docs/api-reference/styles).
  This model draws pixels; for SVG, pick one of the Recraft Vector
  models.

### Recraft: Recraft V4

> **id**: `recraft/recraft-v4` · **pure-image-only**

Recraft's February 2026 ground-up rebuild — "design taste meets image
generation." 1024x1024 raster output, ~10s/image. Strengths:
balanced composition, cohesive color, clean readable embedded text
(short / mid-length), and outputs that feel deliberate rather than
stock-like. Best for infographics, signage, packaging, and rapid
iteration on branded assets.

- PURE-image-only.
- Takes `style`, `controls` and `text_layout`, like every Recraft
  variant. For long-form text, V3 is the one tuned for it.
- Image-to-image: only one input image supported.
- Limitations: photorealistic human faces and hands can be unreliable;
  not the right tool for editorial portraiture.
- Use V4 for fast iteration / social / web; switch to V4 Pro for
  print-ready finals at 2K.

### Recraft: Recraft V4 Pro

> **id**: `recraft/recraft-v4-pro` · **pure-image-only**

The high-resolution V4 — same design taste, 2x resolution. Outputs at 2048x2048
(~4 megapixels), ~30s/image. Built for print-ready work where fine
detail matters: magazine layouts, posters, billboards, packaging,
editorial illustration. Same prompt accuracy and creative judgment as
V4 but with sharper geometry, finer textures, and better
anatomy/realism in complex compositions.

- PURE-image-only.
- Same three settings as V4: `style`, `controls` and `text_layout`.
- ~3x slower than V4 due to higher resolution — reserve for finals,
  not iteration.
- Image-to-image: only one input image supported.
- Same human-subject limitations as V4.

### Recraft: Recraft V4 Vector

> **id**: `recraft/recraft-v4-vector` · **pure-image-only (SVG)**

Vector (SVG) variant of V4 — true `<svg>` output destined for logos,
icon sets, and flat illustrations that need to scale and edit
downstream. The SVG arrives complete and Open WebUI draws it in the
chat at full sharpness, whatever size you view it at.

The output leg is untouched by any of that: a stored SVG is stored as
`image/svg+xml` and Open WebUI draws it. What does not survive is the
*next* turn — an SVG on the input side is not forwarded to the model
and not re-sent from an earlier reply, because Open WebUI's own
`is_raster_image_content_type` declines to draw one and the pipe holds
itself to the same answer. See `docs/multimodal_ingestion_pipeline.md`.

- Output is SVG, not PNG/JPEG — scales infinitely without quality loss.
- Prefer simple, graphic prompts (logos, icons, flat illustrations)
  over photoreal subjects.
- `style`, `controls` and `text_layout` are sent through, but how the
  vector model honors them is undocumented — verify visually.
- Image-to-image input is rasterised internally; output is SVG either
  way.

### Recraft: Recraft V4 Pro Vector

> **id**: `recraft/recraft-v4-pro-vector` · **pure-image-only (SVG)**

High-fidelity SVG counterpart to V4 Pro — ~2K-equivalent detail in
true vector output. Use V4 Vector for iteration; V4 Pro Vector for
final logo/brand deliverables.

- Same SVG caveats as V4 Vector (graphic prompts, undocumented color
  steering, rasterised i2i input).
- Higher fidelity and slower than V4 Vector — reserve for finals.

### Recraft: Recraft V4.1

> **id**: `recraft/recraft-v4.1` · **pure-image-only**

V4.1 is Recraft's May 2026 aesthetic refresh of V4 — same 1024x1024
raster output, but tuned for stronger
composition, color cohesion, and visual polish. Best for marketing
assets, social posts, and hero imagery where V4 felt
almost-but-not-quite-right aesthetically. Same speed envelope as V4
(~10s/image).

- PURE-image-only.
- Same three settings as V4: `style`, `controls` and `text_layout`.
- Drop-in successor to V4 — try V4.1 first; fall back to V4 if its
  aesthetic doesn't suit a specific brand.
- Image-to-image: only one input image supported.
- For general-purpose work without aesthetic emphasis, prefer the V4.1
  Utility variants.

### Recraft: Recraft V4.1 Pro

> **id**: `recraft/recraft-v4.1-pro` · **pure-image-only**

High-resolution counterpart to V4.1 — same aesthetic tuning at
2048x2048 (~4 MP), ~30s/image. Built for print-ready aesthetic work:
magazine layouts, posters, billboards, editorial illustration. Use
V4.1 for iteration, V4.1 Pro for finals.

- PURE-image-only; same knob set as V4.1.
- ~3x slower than V4.1 due to higher resolution — reserve for finals.
- Same human-subject limitations as the V4 family.

### Recraft: Recraft V4.1 Vector

> **id**: `recraft/recraft-v4.1-vector` · **pure-image-only (SVG)**

Vector (SVG) variant of V4.1 — V4.1's aesthetic tuning with ~1K
equivalent detail and true `<svg>` output. Best for aesthetic-driven
logos, icon sets, and flat illustrations destined for vector editing.
Faster than V4.1 Pro Vector for iteration.

- Same SVG caveats as the V4 vector variants.
- Use V4.1 Vector for iteration; V4.1 Pro Vector for finals.

### Recraft: Recraft V4.1 Pro Vector

> **id**: `recraft/recraft-v4.1-pro-vector` · **pure-image-only (SVG)**

The highest-fidelity vector variant — V4.1 aesthetics, ~2K equivalent
detail, true SVG. Best for high-polish logos, editorial icon sets, and
brand assets that must scale and edit downstream.

- Same SVG caveats as the other vector variants.
- Try V4.1 Pro Vector first for final vector work; it carries the same
  aesthetic advantage over V4 Pro Vector that V4.1 has over V4.

### Recraft: Recraft V4.1 Utility

> **id**: `recraft/recraft-v4.1-utility` · **pure-image-only**

Recraft's general-purpose V4.1 variant — drops the aesthetic-tuning
bias in exchange for broader subject coverage. Best for spot
illustrations, diagrams, placeholder/stock imagery, and any work where
"on-brand aesthetics" is not the goal. 1024x1024.

- Pick Utility over regular V4.1 when you need versatility, not polish.
- Same three settings as V4.1: `style`, `controls` and `text_layout`.
- Switch on the look you want — regular V4.1 for its aesthetic tuning,
  or V4.1 Pro when you need print resolution.

### Recraft: Recraft V4.1 Utility Pro

> **id**: `recraft/recraft-v4.1-utility-pro` · **pure-image-only**

High-resolution counterpart to V4.1 Utility — 2048x2048 (~4 MP)
general-purpose raster output. Use for general-purpose finals where
aesthetic polish is not the goal; otherwise prefer V4.1 Pro.

- ~3x slower than V4.1 Utility due to higher resolution.
- Same knob set and limitations as the rest of the V4.1 family.

### SpaceXAI: Grok Imagine Image Quality

> **id**: `x-ai/grok-imagine-image-quality` · **pure-image-only**

xAI's fast, high-fidelity image generation and editing model. Accepts
text prompts and optional reference images; produces photorealistic
outputs at 1K or 2K. Best for photoreal scenes, compositional control,
and workflows that need tall phone-screen aspect ratios (9:19.5, 9:20 —
Seedream 4.5 is the only other model offering them) or an `auto` ratio
that lets the model pick frame shape from the prompt.

- One image per request. Its published contract fixes the number of
  images at 1, so no **Number of images** control is drawn — asking for
  several means sending several requests. For variations in a single
  request use Seedream 4.5 or the GPT Image models (up to 10), or Qwen
  Image 3/3 Pro and the Recraft variants (up to 6).
- Multimodal input: pair the prompt with reference images for
  editing/style transfer.
- 2K carries more detail than 1K; draft at 1K and switch up once the
  framing is settled.

---

### OpenAI: GPT Image 1

> **id**: `openai/gpt-image-1`

Generation and editing through the dedicated Images API, with accurate
text rendering and transparent backgrounds. Four framings only — square,
the two 3:2 shapes, and auto.

- **Up to sixteen reference images** for an edit, enough to pin a
  character, a palette and a layout at once.
- **Transparent backgrounds** via the background control, giving a
  cut-out ready to composite.
- **Streams partial images**, so a long render shows progress.
- `moderation` is the one provider parameter.

### OpenAI: GPT Image 1 Mini

> **id**: `openai/gpt-image-1-mini`

The lower-latency variant of GPT Image 1, with an identical control
surface — same four framings, same sixteen reference slots, same four
quality steps, same streaming.

- **Settings are identical** to GPT Image 1, so a prompt moves between
  them unchanged.
- Use it to find the composition, then render on the full model.
- `moderation` is the one provider parameter.

### OpenAI: GPT Image 2

> **id**: `openai/gpt-image-2`

The step up from GPT Image 1: nine framings instead of four, including
16:9 and the 21:9 ultrawide.

- **No transparent background** — this model publishes only auto and
  opaque, unlike GPT Image 1 either side of it.
- Up to sixteen reference images, up to ten variations per request.
- **Streams partial images.**
- `moderation` is the one provider parameter.

### OpenAI: GPT Image 2.5 Sunburst

> **id**: `openai/gpt-image-2.5-sunburst`

The precision tier of the GPT Image 2.5 series — the one to reach for
when the brief is detailed and the result has to match it.

- **Six quality steps**, from low through to max: two more than any
  earlier GPT Image tier.
- Nine framings, transparent backgrounds, sixteen reference slots, up to
  ten variations.
- **Streams partial images.**
- `moderation` is the one provider parameter.

### OpenAI: GPT Image 2.5 Flare

> **id**: `openai/gpt-image-2.5-flare`

The speed tier of GPT Image 2.5, with the same control surface as
Sunburst — same nine framings, same six quality steps, same sixteen
reference slots, same streaming.

- **Settings are identical** to Sunburst, so nothing has to be re-tuned
  when you switch tiers.
- Find the composition here; render the keeper on Sunburst.
- `moderation` is the one provider parameter.

### Google: Nano Banana Pro (Gemini 3 Pro Image)

> **id**: `google/gemini-3-pro-image` · **multimodal**

Google's most capable image model, built on Gemini 3 Pro — it answers
with text and images in the same turn rather than returning a picture
alone.

- **Multimodal output:** be explicit ("Generate an image of…") when you
  want a picture rather than a description.
- Ten framings including 21:9; 1K or 2K; up to fourteen reference images.
- One image per request.
- `cachedContent` is the one provider parameter.

### Google: Nano Banana 2 (Gemini 3.1 Flash Image)

> **id**: `google/gemini-3.1-flash-image` · **multimodal**

Pro-level quality at Flash speed, and the widest framing range of any
Gemini image tier.

- **Fourteen framings**, including the extreme 8:1 and 1:8 strips
  nothing else here offers — useful for banners and column art.
- **Four resolutions, 512 through 4K** — the only Gemini image tier that
  reaches 4K.
- Up to fourteen reference images; one image per request.
- `cachedContent` is the one provider parameter.

### Google: Nano Banana 2 Lite (Gemini 3.1 Flash Lite Image)

> **id**: `google/gemini-3.1-flash-lite-image` · **multimodal**

The fastest Gemini image tier, for rapid exploration rather than
finished work.

- **Same fourteen framings** as Nano Banana 2, including the 8:1 and 1:8
  strips.
- **1K only** — the resolution control has a single value, so step up to
  Nano Banana 2 when the result matters.
- Up to fourteen reference images; one image per request.
- `cachedContent` is the one provider parameter.

### Microsoft AI: MAI-Image-2.5 Pro

> **id**: `microsoft/mai-image-2.5-pro`

Photorealistic and artistic generation through Azure AI Foundry. Eight
framings including auto.

- **One reference image only**, so this is not the model for pinning a
  character across several inputs.
- One image per request.
- No resolution or quality control is published — the model decides.
- No provider parameters.

### Microsoft AI: MAI-Image-2.6

> **id**: `microsoft/mai-image-2.6`

The precision tier of the MAI-Image-2.6 family, and the reason to pick
this family at all.

- **Web grounding** is the distinctive control: it lets the model
  consult the web for a subject it would otherwise have to invent, which
  helps on real places, products and current events.
- Up to five reference images — five times what MAI-Image-2.5 Pro takes.
- One image per request; eight framings.

### Microsoft AI: MAI-Image-2.6 Flash

> **id**: `microsoft/mai-image-2.6-flash`

The low-latency member of the MAI-Image-2.6 family, for interactive work.

- **Settings are identical** to the precision tier, including web
  grounding, so a prompt moves between them unchanged.
- Up to five reference images; one image per request.
- Draft here, finish on MAI-Image-2.6.

### ByteDance Seed: Seedream 5.0 Lite

> **id**: `bytedance-seed/seedream-5-0-lite`

Ties the widest framing range here with the other Seedream tiers, and
is the one to reach for when the output has to fit an unusual frame.

- **Eighteen framings**, from 21:9 ultrawide down to 9:21, including the
  phone-screen 9:19.5 and 9:20 shapes, which it shares with the other
  Seedream tiers and the Grok Imagine image models.
- **2K or 4K** — and 4K is available here but not on the Pro tier, which
  is the opposite of what the names suggest.
- Up to fourteen reference images; up to four variations; honours a seed.
- No provider parameters.

### ByteDance Seed: Seedream 5.0 Pro

> **id**: `bytedance-seed/seedream-5-0-pro`

The production tier of Seedream 5.0, for commercial work that has to be
exact.

- **One image per request**, unlike Lite's four — iterate on the prompt,
  not on the batch.
- **Tops out at 2K**; if you need 4K, the Lite tier is the one offering it.
- Same eighteen framings and fourteen reference slots as Lite; honours a
  seed.
- No provider parameters.

### Qwen: Qwen Image 3

> **id**: `qwen/qwen-image-3`

Unified generation and editing, with precise rendering of text and
detail as small as ten pixels.

- **Thirteen framings** including the extreme 4:1 and 1:4 strips.
- 1K or 2K; up to four reference images; up to six variations; honours a
  seed.
- Small-text rendering is its distinctive strength — worth trying when
  labels or signage have to be legible.
- No provider parameters.

### Qwen: Qwen Image 3 Pro

> **id**: `qwen/qwen-image-3-pro`

The higher-fidelity Qwen Image 3 tier, with the same interface.

- **Settings are identical** to Qwen Image 3, so a prompt moves across
  unchanged.
- Thirteen framings, 1K or 2K, four reference slots, six variations, a
  seed.
- Explore on Qwen Image 3 and render the keeper here.

### Krea: Krea 2 Large

> **id**: `krea/krea-2-large`

More than twice the size of Krea 2 Medium, with lighter post-training
that leaves images rawer and more textured.

- **Eight provider parameters** — the richest set here — covering style
  references, moodboards, creativity, intensity, complexity, movement
  and strength.
- Seven framings; 1K; one reference image; honours a seed.
- The rawer character is the point: reach for it when Medium's output
  looks too clean.

### Krea: Krea 2 Medium

> **id**: `krea/krea-2-medium`

Krea's balanced tier and a practical starting point, with extensive
post-training for stable, consistent results.

- **Same eight provider parameters** as Krea 2 Large, so a setup moves
  between them unchanged.
- Seven framings; 1K; one reference image; honours a seed.
- Start here, and move to Large when you want a rawer texture.

### Krea: Krea 2 Medium Turbo

> **id**: `krea/krea-2-medium-turbo`

A distilled, speed-focused variant of Krea 2 Medium, for rapid iteration
and graphic-design exploration.

- **Same controls and same eight provider parameters** as the rest of
  the Krea 2 line.
- Seven framings; 1K; one reference image; honours a seed.
- Use it to explore, then re-render on Medium or Large.

### Recraft: Recraft V4 Styles

> **id**: `recraft/recraft-v4-styles`

Style transfer rather than style description: you supply a reference and
the output reproduces its look.

- **At least one reference image is REQUIRED** — a text-only prompt will
  not work on this model.
- The references define the look; describe the subject in the prompt.
- `style_match` sets how literally the reference is followed;
  `style_id` reuses a style already saved with Recraft.
- Twelve framings; one to ten references; up to six variations.

### Recraft: Recraft V4 Styles Pro

> **id**: `recraft/recraft-v4-styles-pro`

The higher-fidelity Styles tier, for finished work rather than
exploration.

- **At least one reference image is REQUIRED.**
- Interface is identical to the base Styles tier, so a working setup
  moves across unchanged.
- Same four provider parameters: `style_id`, `style_match`, `controls`,
  `random_seed`.

### Recraft: Recraft V4 Styles Vector

> **id**: `recraft/recraft-v4-styles-vector`

The vector member of the Styles line: it returns SVG rather than pixels,
so the result scales without softening.

- **Output is SVG** — `output_format` publishes `svg` and nothing else.
- **At least one reference image is REQUIRED.**
- Flat, graphic, bounded shapes vectorise well; photographic references
  do not.
- For logos, icons and badges that must survive resizing.

### Recraft: Recraft V4 Styles Pro Vector

> **id**: `recraft/recraft-v4-styles-pro-vector`

The higher-fidelity vector Styles tier, with cleaner geometry and better
curve handling than the base vector tier.

- **Output is SVG**; at least one reference image is REQUIRED.
- Interface is identical to the base vector tier — develop there, finish
  here.
- Same four provider parameters as the rest of the Styles line.

### xAI: Grok Imagine Image 2.0

> **id**: `x-ai/grok-imagine-image-2.0`

Generation and editing with a compact control surface and an unusually
wide choice of framings.

- **Fourteen framings** including the tall 9:19.5 and 9:20 phone shapes,
  which it shares with Grok Imagine Image Quality and the Seedream
  tiers (4.5, 5.0 Lite, 5.0 Pro).
- **Two quality steps only** — low and medium; there is no high tier to
  reach for.
- 1K or 2K; up to three reference images, fewer than most models here.
- One image per request; no provider parameters.

### Meta: Muse Image

> **id**: `meta/muse-image`

An agentic model that reasons before it renders, working in several
passes rather than one.

- **It publishes no settings at all** — no framing, no resolution, no
  variation count, no provider parameters. The prompt and the images you
  attach are the whole interface.
- **Ask for the framing in words** ("a wide 16:9 banner") rather than
  looking for an aspect-ratio control that is not there.
- It edits as well as generates, so attaching an image and describing
  the change is a first-class use.
- Because it works in several passes, a single request can take
  noticeably longer than a one-pass model. This is the model's own
  design, not a gap in the pipe.

## What settings a model offers

Every image model on OpenRouter publishes its own list of the settings it
accepts — which aspect ratios, which output sizes, how many images at once, and
any options specific to the company that runs it. The pipe reads that list and
builds the model's settings row from it.

So most of a model's controls are not a fixed list, and are not listed in this
document. Where a ratio, size or quality tier is offered, that model accepts it;
where a setting appears for one model and not another, only the first supports
it.

The inline server tool a chat model calls mid-answer (see
[`ENABLE_IMAGE_GENERATION`](valves_and_configuration_atlas.md)) is built the same
way, from the same published list — it just reads the list of the one model an
admin pointed it at. **Quality**, **Background**, **Output format** and
**Output compression** are there for every image model. Where the model
publishes settings, **Aspect ratio** is there only if it publishes aspect
ratios, and a size control only if it publishes sizes or size tiers:
**Resolution** for a model whose companies share a list of size tiers, **Output
size** for one that publishes `size` itself or whose size tiers no shared list
can offer. No model gets both. A model that
publishes no settings at all, or whose settings could not be read, gets every
control. Where the model publishes the values a control takes, the control
becomes a list of exactly those; where it publishes nothing for a control that
is there, the control offers what OpenRouter's image API accepts in general and
the company running the model decides what to do with the value. Which of those
it gets is decided by the same published read, and that read is paid for by any
of the four image filter valves, so the tool-only layout — the Image Generation
tool on, the per-model panels off — is built and checked exactly like the
per-model one. Where the model publishes settings, a saved aspect ratio or size
tier it does not publish is not sent, exact pixels are not sent to a model that
publishes size tiers, and where it publishes no size or size tiers no saved size
is; a toast names what was left out. With all four off there is no published
list to read, so nothing is measured against one.

**Output size** is the one control whose shape depends on how much the model says
about size, and a contract that does describe it decides the shape of the box:

- A model that publishes size tiers shows them as **Resolution**, a list of the
  tiers it publishes, and has no **Output size** box. Nineteen of the fifty-two
  recorded models are like this. A tier outside the list is withheld rather than
  sent, and named, and so are exact pixels such as `1024x1024`: a model that
  publishes size tiers publishes no pixel sizes, and OpenRouter refused them in a
  check on 2026-10-31. `1536x1024` sent to `sourceful/riverflow-v2.5-fast` was
  answered with "does not support explicit pixel sizes", and sent to
  `google/gemini-3.1-flash-lite-image` with "Request contains an invalid
  argument", on the Image API and through the Image Generation tool, while the
  same tool calls with `1K` returned an image. Where the companies serving a model
  share no tier there is no list to show, and **Output size** is a box that takes
  tier names only, measured against every tier the companies publish between
  them.
- A model that publishes `size` itself gets **Output size** as a list of the
  sizes it names. Where a model instead publishes `size` as a numeric range, this
  control is a whole number bounded by that range, names no tier and no pixel
  form, and sends nothing but a number. A contract may also declare a parameter's
  domain as whole numbers in its own words — a numeric range, or an `integer`
  with or without bounds — and each is a number box with exactly the bounds the
  model published. No recorded model publishes `size`.
- A model that publishes settings but no size or size tiers has no **Output
  size**. Thirty-two of the fifty-two recorded models are like this, and a size
  sent to one anyway — typed into an API request, or kept by an older copy of the
  panel — is withheld and named.
- A model that publishes no settings at all, or whose settings could not be read,
  gets **Output size** as a box that takes either a size tier (`512`, `1K`, `2K`,
  `4K`) or exact pixels such as `1024x1024`. One recorded model is like this. A
  tier is measured only against those four names and then goes out for the
  company running the model to interpret. Exact pixels settle the image on their
  own, so they go out as typed and the company running the model decides — and
  because they already fix the dimensions, **Resolution** is not sent alongside
  them, nor is **Aspect ratio** unless it is the shape you typed. Anything that
  is neither one of the four names nor pixels is withheld and named.

A tier *is* a resolution and still takes its shape from **Aspect ratio**. Where a
tier and a **Resolution** disagree, this pipe sends the tier and names the one it
left off. Anything dropped is named in a toast at the time; Open WebUI does not
keep toasts with the message, so it is gone once the page reloads.

Models that answer only with an image carry three more, which the panel supplies
rather than the model. A model that answers with text as well takes its
references from the message itself, and the chat request it travels on takes no
provider options, so these three are not shown for it:

- **Provider options** — extra settings for the company running the model, as a
  JSON object keyed by its OpenRouter name. Use it for anything the panel does
  not already offer.
- **Reference images** — which images are sent as references, from both
  sources: every one of them (the attached pictures oldest first), only the most
  recent, or none from either source.
- **Reference image links** — a JSON list of `https` links or `data:` URLs to
  use as well as, or instead of, the attached pictures. These go first, so they
  survive on models that take only one reference, and **Reference images** set to
  none suppresses them as well as the attached ones. A link whose host is outside
  `IMAGE_REFERENCE_ALLOWED_DOMAINS` fails the request, naming that setting.

A request carries at most 16 references. Where a model publishes a lower limit
the lower one applies, and anything over the limit is dropped with a note saying
how many and why.

Where a model also publishes a floor — `recraft/recraft-v4-styles` and its three
variants are the recorded models that ask for at least one reference — a request
carrying fewer than the floor is still sent as it is, with a note naming the
floor and how many references went. The pipe does not refuse the turn and does
not substitute a picture to reach the count.

Every reference OpenRouter would have to fetch is checked against the same
address policy the pipe applies to any other outbound fetch, whether it was typed
into the links box or arrived as a picture in the conversation. A `data:` URL
carries the picture itself, so there is nothing to fetch and nothing to check. A
typed link the deployment will not fetch fails the request outright rather than
generating a picture that quietly ignored it; a picture already in the chat is
dropped instead, with a note saying how many and why, because a single unreachable
address in an old turn would otherwise fail every later request in that chat.

A deployment that also wants to say *which* host a reference may name sets
`IMAGE_REFERENCE_ALLOWED_DOMAINS` (Config tab: **Image reference host
allowlist**). It is empty by default, so nothing changes until it is set. An entry
matches exactly or as a parent domain, case-insensitively — `media.example` covers
`cdn.media.example` and does not cover `notmedia.example` — and a bare host matches on
any port, where a `host:port` entry names that host on that port only. It covers
all three routes alike: the links box, the pictures already in the chat, and every
address under the free-text `provider.options` box at any depth, because the check
runs over the whole built request rather than over a named field. It is an
*additional* restriction: the address check above still runs, still answers first,
and an entry here never widens the scheme policy. There is no media relay on this
path, so nothing is exempt — a host address a user typed is refused with the list in
force.

With that valve set, the asymmetry above changes for one route. A typed link
outside the list fails the request, and so does a picture already in the chat that
the pipe could not download and passes on as a link: it is refused rather than
dropped with a note, because the refusal has to name the setting an administrator
has to change. A picture the pipe did download travels as inline `data:` bytes,
which the list does not reach, so a turn whose pictures are all local is unaffected.

Other consequences worth knowing:

- **The controls change when the model does.** If OpenRouter adds a size to a
  model, it appears after the next catalogue refresh without an update to the
  pipe.
- **A settings list is kept once read.** If a later refresh cannot read it — the
  request timed out, say — the model keeps the settings from the last successful
  read rather than losing them. A model whose list has never been read gets no
  settings panel at all rather than a guessed one; it still generates images,
  using its own defaults, and the next refresh retries.
- **A model served by more than one company offers what they agree on, plus what
  only some of them take.** Which company serves a given request is normally
  decided when you send it. Values they all accept are offered plainly; a value
  only some of them accept is offered too and says so on the control, and
  choosing it pins the request to the companies that accept it, so it is sent
  and honoured rather than quietly turning into something else. Where OpenRouter
  names none of those companies for routing, the value still goes out and a
  warning says so before it does. Nothing checks afterwards which company served
  the request, so no message names one.
- **A provider option with published choices becomes a dropdown.** Where
  OpenRouter documents what a provider option accepts, the control lists those
  values instead of taking free text, so a misspelling cannot reach the wire.
  Today that is `moderation` on the OpenAI image models.

To see what a specific model accepts, type `help` to it in a chat. The reply
lists the settings read from that model's published list, together with the
always-present controls that model carries, for as long as the model's
settings panel is installed; with `Show native image models` off the reply
still describes the model but lists no settings panel, because none is
installed. A value only some of the companies
serving the model accept is shown among the choices with a note saying so.

## What the settings panel looks like

Each model's settings are visible to end users as form fields under that
model's settings icon in the Integrations menu. A parameter the model
publishes gets a plain-English label — `n` appears as **Number of images**.
An option specific to the provider keeps the name OpenRouter publishes for
it, because only that provider's own documentation defines what it means.

A parameter whose published domain is whole numbers is drawn as a number box,
bounded by exactly the bounds the model published, and unbounded where the
model declares the parameter without them. A value outside those bounds is
brought back inside them, or withheld and named, on every path that writes it.

The fields follow the model's current contract, which can change after you
have filled them in. When a model stops publishing a choice you picked — a
ratio it dropped, a count range it narrowed — the stored value is dropped
**while the rest of your settings survive**. Only the setting that no longer
fits falls back to its default; the panel does not fail, and the other
fields keep what you chose. That check runs every time the panel is read,
against whatever the model publishes right now.

### Installing the panels (admin)

Panels are installed and refreshed on their own while
`AUTO_INSTALL_IMAGE_FILTERS` is on, one per image model, and only for models
actually offered in this workspace. A model whose panel fails to install does
not hold up the others. That valve pays for the published-contract sweep the
panels are drawn from, and so does either half of the Image Generation tool's
own pair, `AUTO_INSTALL_IMAGE_GEN_FILTER` and `AUTO_ATTACH_IMAGE_GEN_FILTER`:
turning the per-model pair off does not stop the tool's panel being built from
the contracts it publishes.

A panel is keyed to the model's Open WebUI id, so a model that starts or stops
publishing text output keeps its panel and its saved settings. A panel left
behind by an earlier release under a second id is switched off; which of the
two keeps running, and the settings you see, are the ones on the panel that is
currently switched on.

A refresh that cannot install the panels at all — a locked or dropped database,
most often — changes nothing on any model: every panel already attached stays
attached, and the next model catalog fetch tries again. The same holds for the Fusion panel,
which is installed by the same pass. A log line names it when it happens:
`OpenRouter Image filter ensure failed` or `OpenRouter Fusion filter ensure
failed`. The Fusion line — and the Web Tools, Image Gen, Direct Uploads and
Image ones beside it — is a warn-once line: the first occurrence of each cause
is a `WARNING` and every later refresh that sees the same fault logs it again
at `DEBUG`, with the traceback still attached. The image line is keyed per
cause, which here is the exception class, so a fault that changes kind warns
again at `WARNING`.

A single model's install failing is a different line, and a quieter one: it is
named once per model per kind of failure, at WARNING, and every later
occurrence of that same fault repeats at DEBUG with the same message and the
same traceback. So a catalogue of a few hundred models against a database that
is refusing writes costs a few hundred lines once rather than a few hundred on
every refresh, while a model that starts failing *differently* — a new driver
error after the old one clears — warns again at WARNING. The same holds for the
video panel's per-model failures.

While that valve is **off**, an already-installed panel is left exactly as it
is. If a newer release changes what that panel should offer, the change is not
delivered and a warning is written to the pipe's log naming the panel; turn the
valve back on to let it update.

### Attaching the panels (admin)

While `AUTO_ATTACH_IMAGE_FILTERS` is on, each model's panel is attached to that
model, and a panel that no longer applies is detached again — which is what
happens if a model stops producing images, or if a panel is renamed. Both the
attachment and the detaching are scoped to an *ownership record* the pipe keeps
in the model's `openrouter_pipe` metadata, naming the panel ids this pipe
attached; every attaching pass keeps that record current, so a model whose
record has drifted is repaired on the next sync rather than drifting forever.
An id that record does not name — one you attached by hand — is never detached.
The one case the record cannot cover is a model upgraded from a release that
never wrote one, with a superseded panel still attached from before: with no
record there is nothing to scope the *attachment* release to, and adopting the
id instead would make the drift permanent. Detach that panel once by hand and
the next sync records the current one. The one exception is a panel this pass
itself retires as superseded: the sweep knows exactly which ids it deactivated,
so with `AUTO_INSTALL_IMAGE_FILTERS` or `AUTO_ATTACH_IMAGE_FILTERS` on — the
branch that runs the sweep as part of the install — those ids come off both
`filterIds` and `defaultFilterIds` on the same pass whether or not the model
ever had a record, and that is the configuration in which no hand-detaching is
needed.
The **default-on** release is not record-scoped and needs no such hand-work: a
panel the retirement sweep switched off this pass is dropped from
`defaultFilterIds` too, whether or not the ownership record ever named it, so
an upgraded model releases that default on its own. The hand-detach above is
about the attachment only.
`AUTO_DEFAULT_IMAGE_FILTERS` additionally starts each new chat with the panel
already switched on.

---

## The `help` command

Typing the literal word `help` (no other text — case does not matter,
exactly four characters) in a chat against any image model returns a
curated help blurb for that specific model.

With Open WebUI's memory on, Open WebUI adds the user's saved memories to the
end of a message sent to a model without its built-in tools. The pipe leaves
them out for an image model that cannot use tools, so they do not become part
of the picture's description, and `help` is recognised with memory on.

Help is the model's curated description followed by a control list read from
that model's own published settings. It quotes no prices: for what a model
costs, look it up on OpenRouter's pricing page.

The reply below is for `recraft/recraft-v3`, reproducible from the contract recorded in
this project's own test data for that model.

```
# Recraft: Recraft V3

Recraft's typography champion — the only AI image model that can render long-form text (full sentences and paragraphs) reliably AND place text at exact positions inside the image. 20B parameters, released Oct 2024. Pure-image-only at ~1K resolution. Best for posters, signage, packaging, marketing assets with embedded copy.

## Tips & pitfalls
- PURE-image-only — does NOT output text in chat.
- V3 is the Recraft tuned for long-form text, so it holds full sentences and paragraphs where the others hold short lines. Like every Recraft variant it takes `style`, `controls` and `text_layout`.
- For text rendering: put exact wording in quotes in your prompt AND use `text_layout` to place each line exactly where you want it.
- Style names: see https://www.recraft.ai/docs/api-reference/styles. This model draws pixels; for SVG, pick one of the Recraft Vector models.
- text_layout: array of {text, bbox} where bbox is 4 [x,y] corners in 0-1 coords (order: TL, TR, BR, BL).
- If you need newer composition or cleaner geometry, V4 and V4.1 offer the same settings with a different look.

## Controls
- **Provider options** — Extra settings for the company that runs this model, as a JSON object keyed by its OpenRouter name. Use it for anything this panel does not already offer. Empty sends nothing.
- **Reference images** — Which images go to the model as references, from both sources: the pictures attached to this chat and the links below. auto sends every one of them, and where the model takes fewer than you supplied the most recent attachments are kept; latest-only sends just the most recent; none sends none of them, from either source.
- **Reference image links** — Reference images to use as well as, or instead of, the attached ones: a JSON list of https links or data URLs. These are placed first, so they survive when the model takes fewer references than are on offer. Reference images set to none sends none of these either. At most 16 are sent; the rest are named in the chat as not sent.
- **Aspect ratio** — Frame shape. Choices: 1:1, 4:3, 3:4, 16:9, 9:16, auto.
- **Number of images** — How many images this request asks for. Accepts 1 to 6.
- **style** — a setting this model's provider accepts.
- **controls** — a setting this model's provider accepts.
- **text_layout** — a setting this model's provider accepts.
```

The `## Controls` section covers the settings that model publishes
together with the ones the panel supplies rather than the model. A model
that publishes none of its own says so rather than showing an empty
section; a model whose panel is not installed, or not attached to that
model because `AUTO_ATTACH_IMAGE_FILTERS` is off, is shown with no
section at all. On a model that answers only with an image, Provider options,
Reference images and Reference image links head the list, ahead of
anything the model publishes. Where a model has an Output size, it comes after
the published lists of choices and before the rest of what the model publishes —
its number ranges and the settings named after what the company running it
accepts.
Where a value is accepted by only some of the companies serving the model,
both the panel and this list offer it and say so.

If a model isn't in the curated dataset (newly added by OpenRouter
between catalog refreshes, for example), `help` falls back to the
catalog metadata — display name, description, output/input modalities.
The dataset is keyed on the model a variant is built from, so a `:free`,
`:nitro` or `@preset/…` row of a curated model gets that model's curated
card rather than the fallback.

---

## Output rendering and message format

Two routes can carry a generated picture into a message, and they do
not store it the same way. A picture that arrives on the chat route is
saved to Open WebUI's file store and shown inline, exactly as one from
a dedicated image model is; a picture that arrives on the dedicated
image route is stored and delivered the same way, and every rule below
that says where a picture is kept says which of the two routes it is
about. A picture past the pipe's fixed 2 GiB per-item receive ceiling is
refused with a message naming the ceiling rather than stored, and the same
now holds of a tool's picture, which is left out of its round and named on
the turn whose round carries it. A picture larger than the Open WebUI
admin's Max Upload Size (Admin Panel > Settings > Documents), which Open
WebUI's own upload handler applies to every stored file, is not stored
either: the reply names it with that setting, so the admin can raise it,
and the reply's cost is recorded. On the dedicated image route, a reply none of
whose pictures is stored, because that setting refuses them or the upload
fails, is the failure card and does not count toward pausing the user: the
user's earlier failures are cleared, as a delivered picture clears them. An
entry in a generated-image reply that is
not a picture is refused as such, and every entry is named
for what it is — over the ceiling or not a picture. The reply that carries
the pictures is always read to its end, on the plain and the streamed form of
the request alike; see [The reply was too large to read](#the-reply-was-too-large-to-read). A blob that is not a picture is not stored
either: the type written into the file name and the file's `content_type`
is resolved from the bytes wherever the bytes identify themselves, the
declaration decides only where they say nothing and the head could still be
a container — a head that is positively not a picture is refused whatever it
declares itself to be — and an entry that resolves
to no storable image type is not materialised as a picture at all.

A generated picture is stored in every chat, on the chat route and the
dedicated image route alike, the way Open WebUI's own image generation
stores one (the `upload_image` path in `routers/images.py`): the bytes
go to Open WebUI's file store as a row in the `Files` table, and the
reply carries `/api/v1/files/{id}/content`. A saved chat also gets the
`chat_files` link to its message. A `temporary:` or `local:` chat, and a
call that carries no chat id at all, has no chat row to link to, so its
picture is stored with no chat or message link beside the row, exactly
as Open WebUI stores its own there; a `channel:` chat's file carries the
channel and message ids Open WebUI records for its own (see
[Persistence, Encryption and Storage](persistence_encryption_and_storage.md)).

The rendered message looks like:

```markdown
![Generated image](/api/v1/files/01HX2K3D5N4P9F8GZQ2WV3R5BC/content)
```

and, on the chat route, where a picture small enough to arrive inside an
ordinary reply event (under 1 MiB) could not be stored, like this:

```markdown
![Generated image](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA...)
```

A larger picture, received to disk as it arrives, is never written into
the reply as base64: when Open WebUI's storage refuses or fails it, the
reply names the gap in its place, naming the Max Upload Size setting when
that limit refused it, and the reply's cost is recorded. A picture
fetched from a link that the Max Upload Size refuses is named the same
way rather than published as the provider's link.

A reply with more than one image numbers them in the order they are
shown, consecutively from 1:

```markdown
![Generated image 1](/api/v1/files/01HX2K3D5N4P9F8GZQ2WV3R5BC/content)

![Generated image 2](/api/v1/files/01HX2K3D5N4P9F8GZQ2WV3R5BD/content)
```

So a reply that lost one of its images to a storage failure shows no
gap: three generated, two stored, is `1` and `2` — never `2` and `3`.
The count of what could not be saved is reported in the same message, on the line below the images; the labels count what is shown.

OWUI displays the image inline with a download/copy/view-fullsize
context menu.

In a saved chat the file is registered in OWUI's `Files` table linked
to the chat, surviving page reload.

In a chat with no row to link to, the file is in the `Files` table with
no chat link beside it, as Open WebUI's own generated pictures are
there, and a call that carries no `chat_id` at all — the plain API
route — gets its picture back as a `/api/v1/files/.../content` link on
both routes.

A **failure** on either of those chatless routes is answered in the shape a
program can branch on rather than as a card: a provider rejection and a body
a proxy rewrote both leave the pipe as an HTTP error envelope, carrying the
resolved upstream status on the status line and in `code` (`502` for a
mangled body, on both surfaces) and naming the endpoint and the upstream
`Content-Type` where a mangled body is composed of them without quoting the
proxy's own text. The full exception, with its traceback, is at ERROR in the
session log. A caller that does have a `chat_id` and a `message_id` keeps its
card on those same faults, and a fault the pipe owns — a blank prompt, a
refused caption, storage refusing the file — is still delivered as prose to
every caller; a streamed turn of any of these faults still delivers its card
rather than an envelope. See
[Error handling](error_handling_and_user_experience.md#c-api-callers-with-no-chat-http-error-instead-of-a-card).

---

## Pricing and cost display

No rate is quoted anywhere in this pipe. Nothing in the `help` reply, in
a model's panel, or on this page states what a model charges: rates move
whenever OpenRouter moves them, and a figure written down anywhere else
goes stale without saying so. OpenRouter's own pricing page is the one
place to read them.

What is reported is what a generation actually came to. Where the company
running the model reports a charge above zero for the generation, it is
shown on the status line when it finishes, as long as usage details are
on: that is your own Show usage details setting once you have set it, and
the site default your administrator chooses until then; with usage
details off, that line carries the elapsed time alone. The amount is the
one OpenRouter returns with the generation rather than one this pipe
works out, and it arrives as a single total, not a per-item breakdown.

Some models charge for more than the picture — a reference image you
supply or a font file can each carry their own charge. Those land in the
same single total, so a status line lower than you expected is not
evidence that the extras were free.

---

## Configuration valves (admin)

Four valves control the native image-generation subsystem. All are
visible in Admin → Functions → OpenRouter pipe → Valves. Catalog TTL
is shared with chat/video catalogs (`MODEL_CATALOG_REFRESH_SECONDS`),
and the image list carries the same per-account failure backoff as the
chat list: 5, 10, 20, 40, 80 and 160 seconds after consecutive failed
fetches, capped by that interval, counted per OpenRouter account and
cleared by the next successful fetch. A fetch that returns no image
models is an answer rather than a fault, so it stamps the clock without
counting.

| Valve | Default | Range | Purpose |
|-------|---------|-------|---------|
| `ENABLE_OPENROUTER_IMAGE_GENERATION` | `True` | bool | Master kill switch. False drops pure-image-only models from the model list AND clears them from OWUI's catalog on the next model-list build, ahead of the catalogue refresh window, so it does not wait on `MODEL_CATALOG_REFRESH_SECONDS`. It withdraws the published contracts of the models it drops as well, narrowed to the ids the registry can still route to; a text+image chat model is not one of them, so its own contract and its `image_config` vetting are untouched. It also discards any contract reads a cut-off sweep left owed under this base URL and key, so the first sweep after the valve comes back on is a full one rather than a repair of a sweep that will never run again. Multimodal models stay since they're in the chat catalog. It is a master kill switch for what is *offered*, not for what is *read*: with an image filter valve on, the published-contract sweep still runs so the Image Generation tool's own controls are built, and only the models stay out of the picker. |
| `AUTO_INSTALL_IMAGE_FILTERS` | `True` | bool | Install and keep current one settings panel per image model, built from what that model publishes. It is one of the four valves that pay for that read — `AUTO_ATTACH_IMAGE_FILTERS`, `AUTO_INSTALL_IMAGE_GEN_FILTER` and `AUTO_ATTACH_IMAGE_GEN_FILTER` read the same contracts for the Image Generation tool's own panel, and with all four off no contract is read at all. A panel shows a model's size tiers as `Resolution` and its sizes as `Output size`, and carries an `Output size` box on a model that publishes no settings at all: a tier is checked against the tiers that model publishes -- or against `512`, `1K`, `2K` and `4K` where it publishes none -- exact pixels such as `1024x1024` travel as typed only where nothing is known about the model, and a size the model does not publish (a tier outside its list, any size for a model that publishes none, exact pixels for a model that publishes tiers) is left out and named; and a model that answers with an image and no text carries `Provider options`, `Reference images` and `Reference image links` on top of that. A model whose settings list has never been read gets no panel; one read before keeps its last successful set -- and keeps it until a refresh does read the model, so a catalogue that is momentarily unreadable for one model costs it nothing. |
| `AUTO_ATTACH_IMAGE_FILTERS` | `True` | bool | Attach each model's own settings panel to it, so its settings appear in the chat controls when that model is selected. A single model can opt out with the `disable_image_filter_auto_attach` advanced parameter. |
| `AUTO_DEFAULT_IMAGE_FILTERS` | `True` | bool | Keep attached image filters enabled by default per chat. Re-asserted on every catalog metadata sync. |

Related (existing) valves:

| Valve | Default | Purpose |
|-------|---------|---------|
| `MODEL_CATALOG_REFRESH_SECONDS` | `3600` | TTL governing how often the image catalog is re-fetched from `/api/v1/models?output_modalities=image`. A change of `API_KEY` refetches immediately rather than waiting the window out: both the model-list clock and the contract-sweep clock are stamped with the credential that asked, so the new account is never answered from the previous one's state, and the same account inside the window still reads from cache. |

Tuning hints:

- **Disabling image generation completely**:
  `ENABLE_OPENROUTER_IMAGE_GENERATION=False`. Pure-image-only models
  vanish from the dropdown on next sync; multimodal models remain
  (they're in the chat catalog). The Image Generation tool's panel is
  unaffected — it is built from the contract sweep the tool valves pay
  for. To stop that read too, turn all four image filter valves off.
- **Want filters created but not auto-attached**: set
  `AUTO_INSTALL_IMAGE_FILTERS=True`, `AUTO_ATTACH_IMAGE_FILTERS=False`.
  Useful for testing — admins can attach manually via Admin → Models
  → [model row] → Filters.
- **Want auto-attach but not auto-default**:
  `AUTO_DEFAULT_IMAGE_FILTERS=False`. The filter shows in Integrations
  menu as off-by-default; users opt in per chat.

---

## Errors and troubleshooting

### `OR Web Tools` filter showing on image models / 404 "No endpoints found that support tool use"

If the user sees the OR Web Tools filter toggle on an image model
(e.g. Sourceful Riverflow) and enabling it causes a 404, the
capability gate may not be working. The pipe excludes **picture-only**
and video-generation models from Web Tools attach: a model whose whole
answer is a picture, or a clip, is never given the Web Tools filter,
whatever the attach valves are set to. A model that answers with text
as well as pictures is a chat model that can draw, and it **keeps** the
Web Tools filter alongside the Image Generation toggle — the two are
decided from the same four facts, so a 404 here means a text+image row
is being read as picture-only.

If a model is mis-detected, check its `architecture.output_modalities`
in the OpenRouter catalog — the gate fires only for a model whose
`output_modalities` carry `image` and **not** `text`. A row carrying
both is a chat model. Toggle
`ENABLE_OPENROUTER_IMAGE_GENERATION` off → save → on → save to force a
catalog sync; the gate is re-evaluated each sync.

### Pure-image-only model not appearing in dropdown

The catalog hasn't been fetched yet, or the master switch is off.
Check:

- `ENABLE_OPENROUTER_IMAGE_GENERATION=True` is set.
- The pipe has been called at least once with a logged-in user.
- The pipe's API key is valid — `pipes()` returns early without
  registering the image catalog if auth fails.
- Check the pipe logs for `Registered N OpenRouter image-output
  model(s) into the catalog.` — if missing, the fetch failed
  silently (the call is wrapped in a try/except that logs a warning).

### Multimodal image model (gpt-5-image, gemini-image) appears but no image filter is attached

The filter installer didn't run, or the catalog metadata sync hasn't
completed since install. Check:

- `AUTO_INSTALL_IMAGE_FILTERS=True` and `AUTO_ATTACH_IMAGE_FILTERS=True`.
- Admin → Functions has an entry named after that model.
- The pipe's log has no **WARNING** for `OpenRouter Image filter ensure failed`
  or `OpenRouter Fusion filter ensure failed`. Either means the installer could
  not run for that whole refresh — usually a locked or dropped database — and it
  left every model exactly as it was rather than detaching anything. A restart
  re-runs the installer; the next model catalog fetch retries on its own.
- `OpenRouter Fusion filter ensure failed`, `OpenRouter Web Tools filter
  ensure failed`, `OpenRouter Image Gen filter ensure failed`, `OpenRouter
  Direct Uploads filter ensure failed` and `OpenRouter Image filter ensure
  failed` are warn-once lines: the first occurrence of each cause is `WARNING`,
  and a fault that outlives one catalogue pass repeats at `DEBUG` with the
  traceback still attached. The image line warns once per cause — per exception
  class, for as long as the fault lasts — so a worker that has been up for hours
  with the fault live shows nothing at `WARNING` for it; look for that line at
  `DEBUG` too before concluding the installer ran fine.
- Restart the pipe to force a fresh `pipes()` cycle, or toggle
  `AUTO_ATTACH_IMAGE_FILTERS` off → save → on → save.

### Two `openrouter_image_gen` entries in Admin → Functions

A duplicate — `openrouter_image_gen` and `openrouter_image_gen_1` — is
surfaced by a `Multiple ... candidates found` warning in the pipe's log, written
once for a given set of rows after each restart and again when the set changes
(a repeat of the same set is written at `DEBUG`, and a set the pipe has forgotten
out of its 300 most recent filter-row warnings is written again). The
pipe uses the **active, most recently updated** of the two, and it reads the
selected model from that same row, so a duplicate left behind by an older
version does not change which model is drawn. Delete the one you do not want
from Admin → Functions; the pipe will keep the other one up to date.

That row is the row *this* pipe maintains. A workspace running two pipe copies keeps two
image-generation rows, and each reads its own, so a second copy never picks up the first
copy's admin's `IMAGE_GENERATION_MODEL` and starts from the pipe's own drawing-model
default instead. The second copy gets its row at the next model-list refresh; the entry
you see under the other copy's id is not yours to edit.

### A setting I expected is not in the model's panel

That model does not publish it. The panel lists what the model told
OpenRouter it accepts, so a missing setting means the model would not
have honoured it. Type `help` to the model to see its published list.

A model that publishes size tiers shows them as **Resolution**, with no box
to type exact pixels into, because such a model takes tiers and no pixel
sizes. **Output size** is there when the model publishes sizes, and on a model
that publishes no settings at all; a model that publishes settings without a
size or size tiers has none. Models that answer only with an image also
carry Provider options,
Reference images and Reference image links — so on those, if what you
want is a provider-specific setting the panel does not name, put it in
**Provider options** as a JSON object keyed by the company's OpenRouter
name.

If a model has **no panel at all**, its settings list has never been read
successfully — the next refresh retries. It still generates images
meanwhile, using its own defaults.

### A choice is marked as accepted by only some providers

Some models are served by several companies that do not all accept the
same values. Rather than hide a value one of them does take, the panel
offers it and says so on the control. Choosing it pins the request to the
companies that do accept it, so the value is sent and used — you are not
told anything, because there is nothing to report. Where OpenRouter names
none of those companies for routing, the value is still sent and a warning
says so beforehand. If you have pinned a company yourself, your pin wins
and the value goes to it as typed.

### A value I typed was rejected as invalid JSON

Settings that take a list or an object — a provider's own options,
usually — are typed as JSON. If what you typed starts with `[` or `{`
it has to be valid JSON, and the error names the setting it came from.
A bare number is read as a number, since several provider options take
one. Everything else is sent as the text you typed and does not need
quoting. `NaN`, `Infinity` and numbers too large to write down are
refused rather than sent.

### The picture appeared in stages, or the status line kept moving

Some companies render an image in passes and publish that they can send
it as it goes. Where every company that could serve the request does,
the request asks for that form and each preview is reported on the
status line — provided the request asks for one image and carries no
input reference; see [Previews, not partial
results](#previews-not-partial-results) for what suppresses it
otherwise. A `n` sent as a quoted number (`"2"`) is not a count to the
pipe and does not suppress previews. A model that draws in text rather than pixels — SVG —
streams that text instead of preview pictures, and that is reported once
as `Drawing the image…`. No model published today does both: the only
endpoints offering the streamed form are OpenAI's, and they send preview
pictures, so nothing currently reaches that second line. Either way the
finished image is what lands in the chat, and follow-up edits behave
exactly as they do otherwise.

If a streamed generation stops before the finished image arrives, it is
a failed generation and there is nothing to salvage. It costs nothing:
OpenRouter bills image generation all or nothing, so previews already
delivered are not charged. Re-submit to retry. A stream that breaks
*after* the finished image arrived is the other case: the picture is
still delivered and still billed, and it is also counted as one request
failure and clears none of that user's recorded failures.

A stream that breaks *after* the finished image has arrived is different:
that image is delivered as usual, and the run is billed for it. The
reason it broke is appended to the answer next to the image, so the
user is told what happened in the same message that carries the
picture.

The same salvage covers a failure of the pipe's *own* progress channel,
not only of OpenRouter's stream. The progress lines are handed to the
chat's event emitter, so an emitter that cannot take one is the pipe's
problem to absorb rather than the user's to read about: the image is
delivered, the run is billed, the generation settles as a success, and
the reason appended next to the picture names the progress channel
rather than OpenRouter's connection. Before any image has arrived there
is nothing to salvage, and the failure surfaces as what it is.

### The reply was too large to read

The pipe lost the reply while reading it, most often because the connection to
OpenRouter broke partway. The pipe reads the whole reply of an image generation
either way: the reply is received in bounded chunks and each picture in it is
streamed to disk as it arrives, behind a fixed 2 GiB per-item receive ceiling, so
a large picture is not refused for its size and the reply is always read to its
end. A picture past that ceiling is refused with a message naming it, after the
reply's usage has been recorded; everything else in the reply is unaffected.

If the connection itself dropped before the finished image arrived, the image
has by then been generated and billed, but the pipe holds no picture from it and
no usage figures for it, so nothing is delivered and the generation's cost is not
recorded.

Ask for fewer images in one request, or ask for a smaller picture, and try again.

### Image generation succeeds but no image renders inline

Check:

- The OpenRouter response has `message.images` populated (not an
  empty list).
- The image made it through the pipe's 2 GiB per-item receive
  ceiling — a larger one is refused with a message naming the ceiling
  rather than stored.
- The pipe has filesystem write access to its temp dir and OWUI
  storage (Local/S3/GCS/Azure) is healthy.
- Check the pipe logs for storage errors. A dedicated image model's reply
  that says its pictures were not saved because they are larger than Max
  Upload Size (Admin Panel > Settings > Documents) was refused by that
  setting, and one that says they could not be saved to Open WebUI storage
  failed there. Neither counts toward pausing the user.

### Body validation error mentioning `image_config`

Multimodal models carry their settings to OpenRouter in one object called
`image_config`, and the pipe checks the request against its own schema
before sending it. If the pipe log shows a validation error naming
`image_config`, that object was rejected as the wrong shape — it has to be
a set of named settings, and something upstream supplied a single value
instead.

Nothing an administrator sets in Valves can cause this, and nothing a user
types in a settings panel can either: both write named settings. It means
the running code has been modified or a hand-edited bundle is installed.
Reinstall the released bundle. Image generation on models that answer only
with a picture is unaffected — those requests do not carry this object.

---

## Architecture overview

Roughly, in order of who-calls-who:

```
pipes()
  ├─ ensure chat catalog loaded
  ├─ ensure video catalog loaded
  │     ├─ each /videos/models and /models/<id>/endpoints read capped
  │     │  at 15s by the pipe; the whole modality sweep capped at 45s,
  │     │  so the number of video models never becomes the time the
  │     │  picker takes to appear; a model whose read did not finish
  │     │  is published without its input kinds for that pass
  │     └─ the retry clock is stamped once an attempt completes --
  │        a failed or empty fetch, or a successful registration --
  │        but not while the sweep is still running, so a fetch
  │        cancelled mid-sweep neither loses the video models nor
  │        suppresses the next attempt
  └─ ensure_image_catalog_loaded()   <- called on every build; the master
        valve is checked INSIDE it, not at this call site, and the refresh
        is single-flight, on two locks. Concurrent callers on a cold
        cache queue on the model-list lock and one caller fetches, the
        rest re-check the clocks behind it and take the catalogue that
        fetch produced. A refresh that fails or returns nothing is still
        one refresh, and it stamps both the model clock and the contract
        clock, so the retry after an OpenRouter outage waits out
        MODEL_CATALOG_REFRESH_SECONDS. That is the price of collapsing a
        burst of waiters onto one failed pass, and it is what makes this
        loader behave like the video one.
        The contract sweep behind it holds a second lock, and that is
        what the request path's contract opt-out actually buys: such a
        caller takes the model-list lock and never queues behind a sweep
        it did not ask for. The two locks are adjacent, not nested, so a
        cancellation between them leaves the models registered and the
        model clock stamped -- strictly better than one lock held across
        both halves, where a cancellation mid-sweep lost the models and
        the clock together. Both clocks are stamped with the credential
        that asked, under one shared account stamp, so a key change reads
        as stale on both at once and the new account is never answered
        from the old one's state.
          ├─ if ENABLE_OPENROUTER_IMAGE_GENERATION is off: drop any models
          │  registered while it was on, then call set_image_endpoints({})
          │  with known_ids = the ids the registry can still route to -- so
          │  the contracts of the models just dropped go with them and a
          │  text+image chat model's own contract stays -- ahead of the TTL
          │  check, which is why the picker empties on this build rather
          │  than a TTL later -- then, if any of the four image filter
          │  valves is on, fall through to the contract branch below
          │  without registering the fetched list: the tool's panel is
          │  built from the sweep, but the models stay out of the picker.
          │  With all four off, return here.
          ├─ TTL-gated fetch (cache_seconds = MODEL_CATALOG_REFRESH_SECONDS)
          ├─ /api/v1/models?output_modalities=image via OpenRouterImageClient
          ├─ if any of the four image filter valves is on —
          │  AUTO_INSTALL_IMAGE_FILTERS, AUTO_ATTACH_IMAGE_FILTERS,
          │  AUTO_INSTALL_IMAGE_GEN_FILTER or AUTO_ATTACH_IMAGE_GEN_FILTER,
          │  the last two of which build the inline Image Generation tool's
          │  own controls — read each model's published contract
          │  from /api/v1/images/models/<id>/endpoints — 8 reads at a time,
          │  whole sweep capped at 45s by the pipe; a model that could not
          │  be read this pass keeps its last good record. With all four off,
          │  nothing consumes a contract and none is read.
          ├─ a sweep the 45s budget cut off leaves the contract clock
          │  unsatisfied and records the models it abandoned, so the next
          │  refresh under the same base URL and key, inside the window,
          │  re-reads only those. The debt belongs to the identity that
          │  incurred it and is discarded when the contracts are unbound —
          │  a repoint at another base URL or key, or a cycle of
          │  ENABLE_OPENROUTER_IMAGE_GENERATION — because the next sweep
          │  after either is a full one. A repair that
          │  is itself cut off is the second consecutive cut-off, and it
          │  is NOT paid for on the next build: the debt is state, not a
          │  deadline, so the latch is spent, the clock stays stamped, and
          │  the rest of the window is quiet. Those models are paid at the
          │  next TTL, where the sweep runs anyway. A sweep that finishes
          │  its work clears what was owed. An endpoint that stays slow
          │  therefore costs one repair, not one sweep per model-list
          │  build for the rest of the hour; what the person sees instead
          │  is that the models the second sweep gave up on have an empty
          │  settings panel until the next TTL. An empty settings panel
          │  means "not read yet", not "no options"
          └─ register_image_models()
                ├─ skip multimodal (text in output_modalities)
                ├─ a sweep that completes with 0 models does NOT call
                │  this with an empty list: it keeps every model the
                │  image catalog itself registered and logs, once, that
                │  the previous set was kept. A provider withdrawal is
                │  not distinguishable from a 200 with an empty data
                │  array -- which is what a proxy, a CDN or an upstream
                │  edge in front of OpenRouter answers with -- and the
                │  clients collapse a 200 with no data key, and a 200
                │  carrying a proxy error body, to the same empty list.
                │  A model the chat /models catalog also publishes is
                │  spared by that chat provenance, not by being unowned:
                │  it stays a chat-catalog model and is retired only when
                │  /models stops listing it. A non-empty sweep that stops
                │  listing a model still retires it. A fetch that raised
                │  retires nothing.
                │  The cost: a genuine *total* withdrawal is not honoured
                │  until the worker restarts or
                │  ENABLE_OPENROUTER_IMAGE_GENERATION is toggled off and
                │  on, because no non-empty answer will ever arrive to
                │  reconcile it. Open WebUI keeps its previous base-model
                │  list on an empty answer for the same reason. Turning
                │  the valve off still clears the catalog outright.
                │  Honoured in the model list: the Open WebUI model row
                │  is retired by the model-editor flow, not by this sweep
                ├─ publish as one run of plain assignments with no await
                │  between them, so no request sees a half-updated catalog
                └─ features = {"image_output", "image_gen_tool"}, plus
                   {"vision", "file_input"} when the model takes images in

  └─ if AUTO_INSTALL_IMAGE_FILTERS:
        ensure_openrouter_image_filter_function_ids(available_models)
          ├─ one settings row per image model, built from its own contract
          ├─ a model with no readable contract gets none, and one whose panel
          │  is already installed keeps it until a refresh reads it
          ├─ each install in own try/except — partial failures isolated
          └─ retire rows left over from the fixed-variant design
             (only rows this copy installed, or that carry no
             openrouter_pipe:installed_by record at all); the ids it
             retires come off filterIds and defaultFilterIds alike on
             that branch, whichever of the two image valves is on

  └─ catalog_manager._update_or_insert_model_with_metadata()
        ├─ pipe_capabilities.image_output gate
        ├─ web_tools_supported = ... and not picture_only
        ├─ _apply_list_filter_ids(meta_dict)       — writes filterIds
        │     (retired_ids: the ids this pass deactivated, off both lists)
        └─ _apply_list_default_filter_ids(meta_dict) — writes defaultFilterIds
              (retired_ids reach the prune here too)

settings-row inlet (Open WebUI runs this before the pipe sees the body)
  ├─ model gate: every id form OWUI produces, and no other model
  ├─ parse the free-text provider options and reference links
  ├─ merge the chosen values into body.image_config, per key
  ├─ typed values parsed as JSON only when they open a container
  └─ provider options and reference choices go to the pipe's metadata key

A field the inlet refuses aborts the turn, and the caller's body is left exactly as it
was handed over. Open WebUI passes `form_data` into a filter by reference and re-raises
whatever the filter raises, so the caller never gets the body back: any merge applied
before the refusal would stand on a turn that is not going to be sent, half-rewritten
and naming choices the user did not finish making. Every fallible parse therefore runs
before the single write into `image_config`, and the refusal still names the field the
user typed. The refusal itself is not softened — a value that cannot be sent is refused
rather than dropped, because a silently dropped one produces a request that looks
configured and is not.

pipe(body, ...)
  └─ orchestrator._inject_image_modalities(body)
        ├─ no-op if model not in registry or its row carries no image_output feature
        ├─ pure-image: body["modalities"] = ["image"]
        └─ multimodal: body["modalities"] = ["image", "text"]

  └─ orchestrator: uses_dedicated_image_api(spec) chooses the transport
        ├─ image-only model → POST /api/v1/images
        │     ├─ image_config split against the model's published record
        │     ├─ what the record names goes top-level; a provider setting
        │     │  it names goes under provider.options.<slug>
        │     ├─ whatever was withheld is reported to the user
        │     ├─ each returned image persisted → file URL
        │     └─ renders "![alt](file_url)"
        └─ multimodal model → chat completions
              ├─ image_config fitted to the same kind of record, with any
              │  provider setting kept inside image_config
              ├─ the size tier leaves as image_config.image_size
              ├─ response carries message.images
              ├─ chat_completions_adapter parses message.images
              ├─ streaming_core materialises the entry → persists → file URL
              ├─ streaming_core renders "![alt](file_url)"
              └─ an entry carrying no image is reported, not rendered
                 (the server tool obeys the same tier rule, and an item
                  with no image in result / imageUrl / imageB64 warns)
  └─ OWUI renders inline image
```

**One place decides the transport.** `uses_dedicated_image_api()` in
[`models/registry.py`](../open_webui_openrouter_pipe/models/registry.py) is
the only answer to "does this model go to the image endpoint". It says yes
when the model's published `output_modalities` contain `image` and do not
contain `text`. Everything that needs to know asks it: the request
dispatch, the data-retention gate, the `help` reply, and the settings-row
installer — which is handed the answer as an argument it cannot omit,
rather than working it out a second time. Two readings of that question
would let a request open one transport while being prepared for the other.

Note what does *not* decide it: the `modalities` written into the body a
few lines earlier. That value is prepared for every image-output model,
but a model that goes to the image endpoint has its request built fresh
from prompt and settings, so its `modalities` is never sent. It is the
multimodal models, staying on chat completions, that actually carry it.

**Turning the feature off.** With `ENABLE_OPENROUTER_IMAGE_GENERATION` set
to `False`, the pipe drops the models registered while it was on, together
with the published contracts of the models it dropped -- a server tool still
naming one of them in its metadata finds no contract to read. The narrowing
is to the ids the registry can still route to, so a text+image chat model,
which this valve does not drop, keeps its own. It also discards whatever a
cut-off sweep left owed under this base URL and key, so the first sweep
after the valve comes back on reads every model rather than only the ones
an earlier identity's sweep never finished. The drop runs on the next
model-list build, ahead of the catalogue refresh window, so the models are
gone from that same model list rather than lingering for up to
`MODEL_CATALOG_REFRESH_SECONDS`. The published-contract sweep is unaffected
while an image filter valve is on: the Image Generation tool's controls
keep being built from it, and only the models stay out of the picker.
Nothing is read at all only when all four image filter valves are off.

Key invariant: **both branches render the same markdown**. Multimodal
models keep the streaming path that has always handled them, and both
produce `![alt](file_url)`. That is what keeps iterative editing working:
the next request re-parses that markdown back into an input image.

Both branches also read the same contract. A multimodal model never
reaches the image endpoint, but it still gets a settings row built from
its published record, and its `image_config` is put through that record on
the way out: a value outside the published domain is withheld and reported
rather than sent, and a key no record names is withheld too. Where the two
differ is where a provider-specific setting may sit. OpenRouter's image
schema defines a `provider.options` block keyed by provider; its chat
schema does not — the chat provider block is closed (`additionalProperties:
false`) and lists no `options` — and OpenRouter documents chat's
`image_config` as "provider-specific image configuration options" in its
own right. So on chat completions a provider setting the record does name
stays inside `image_config`. A model whose contract is not in hand is left
as it arrived; a read that failed is not a contract that shrank.

The size tier is the one name the two routes spell differently. The record
publishes it as `resolution`, the filter writes that name and the pipe checks
the value under it, but on `/responses` and `/chat/completions` OpenRouter
reads the tier only as `image_config.image_size` and accepts `resolution`
without acting on it: a tier sent under that name comes back at the model's
default size, with no error. So on the chat routes the tier always leaves as
`image_size`, whether or not the contract was in hand. The image endpoint
keeps `resolution`, the name it reads.
A read of one model's `/images/models/<id>/endpoints` that fails is paced
for 30 seconds: the generations in that window make no request and get back
exactly what the failed read returned, and a read that succeeds clears the
window. Both the cached records and that window belong to one credential: a
change of `BASE_URL` or `API_KEY` drops them together, so the new
credential's first read is made rather than paced, and a read that is still
in flight when the credential changes
answers the caller that asked for it and is published to no one. The
registry's own store is kept per credential target too, the pair above:
the published contracts a second installed copy's sweep read stay under
that copy's own pair rather than being withdrawn when the first copy
builds, and a real change of pair rebinds that identity to its own
records instead of deleting them. The registry's owed set — the contract
reads a cut-off sweep did not finish — belongs to that same identity and
is dropped with it, beside the published contracts it was owed for.

Key files:

- [`integrations/image_catalog.py`](../open_webui_openrouter_pipe/integrations/image_catalog.py)
  — TTL-gated catalog fetch and the bounded sweep that reads each model's
  published contract.
- [`integrations/image_client.py`](../open_webui_openrouter_pipe/integrations/image_client.py)
  — HTTP client for the image model catalog, the per-model endpoint record
  that publishes which knobs a model accepts, and image generation itself.
- [`integrations/image.py`](../open_webui_openrouter_pipe/integrations/image.py)
  — `ImageGenerationAdapter`: runs the image-endpoint request end to end,
  and on the chat side fits a multimodal model's `image_config` to its
  record. Either way it gates each requested knob against what the model
  published, reports the ones it withheld, persists the returned images
  and renders the markdown.
- [`integrations/provider_options.py`](../open_webui_openrouter_pipe/integrations/provider_options.py)
  — the single reader of a request's provider block, the per-transport set
  of provider keys OpenRouter documents, and the choice of which provider
  slug carries a value that cannot be duplicated across providers.
- [`integrations/image_help.py`](../open_webui_openrouter_pipe/integrations/image_help.py)
  — `_IMAGE_PER_MODEL_HELP_DATA` (per-model prose), `render_image_help()`
  (control list read from the model's endpoint record).
- [`filters/image_filter_renderer.py`](../open_webui_openrouter_pipe/filters/image_filter_renderer.py)
  — `build_image_model_filter_spec()` turns a model's endpoint record into
  its knob set, taking `dedicated_image_api` as a required keyword because
  the three always-on controls belong only to models on the image endpoint;
  `render_image_model_filter_source()` renders one settings row from that.
- [`filters/filter_manager.py::ensure_openrouter_image_filter_function_ids`](../open_webui_openrouter_pipe/filters/filter_manager.py)
  — installs rows in OWUI Functions table; returns per-model id mapping.
- [`models/catalog_manager.py`](../open_webui_openrouter_pipe/models/catalog_manager.py)
  — `_apply_list_filter_ids`, `_apply_list_default_filter_ids`,
  `pipe_capabilities.image_output` gate, capability-gated
  `web_tools_supported` exclusion.
- [`models/registry.py`](../open_webui_openrouter_pipe/models/registry.py)
  — `uses_dedicated_image_api` (the transport decision) and
  `register_image_models` (atomic registry merge with stale-norm cleanup;
  multimodal dedupe).
- [`requests/orchestrator.py::_inject_image_modalities`](../open_webui_openrouter_pipe/requests/orchestrator.py)
  — body modalities injection, and the dispatch that follows it.
- [`api/transforms.py`](../open_webui_openrouter_pipe/api/transforms.py)
  — `CompletionsBody`, whose `image_config` field is a mapping of named
  settings (`dict[str, Any] | None`).
- [`core/config.py`](../open_webui_openrouter_pipe/core/config.py)
  — the image valves and `_OPENROUTER_IMAGE_FILTER_MARKER`, the marker that
  identifies a settings row this pipe installed.

Also involved, shared with other features:

- [`api/gateway/chat_completions_adapter.py`](../open_webui_openrouter_pipe/api/gateway/chat_completions_adapter.py)
  — reads `message.images` off a chat response.
- [`streaming/streaming_core.py`](../open_webui_openrouter_pipe/streaming/streaming_core.py)
  — materialises those images, persists them and renders the markdown, via
  `_persist_generated_image`. A picture that arrives as an `http(s)` address is put to
  the SSRF address gate before it is published, on the same terms as one the person
  typed: a download that failed and a store that did not succeed both leave the
  provider's own link in play, and a refused one — or one the
  gate reaches no verdict on — is left out of the reply with an `Images: skipped N (...)`
  status. A public link the pipe merely failed to download is still published.
- [`storage/owui_files.py`](../open_webui_openrouter_pipe/storage/owui_files.py)
  — `OwuiFileGateway.upload_to_owui_storage`, the single write into OWUI
  file storage used by both branches.
- The legacy `openrouter_image_gen` filter (OpenAI Responses-tool wiring),
  which is a separate feature on its own valves.

### `_inject_image_modalities()` (orchestrator)

The body modification happens at [`requests/orchestrator.py`](../open_webui_openrouter_pipe/requests/orchestrator.py)
in `_inject_image_modalities()`. Its decision logic, with the debug
logging that follows it left out:

```python
def _inject_image_modalities(body, *, logger=None):
    if not isinstance(body, dict):
        return
    raw_model = body.get("model")
    if not isinstance(raw_model, str) or not raw_model:
        return
    if "modalities" in body:
        return
    spec = OpenRouterModelRegistry.spec(raw_model)
    if not isinstance(spec, dict):
        return
    if "image_output" not in set(spec.get("features") or set()):
        return
    out_mods = (spec.get("architecture") or {}).get("output_modalities") or []
    if "text" in out_mods:
        body["modalities"] = ["image", "text"]
    else:
        body["modalities"] = ["image"]
```

Key behavior:

- **No-op on non-image models.** No injection unless the model's
  catalogue row carries the `image_output` feature. The worked example is
  `openrouter/auto`: it publishes `output_modalities: ["text", "image"]`,
  but `is_image_output_architecture` refuses a Router row, so it carries no
  `image_output` feature and gets no `modalities` from here either.
- **Respects user override.** If `body.modalities` is already set
  (manual config or an older settings row), the orchestrator leaves it
  alone.
- **Pure-image gets `["image"]`**, multimodal gets `["image", "text"]`.

It runs on every request, before the transport is chosen, so a model bound
for the image endpoint is written too — and, as above, that value is not
what routes it and is not sent. On chat completions the value does go out,
and asking for both modalities is what gets a multimodal model to answer
with a picture as well as text.

---

## Limitations and non-goals

- **Synchronous only.** Image generation is a single request, whichever
  transport it takes — no polling lifecycle, no resume, no disconnect
  recovery.
  If the request fails or the user disconnects, the generation is lost.
  Re-submit to retry.
- **Previews, not partial results.** A few providers — currently only
  OpenAI's — render an image in passes and publish
  `supports_streaming: true` on their endpoint record. Where every
  endpoint that could serve the request publishes it, the pipe asks for
  the streamed form and reports each preview as a status line, so the
  chat shows movement instead of a spinner — provided the request asks
  for one image and carries no input reference. The carve-out fires only
  when `n` is a non-boolean `int` greater than 1, so `n` absent, `1`, a
  value that is not an `int` at all, or an `int` of 0 or less all stream;
  a `n` sent as a quoted number such as `"2"` is not a count to the pipe
  and does not suppress previews. A request that carries an input
  reference does not stream either, whatever `n` says. A model that streams a
  text-based format instead of preview pictures — SVG — sends text
  chunks, which OpenRouter's images API documents as its own event; the
  pipe reports that once as "Drawing the image…". No recorded contract
  combines the two, because every Recraft vector endpoint publishes
  `supports_streaming: false`, so nothing reaches that line today; it
  becomes reachable the day a vendor enables streaming on a vector model.
  Either way the answer is the
  same `![alt](file_url)` markdown built from the finished image, so
  nothing downstream — including iterative editing — sees a difference.
  A stream that ends before the finished image is a failed generation:
  OpenRouter bills image generation all-or-nothing, so previews already
  delivered cost nothing and there is nothing to salvage. A stream that
  breaks after the finished image arrived still delivers that image, and
  is billed for it, and the user is told what went wrong in the answer
  beside it; it is also counted as one request failure and clears none of
  that user's recorded failures.
- **No batch generation.** One request, one image (or set of images
  the model emits per turn). For batch use, send multiple chats.
- **Multimodal models may emit text without an image.** GPT-5 Image
  and Gemini Image variants decide based on prompt. Be explicit in
  the prompt ("generate an image of...") if you want guaranteed
  image output.
- **No video output from these models.** Image-output models do not
  generate video. For video, use the
  [video-generation feature](openrouter_video_generation.md).
