# OpenRouter Video Generation

This pipe exposes OpenRouter's twenty-nine (29) async video-generation models as
selectable chat models in Open WebUI. You pick a video model in the chat
header (just like any other LLM), type a prompt, and the pipe submits a
job, polls until completion, downloads the generated video into Open WebUI
file storage, and renders it inline with a `<video>` tag.

The feature is on by default (`ENABLE_VIDEO_GENERATION=True`). If you want
to disable it, set that valve to `False` in Admin → Functions → OpenRouter
pipe → Valves. That also deactivates every installed per-model video
filter row on the next `pipes()` call; `AUTO_INSTALL_VIDEO_FILTERS` is the
install valve for that family. Turning it back on re-activates a filter the
pipe itself switched off whose family's install valve, `AUTO_INSTALL_VIDEO_FILTERS`, is still on; a
row that valve has retired stays off until that valve comes back on. A row the pipe re-arms comes back private rather than shared: Open WebUI puts every filter marked Global at the front of every model's list, so a row an admin made Global is made private again in the same write that re-enables it. The pipe keeps a fingerprint of the filter's settings (valve values, name and Default Filter tick) from the moment it switches it off. A change to them afterwards is read as an edit and the filter still comes back; switching it on or off by hand, or saving the same values again, is read as the admin's choice and the filter stays as the admin left it. A change and a switch by hand made between two model-list refreshes read as an edit, so the filter comes back that once. A filter an earlier version switched off has no fingerprint and behaves as before: a later write by an admin leaves it off. The rows are
identified by their source, so a copy you made by hand of one of these
filters' source is switched off too.

## Table of contents

- [Quickstart](#quickstart)
- [Video models](#video-models)
- [Per-model deep dive](#per-model-deep-dive)
- [Per-model parameter reference](#per-model-parameter-reference)
- [Filter UserValve identifiers (master reference)](#filter-uservalve-identifiers-master-reference)
- [The chat filter UI (UserValves)](#the-chat-filter-ui-uservalves)
- [The `help` command](#the-help-command)
- [Frame images and image-to-video](#frame-images-and-image-to-video)
- [Attachments that are not frames](#attachments-that-are-not-frames)
- [Multimodal references (Wan 2.7)](#multimodal-references-wan-27)
- [Provider passthrough](#provider-passthrough)
- [Pricing and cost display](#pricing-and-cost-display)
- [Output rendering and message format](#output-rendering-and-message-format)
- [Resume, recovery, and disconnect resilience](#resume-recovery-and-disconnect-resilience)
- [Concurrency limits](#concurrency-limits)
- [Configuration valves (admin)](#configuration-valves-admin)
- [Errors and troubleshooting](#errors-and-troubleshooting)
- [Architecture overview](#architecture-overview)

---

## Quickstart

### For end users

1. Open a chat in Open WebUI.
2. In the model picker, choose any model whose name starts with the
   provider's name (e.g. `Google: Veo 3.1 Lite`, `OpenAI: Sora 2 Pro`,
   `Alibaba: Wan 2.7`). Video models look like normal chat models — they
   are not in a separate menu.
3. (Optional) Open the Integrations menu (puzzle-piece icon below the
   prompt input). The matching `Veo 3.1 Lite` (or whichever model) filter
   should already be toggled on. This is the **per-model filter** that
   exposes parameter knobs for that model.
4. (Optional) Click the per-model filter's settings icon to set
   per-message overrides — duration, aspect ratio, resolution, audio,
   negative prompt, etc. Which of them appear depends on the model:
   each filter draws only the controls that model publishes.
5. (Optional) Attach one or two images. The first image becomes the
   `first_frame`, and if you attach two and the model supports
   `last_frame`, the second becomes the closing frame. Say in your message
   what the pictures are for and that is what they become: ask to start or
   end on a picture and they are frames; give them roles, such as a
   character, a place or a style, and they go in as references on a model
   that takes reference pictures. See
   [Attachments that are not frames](#attachments-that-are-not-frames).
6. Type your prompt and press send.
7. The chat shows a status line while the job runs — submitting, then
   whatever the provider reports while it works, then downloading — and
   a closing line when it finishes. Where a charge above zero is
   reported it lands on that final status line, as long as usage details
   are on: that is your own Show usage details setting once you have set
   it, and the site default your administrator chooses until then; with
   usage details off the line carries the elapsed time alone. Generation
   typically takes 30s–4min depending on the model and duration.
8. The final message renders an inline video player. Click play.

### Model-specific help in chat

Typing the literal word `help` (no other text) into a chat against any
video model returns a research-grounded model-specific help blurb covering:

- What the model is best known for
- Output capabilities (durations, aspect ratios, resolutions, frames, audio, seed)
- Every filter knob exposed for this model and what it does
- 3–4 tips and pitfalls

A model OpenRouter has listed since the curated help was written has no entry of its
own, and gets the fallback card instead. That card carries the same **Controls** section
the curated cards do, read off that model's own filter, and a retention line, and it
reports the pipe's own answer in whichever of its three states applies: the model is
ZDR-capable, it is not, or OpenRouter's ZDR list has not been read yet, so the pipe has
not established this either way. The curated cards make no ZDR claim at all.

That card reports the roster's verdict, not admissibility: a model the roster names is
still refused when the turn asks for Zero Data Retention, because no video request can
carry the control. A "ZDR-capable" video card is therefore not a promise that such a
turn will be sent -- see [Zero Data Retention](openrouter_zdr.md).

It quotes no rates: what a model charges is on OpenRouter's pricing page.

This is the fastest way to learn a model without leaving the chat. Try
it on each video model — the answers are different for every one.

### For administrators

Out-of-the-box defaults are sensible for most deployments:

```
ENABLE_VIDEO_GENERATION = True
AUTO_INSTALL_VIDEO_FILTERS = True       # creates per-model filter rows
AUTO_ATTACH_VIDEO_FILTERS = True        # attaches each filter to its model
AUTO_DEFAULT_VIDEO_FILTERS = True       # filter is on-by-default per chat
MAX_CONCURRENT_VIDEO_GENS = 2           # global cap per pipe process
MAX_CONCURRENT_VIDEO_GENS_PER_USER = 2  # per-user cap
DISABLE_BUILTIN_TOOLS_ON_MEDIA_MODELS = True   # see below
```

#### Built-in tools on video models

A video model answers with a clip, not a tool call. Offering it Open WebUI's
built-in tools usually ends in a turn that fails or comes back empty, and the
cause is hard to spot because the model's `Built-in tools` box still looks
ticked.

With `DISABLE_BUILTIN_TOOLS_ON_MEDIA_MODELS` on, which is the default, the pipe
unticks that box on each video model at the moment it first adds the model, so
the state is visible on the model's page rather than being applied invisibly at
request time. Tick it back on for a model if you want tools there — your choice
is kept, because the pipe fills this setting in only where a model has none yet.

The same setting covers image models. It needs `UPDATE_MODEL_CAPABILITIES` on,
since that is the switch that lets the pipe write to capability boxes at all.

#### File context on video models

`UPDATE_MODEL_CAPABILITIES` also unticks Open WebUI's `File context` box on
video and image models, whatever `DISABLE_BUILTIN_TOOLS_ON_MEDIA_MODELS` is set
to. Left on — Open WebUI's own default — an attachment makes Open WebUI run an
extra billed round-trip that turns the conversation into search queries and
pastes the retrieved text into what was meant to be a video prompt. As with the
tools box, the pipe fills it in only where a model has no setting yet. The `Files` box inside
`Built-in tools` follows from that same untick, and the pipe records which of those boxes it
filled under the model's own `openrouter_pipe` metadata, so a box you set by hand is neither
recorded as the pipe's nor changed by it; a row filled by an earlier version carries no such
record and is left exactly as it is.

Turning it off has a second, wanted effect: attachments a video model was sent
then stay in the chat as normal attachments as well, instead of being taken out
of the request. See
[Attachments that are not frames](#attachments-that-are-not-frames).

If the per-model filters do not appear in the Integrations menu, check:
- `AUTO_INSTALL_VIDEO_FILTERS` and `AUTO_ATTACH_VIDEO_FILTERS` are both
  `True`. While `AUTO_INSTALL_VIDEO_FILTERS` is off, an already-installed
  filter is never rewritten, so a fix shipped in a newer release is not
  delivered; the pipe writes a warning to its log naming any filter whose
  stored version is out of date.
- The pipe has been called at least once with a logged-in user.
- The model's catalogue entry published something. An entry that publishes no video
  contract at all gets no filter and no refresh — the pipe writes one INFO line per
  such model naming it, "publishes no video contract, so no OpenRouter Video Generation
  filter is installed or refreshed for it". Absence of an "Updating" line for a model
  is otherwise indistinguishable from this valve being off, which is why the line is
  written at all.
- Open WebUI's own Admin → Functions screen lists one entry per catalogued video model,
  named ` Veo 3.1 Lite`,
  ` Seedance 2.0`, etc. (note the leading space — that's intentional, see
  [The chat filter UI](#the-chat-filter-ui-uservalves)).

**Access control for non-admin users.** Video models are inserted PRIVATE
by default per the standard `NEW_MODEL_ACCESS_CONTROL` valve (default
`admins`). Non-admin users will not see video models in the picker until
an admin explicitly grants access via Admin → Models → [video model row]
→ Access. The pipe's auto-attach and auto-default behaviour fully
prepares the model row beforehand (filter wired, defaulted on, ready to
generate), so the per-model access grant is the only manual step
required. This is intentional policy — video generation is heavyweight
enough that operators usually want admin-curated access.

**Auto-default re-assert.** The per-model filter is re-defaulted to
enabled on every catalog metadata sync, which runs on a catalog or settings
change rather than on every model-list build. If you manually disable a video filter for a chat, the next sync
will re-default it. Set `AUTO_DEFAULT_VIDEO_FILTERS=False` to opt out
of the re-assert.

See [Configuration valves](#configuration-valves-admin) for the full list of video valves.

---

## Video models

| Model id | Display name | Best for | Audio | Seed | Frames |
|----------|--------------|----------|:----:|:----:|:------:|
| `google/veo-3.1` | Google: Veo 3.1 | Flagship hero shots; best prompt adherence; native synchronised audio with ~120ms lip-sync; up to 4K. | ✅ | ✅ | first + last |
| `google/veo-3.1-fast` | Google: Veo 3.1 Fast | Drafting/iteration at close to Veo 3.1 quality; A/B-testing concepts; image-to-video. | ✅ | ✅ | first + last |
| `google/veo-3.1-lite` | Google: Veo 3.1 Lite | Lightest Veo tier; high-volume / batch / consumer-app integrations; same speed as Fast. | ✅ | ✅ | first + last |
| `kwaivgi/kling-video-o1` | Kling: Video O1 | Cinematic film-grade clips, character/identity consistency, physics-aware human motion. No deterministic seed. | ✅ | ❌ | first + last |
| `kwaivgi/kling-v3.0-pro` | Kling: Video v3.0 Pro | Top tier of Kling v3.0 — higher visual quality and motion fidelity than Standard; granular 3–15s clips; first/last-frame anchoring. New `cfg_scale` knob. No deterministic seed. | ✅ | ❌ | first + last |
| `kwaivgi/kling-v3.0-std` | Kling: Video v3.0 Standard | Standard tier of Kling v3.0 — same capability matrix as Pro; granular 3–15s clips; first/last-frame anchoring. New `cfg_scale` knob. No deterministic seed. | ✅ | ❌ | first + last |
| `minimax/hailuo-2.3` | MiniMax: Hailuo 2.3 | State-of-the-art human physics and emotional micro-expressions; fluid + cloth + fire dynamics. **Silent — no audio.** | ❌ | — | first only |
| `minimax/hailuo-3` | MiniMax: H3 | Lightweight open-weights model for instruction-guided edits and controlled content; the one that renders legible text and brand marks. 2K only. | ✅ | ❌ | first + last |
| `alibaba/wan-2.7` | Alibaba: Wan 2.7 | Image-grid reference control, generated lip-sync across languages, FLF2V. Tuned for character-led narrative. Clip and voice references are published but not declared as input, so they are not offered. | ✅ | ✅ | first + last |
| `alibaba/wan-2.6` | Alibaba: Wan 2.6 | Feature-rich Wan tier with multi-shot storyboarding, 24fps, dialogue + lip-sync, shot_type cinematography. **First-frame only.** | ✅ | ✅ | first only |
| `bytedance/seedance-1-5-pro` | ByteDance: Seedance 1.5 Pro | First Dual-Branch DiT with native unified video+audio, multilingual lip-sync, 21 exact pixel sizes. | ✅ | ✅ | first + last |
| `bytedance/seedance-2.0` | ByteDance: Seedance 2.0 | Universal Reference (text + 9 images + 3 video/audio), best character consistency for branded/series content. | ✅ | ✅ | first + last |
| `bytedance/seedance-2.0-fast` | ByteDance: Seedance 2.0 Fast | Speed-optimised Seedance 2.0; 480p/720p only; ideal for drafts and bulk pipelines. | ✅ | ✅ | first + last |
| `bytedance/seedance-2.5` | ByteDance: Seedance 2.5 | Longest single take in the catalogue at 30s; long-form storytelling, reference-driven generation, editing and extending existing clips. 480p/720p. | ✅ | ✅ | first + last |
| `openai/sora-2-pro` | OpenAI: Sora 2 Pro | Physics-accurate motion + world-state persistence across multi-shot sequences. 20s clips. **Text-only — no frame images.** | ✅ | ❌ | none |
| `x-ai/grok-imagine-video` | SpaceXAI: Grok Imagine Video | Fast iteration with per-second duration control (any integer 1–15s, 24fps); 7 aspect ratios; image-to-video via first frame. | — | — | first only |
| `x-ai/grok-imagine-video-1.5` | SpaceXAI: Grok Imagine Video 1.5 | Same per-second granularity and seven framings, now up to 1080p, so drafting rough and finishing sharp is one control change. No provider parameters at all. | — | — | first only |
| `black-forest-labs/flux-3-video` | Black Forest Labs: FLUX.3 Video | Keyframe-driven shots with opening and closing stills, and continuation of an existing clip so long sequences can be built a segment at a time. Up to 20s at 1080p. | ✅ | ❌ | first + last |
| `runway/gen-4.5` | Runway: Gen-4.5 | Cinematic text- and image-to-video with strong motion and close prompt adherence; deliberately narrow — 720p, 16:9 or 9:16, 2–10s. | ❌ | ✅ | first only |
| `runway/aleph-2` | Runway: Aleph 2.0 | In-context **video editor**: applies an instruction across footage you attach while leaving the rest untouched. Length and size come from your clip, not from a control. | ❌ | ✅ | none |
| `alibaba/happyhorse-1.1` | Alibaba: HappyHorse 1.1 | Unusually wide framing range — the usual five plus ultrawide 21:9 and tall 9:21 — in 3–15s clips at 720p or 1080p; 1.1 refines 1.0 with the same controls. | — | ✅ | first only |
| `alibaba/happyhorse-1.0` | Alibaba: HappyHorse 1.0 | The first HappyHorse tier, same controls and framings as 1.1; reach for it only to pin 1.0's exact generation behaviour. | — | ✅ | first only |
| `alibaba/wan-3.0` | Alibaba: Wan 3.0 | Generalist default: the widest duration range here (2–30s), three resolutions to 1080p, generated audio and a seed. No provider parameters. | ✅ | ✅ | first only |
| `alibaba/wan-3.0-prime` | Alibaba: Wan 3.0 Prime | The higher-fidelity Wan 3.0 tier; identical controls, so a prompt moves between the two unchanged. | ✅ | ✅ | first only |
| `minimax/hailuo-3-max` | MiniMax: H3 Max | Widest framing in the MiniMax line including 21:9; 5–15s at 480p or 768p; bookend with first and last frames. No seed. | ❌ | ❌ | first + last |
| `bytedance/seedance-2.0-mini` | ByteDance: Seedance 2.0 Mini | The lightest Seedance tier, and the only model taking text, image, video and audio together. | ✅ | ✅ | first + last |
| `heygen/avatar-iv` | HeyGen: Avatar IV | Animates one photograph into a lip-synced talking head. Length comes from the speech, not a control; nine provider parameters carry the voice and staging. | ❌ | ❌ | — |
| `black-forest-labs/flux-video-edit` | Black Forest Labs: FLUX Video Edit | Edits footage you supply. Length, framing and resolution all come from your clip, so it publishes no generation controls. | ❌ | ❌ | — |
| `black-forest-labs/flux-video-upscale` | Black Forest Labs: FLUX Video Upscale | Enlarges footage 1.5–3×, in either a faithful mode that sharpens the source or an inventive mode that restores detail. | ❌ | ❌ | — |

A `—` in the Audio or Seed column means OpenRouter publishes nothing
either way for that model. The control is still offered, and whatever the
model does by default is what you get — so test one short clip rather than
assuming.

Pick model selection rules of thumb:

- **Speed matters most** → Veo 3.1 Lite, Seedance 2.0 Fast, or Grok Imagine Video, whose 1-second duration granularity lets a draft be as short as you ask for.
- **Hero shot for client work** → Veo 3.1 (full) or Seedance 2.0.
- **Multi-shot story with consistent characters** → Wan 2.7 or Seedance 2.0.
- **Dialogue / lip-sync** → Wan 2.7 or Seedance 1.5 Pro, both generating the voice from your prompt. No model in this catalog declares audio input, so conditioning on a voice you supply is not available through the pipe.
- **Physics realism / human motion** → Sora 2 Pro, Hailuo 2.3.
- **Longest clip** → Seedance 2.5 (30s), then FLUX.3 Video and Sora 2 Pro (20s each).
- **Long sequence in pieces** → FLUX.3 Video, which continues an existing clip so you can build and redirect a segment at a time.
- **Exact clip length (e.g. precisely 7s)** → most models here take any whole number of seconds inside their range; only Veo 3.1 (all three tiers), Kling O1, Hailuo 2.3, Wan 2.6 and Sora 2 Pro are locked to fixed steps. For anything shorter than 2s, the Grok Imagine Video tiers are the only ones that start at 1.
- **Editing footage you already have** → Aleph 2.0 is built for it: attach the clip and describe the change. H3 and Seedance 2.5 also take an instruction against footage you supply, alongside the scenes they generate from scratch. All three need an administrator to have turned on sending media to a file host before an attached clip can reach the model at all.
- **Legible text or a brand mark in shot** → H3, which is built for controlled rendering rather than free-running scenes.
- **Ultrawide framing (21:9)** → nine models offer it: both HappyHorse tiers, all four Seedance, FLUX.3 Video, H3 and Aleph 2.0.
- **Very tall framing (9:21)** → five: both HappyHorse tiers and Seedance 1.5 Pro, 2.0 and 2.0 Fast. Seedance 2.5 does not publish it.
- **No audio needed** → Hailuo 2.3, Gen-4.5 and Aleph 2.0 are silent, or set `Audio = off` on Veo Lite.

---

## Per-model deep dive

This section is a written-up companion to the in-chat `help` command, not a
copy of what it prints. It covers what each model is for and how to prompt
it. `help` covers that too, and then adds what the model can output, the
controls its panel draws — all read from OpenRouter when you ask, so
where the two disagree, `help` is the one that is current.
Skip to a model that matches your use case, or read them all to get a feel
for the catalog. The descriptions draw on what OpenRouter publishes about
each model together with public research on its reputation, papers, and
signature features.

### Google: Veo 3.1

> **id**: `google/veo-3.1`

Google DeepMind's flagship video model, positioned for production-quality
output where visual fidelity is the priority — commercial deliverables,
hero shots, and cinematic sequences. Its standout trait is jointly-diffused
native audio: dialogue, SFX, and ambience are generated alongside the
video in a single pass with lip-sync within roughly 120ms. Compared to
Fast and Lite, the full tier delivers sharper motion, stronger prompt
adherence, finer texture/lighting detail, and access to 4K output. It also leads
MovieGenBench evaluations on
overall preference and prompt-following accuracy.

**Tips & pitfalls**

- Write prompts like a shot list: structure as Camera/Lens, Subject,
  Action, Environment, Lighting, Style, Audio — Veo 3.1 responds far
  better to film-industry vocabulary than conversational prose.
- Specify audio explicitly. If you leave dialogue, SFX, or ambience
  undefined, Veo defaults to rushed reads, mismatched ambience, or
  unwanted on-screen subtitles — quote dialogue with `(no subtitles)`
  to suppress captions.
- Known weak spots: in-video text rendering is unreliable, hands and
  limbs can warp, multi-subject scenes drift, and exact object counts
  break down past ~15 items. Use a negative prompt covering "no
  warping, no duplicate limbs, no face distortion, no floating objects"
  and prefer "a small group" over hard numbers.
- Keep one dominant action per 8-second clip; conflicting simultaneous
  actions destabilise physics. For longer narratives, generate separate
  clips and stitch with last-frame conditioning rather than overloading
  one prompt.

### Google: Veo 3.1 Fast

> **id**: `google/veo-3.1-fast`

The speed-optimised tier of Veo 3.1, generating 4-, 6-, or 8-second
clips up to 4K with native synchronised audio, rendering faster than
full Veo 3.1. Editor blind tests
put its quality close to the full tier's, making
it the workhorse choice for drafting, A/B-testing creative concepts,
batch ad and social content, and image-to-video work where dialogue and
SFX must land in sync.

**Tips & pitfalls**

- Front-load one clear shot: cinematography + subject + action +
  context + style/audio in plain prose, one idea per clip — multi-subject
  scenes and crowded actions remain a weak spot.
- Use first/last frame for controlled transitions: describe the
  transformation between the two stills (e.g. "camera arcs 180°,
  lighting shifts cool→warm"), not the stills themselves; mismatched
  aspect/lighting causes identity pops.
- Audio is generated from prompt cues — describe ambient sound,
  dialogue, and SFX explicitly, otherwise you get generic ambience;
  turning audio off avoids out-of-sync lip movement on talking heads.
- At 8s, faces and logos can drift partway through. Lock with reference
  text, reuse a seed when iterating, and use the negative prompt to
  exclude common failures ("no text overlays, no extra fingers, no
  warped logos").

### Google: Veo 3.1 Lite

> **id**: `google/veo-3.1-lite`

Google's lightest Veo 3.1 tier, positioned for high-volume video
applications and rapid iteration. It matches Veo 3.1 Fast's latency —
making it the go-to pick for batch pipelines, social automation, and
consumer-app integrations. Tradeoffs: a hard cap at
1080p (no 4K), no video extension, and slightly less polished visual
fidelity, but it retains native synchronised audio.

**Tips & pitfalls**

- Upgrade to Veo 3.1 (full) when you need a final hero cut, 4K output,
  or video extension — Lite caps at 1080p and cannot extend an existing
  clip.
- Lite is tuned for "Cinematic Control" prompts — explicit camera
  directives like "slow pan", "low-angle tilt", and named lighting
  setups land more reliably than vague mood descriptors.
- For complex multi-subject scenes or fine character consistency,
  expect more retries than the full tier — generate a small batch with
  different seeds rather than over-engineering one prompt.
- Download outputs immediately: Google retains generated video URIs for
  only ~2 days before they expire.

### Kling: Video O1

> **id**: `kwaivgi/kling-video-o1`

Kuaishou's Kling Video O1 is best known for cinematic, film-grade output
with strong character and subject consistency, "director-like memory"
that locks identities across shots, and physics-aware human motion
(weight, momentum, fabric, water) that holds up better than most peers.
It shines at reference-driven workflows — mixing characters/props
across multi-shot sequences — and at previsualisation, marketing assets,
and short narrative clips where camera language (tracking, push-in,
aerial) matters.

**Tips & pitfalls**

- Write like a director, not a tagger: lead with camera (wide / slow
  dolly-in / tracking) and motivate the camera move narratively — Kling
  responds to cinematic intent more than object lists.
- Be explicit about motion physics and end state: describe how a body
  or fabric moves and how the shot resolves; vague motion or missing
  end-states cause stalls and rubbery limbs.
- Use the negative prompt as guardrails (e.g. "blurry text, extra
  fingers, warped face") rather than burying don'ts in the main prompt
  — Kling honours negatives well.
- No seed control is exposed, so don't expect bit-exact repeats; lock
  look via reference frames (first/last) and tight prompt language
  instead, and avoid on-screen text (Kling renders text poorly).

---

### Kling: Video v3.0 Pro

> **id**: `kwaivgi/kling-v3.0-pro`

Kuaishou's top tier of Kling v3.0 and the highest-quality Kling SKU
here — sharper detail, stronger character consistency and richer motion
than Standard. Clips run 3 to 15 seconds at 720p in 16:9, 9:16 or 1:1,
with both endpoints anchorable and native audio. Best for hero shots,
marketing deliverables and pre-vis where quality is the priority. Pro
and Standard publish an identical knob set; the difference is output
quality, so iterate on Standard and finish here.

**Tips & pitfalls**

- Kling responds to cinematic intent: describe the camera move (slow
  dolly-in, tracking), the motion physics and the end state, rather than
  listing what is in the frame.
- No seed is exposed (`seed: false`), so re-running the same prompt does
  not reproduce the same clip. Lock the look with `first_frame` /
  `last_frame` and the negative prompt instead.
- `cfg_scale` is new in v3.0 and absent from the older O1 SKU. Leave it at
  0 for the provider default, or raise it when the prompt must be followed
  strictly at the cost of creative variation.

---

### Kling: Video v3.0 Standard

> **id**: `kwaivgi/kling-v3.0-std`

The standard tier of Kling v3.0, with exactly the same capability
surface as Pro — 3-to-15-second clips at 720p in 16:9, 9:16 or 1:1, both
endpoints anchorable, native audio. Best for prompt iteration, drafts
and bulk runs where throughput matters more than the last few percent of
polish.

**Tips & pitfalls**

- Draft here and switch to Pro for finals. Because the knob set is
  identical, a prompt that works on Standard works unchanged on Pro.
- Same cinematic-intent prompting as Pro: camera move, motion physics,
  end state.
- No seed is exposed (`seed: false`) — lock the look with `first_frame` /
  `last_frame` and the negative prompt.
- `cfg_scale` behaves as it does on Pro: 0 for the provider default,
  higher for stricter prompt adherence.

---

### MiniMax: Hailuo 2.3

> **id**: `minimax/hailuo-2.3`

MiniMax's flagship video model, best known for state-of-the-art human
physics and character motion — fluid full-body choreography, accurate
limb tracking, and lifelike facial micro-expressions that read as
genuine emotion rather than uncanny animation. It excels at
physics-heavy dynamics (rigid body, fluids, cloth, fire) where most
rivals fall apart, and renders cinematic 1080p output with strong camera
control and stylisation across photoreal, anime, illustration, and
ink-wash looks.

**Tips & pitfalls**

- **No audio**: Hailuo 2.3 is silent — you must add dialogue, SFX, and
  music in post; the catalog confirms `generate_audio=false`.
- **First-frame only**: 2.3 dropped last-frame conditioning that 2.0
  had, so you can anchor the opening still but cannot pin the ending —
  plan motion to flow forward from the first frame.
- **Reference pictures are not used**: OpenRouter's description mentions
  references, but a test on 24 October 2026 found the clip opening on the
  first picture exactly and never using the second, so the pipe sends this
  model frames only and names the other pictures as not sent. See
  [Attachments that are not frames](#attachments-that-are-not-frames).
- Hailuo rewards specific physical and emotional direction (e.g.
  "tight smile turning to laughter," "cloth catches the wind, then
  settles") far more than other models — vague prompts under-use its
  physics strengths.
- `prompt_optimizer` rewrites/expands your prompt for better adherence;
  turn it off only when you have a deliberately precise prompt.
  `fast_pretreatment` runs that same step more quickly with a small loss
  of quality — handy for batch runs, otherwise leave it alone.

### Alibaba: Wan 2.7

> **id**: `alibaba/wan-2.7`

Alibaba Tongyi Lab's flagship multimodal video model, unifying text,
image, audio, and video conditioning in a single 27B-parameter Diffusion
Transformer with Flow Matching. Its standout capability is
multi-reference control: lock subject identity, props and visual style
across new scenes by feeding a grid of reference images, plus last-frame
anchoring. Alibaba describes reference clips and voice conditioning for
this model, but OpenRouter reports it as taking only text and pictures,
so neither is offered here. A "Thinking
Mode" planner that improves coherence on dialogue- and character-led
shots — at the cost of weaker fast-motion physics than Seedance 2.0.

**Tips & pitfalls**

- Pick the right reference channel: use the images array to lock
  appearance, wardrobe, props (it works like a 9-image storyboard grid
  in 2.7); use the video / videos passthrough for motion style, camera
  language, or vocal timbre transfer.
- For talking-head and dialogue clips, supply an audio reference —
  Wan 2.7's automatic lip-sync matches mouth shapes to the supplied
  speech in the target language, a headline upgrade over 2.6.
- Wan 2.7 is tuned for character-led, narrative content; for fast
  sports/action shots its physics still trails Seedance 2.0 and Runway
  Gen-4, so add explicit motion verbs and a negative prompt against
  blur/morphing.
- Wan 2.7's instruction-following changed vs 2.6, so prompts calibrated
  on 2.6 may drift; lean on `prompt_extend = on` when prompts are
  short, but turn it off when you've already written a precise
  multi-shot storyboard.

### Alibaba: Wan 2.6

> **id**: `alibaba/wan-2.6`

Alibaba's most feature-rich video generation model (Dec 2025), supporting
10+ unified visual creation capabilities (text-to-video, image-to-video,
reference-to-video, voiceover, action generation, role-play, editing) on
a 14B-parameter MoE architecture. Best known for multi-shot
1080p @ 24fps generation with synchronised native audio (multi-speaker
dialogue, lip-sync, voice/music conditioning) and intelligent multi-shot
narrative storyboarding that holds character and lighting consistency
across cuts. Pick 2.6 over 2.7 when you want the well-tuned
generation pipeline; pick 2.7 only if you specifically need last-frame
control, 9-grid input, instruction-based editing, or stronger physics.

**Tips & pitfalls**

- **First-frame ONLY**: Wan 2.6 supports `first_frame` image
  conditioning but has no `last_frame`. To define both endpoints of a
  clip, you must upgrade to Wan 2.7 — don't try to fake it through
  prompts.
- **Reference pictures are not used**: OpenRouter's description mentions
  references, but a test on 24 October 2026 found the job accepted and
  billed with the pictures ignored, so the pipe sends this model frames
  only and names the other pictures as not sent. For pictures that fix a
  character or a place, use Wan 2.7. See
  [Attachments that are not frames](#attachments-that-are-not-frames).
- `shot_type` controls camera framing/composition (e.g. values like
  `medium_to_closeup`), used for cinematic shot intent; this knob was
  removed in 2.7. For multi-shot scripts, write scene-timed segments in
  the prompt itself.
- Use `enable_prompt_expansion` (LLM-based prompt rewriter) for short
  or terse prompts — it adds camera and lighting detail for you; turn it
  OFF when you've already crafted a long, precise prompt.
- Audio reference files must be 3–30s, WAV/MP3, max 15 MB; clips longer
  than the video get truncated and shorter clips leave a silent tail.
  Two-speaker dialogue tends to collapse to one dominant voice —
  generate single-speaker clips and composite.

### ByteDance: Seedance 1.5 Pro

> **id**: `bytedance/seedance-1-5-pro`

ByteDance's first foundation model to natively generate video and audio
in a single unified pass, using a 4.5B-parameter Dual-Branch Diffusion
Transformer with a cross-modal joint module that locks phonemes to
visemes and physics events to audio spikes at millisecond precision.
Pick 1.5 Pro over Seedance 2.0 when you want the older,
production-validated audio-visual workflow; it offers 1080p output, the
wider 4–12s duration window, and reliable
multilingual lip-sync (Mandarin, English, Japanese, Korean, Spanish, plus
dialects).

**Tips & pitfalls**

- Toggle Audio off for silent B-roll, layout passes, or anything you'll
  dub later.
- Use 1.5 Pro for short, repeatable clips with simple camera work and
  known-good prompts; switch to 2.0 only when you need richer multimodal
  references, 4K output, or longer 15s shots — 1.5 Pro caps at 1080p
  and 12s.
- Long durations drift: 4–6s clips stay on-model, but 10–12s shots show
  face drift, color shift, and continuity errors — chain shorter shots
  with `last_frame` anchors and consistent character descriptions.
- `last_frame` is a directional guide, not a pixel-perfect target —
  pick an end frame with framing and lighting close to the start frame,
  or you'll get jumpy transitions in the final second.

### ByteDance: Seedance 2.0

> **id**: `bytedance/seedance-2.0`

ByteDance's flagship multimodal video model, best known for "locked"
character consistency — preserving faces, clothing, accessories, and
small subject details across the duration of a clip and across
multi-shot generations. It stands out for its "Universal Reference"
system that accepts text plus up to 9 images and 3 video/audio clips in
a single generation, letting you direct composition, camera movement,
and character actions from reference assets at once. Unlike 2.0 Fast
(speed over quality) and 1.5 Pro (limited to text + first/last frame),
the full 2.0 variant is the production-quality choice with native audio
(dialogue, ambience, SFX) and multi-shot story coherence.

**Tips & pitfalls**

- Reach for full Seedance 2.0 (not Fast) when you need production
  drafts where identity preservation matters — branded characters,
  story-led scenes, or repeatable creative formats — and accept the
  longer render in exchange for tighter facial/clothing fidelity.
- Long durations (12–15s) still drift more than short ones; for the
  most stable identity, anchor with a reference image AND a clear text
  description of the subject, and prefer 6–10s clips for hero shots.
- The multimodal reference workflow is the headline feature — use
  images for style/identity, video clips for motion/camera language,
  audio for pacing — but keep references coherent; conflicting
  references degrade consistency more than helping it.
- ByteDance gates real-person reference features and identity
  verification due to IP/likeness concerns; expect occasional refusals
  on celebrity or copyrighted-character prompts.

### ByteDance: Seedance 2.0 Fast

> **id**: `bytedance/seedance-2.0-fast`

ByteDance's speed-optimised variant of the Seedance 2.0 family, built on
the same unified multimodal architecture but using distillation and
accelerated sampling to cut generation time relative to standard
Seedance 2.0. Best known for cinematic 480p/720p
output with native audio synchronised in a single pass, support for
text-to-video, image-to-video with first/last frame control, and
multimodal reference-to-video, plus very wide aspect-ratio coverage
including 21:9 cinematic and 9:21.

**Tips & pitfalls**

- Use Fast for drafting, prompt iteration, and bulk pipelines; switch
  to standard Seedance 2.0 for hero shots — Fast trades a small amount
  of motion refinement and detail for the shorter generation time.
- Iterate at 480p and a short duration first, then commit to the
  full-size take.
- This OpenRouter listing does not expose `negative_prompt` and caps at
  720p — for 1080p or text-prompted negatives you need the standard
  2.0 model or another provider.
- `watermark` toggles the visible provider/ByteDance branding overlay
  on the returned MP4, and `req_key` is ByteDance/Volcengine ModelArk's
  internal model-routing identifier — leave both at defaults unless
  your provider explicitly tells you otherwise.

### OpenAI: Sora 2 Pro

> **id**: `openai/sora-2-pro`

OpenAI's flagship video model, best known for physics-accurate motion
(gravity, momentum, fluid dynamics, object permanence — e.g. a missed
basketball realistically rebounds off the backboard) paired with
natively synchronised audio: dialogue, sound effects, and ambient audio
are predicted alongside the frames rather than dubbed in, so footsteps
land on the correct frame and lip-sync stays tight. Its standout
differentiator is world-state persistence across multi-shot sequences —
characters, props, and spatial relationships stay consistent across
cuts, enabling cohesive short-form storytelling. In this catalog it
also runs to 20-second clips — only Seedance 2.5's 30s goes longer —
at full 1080p.

**Tips & pitfalls**

- **Text-to-video only here**: this catalog entry has no
  `frame_image` support, so you can't seed it with a start/end image —
  drive the result entirely from prompt language.
- Long takes at 1080p render slowly — community tests report 2–5
  minutes for a 20s clip and much longer at peak, so prefer 4–8s 720p
  for iteration and reserve 16–20s 1080p for finals.
- Plays to its strengths on physics, motion weight, lighting, and
  ambient/dialogue audio; struggles with on-screen text, brand logos,
  fine hand details, and highly choreographed multi-character action —
  don't ship as-is for client deliverables that depend on legible text.
- `Quality` and `Style` are passthrough hints OpenRouter forwards; the
  OpenAI Videos API itself doesn't expose a discrete quality enum
  (resolution drives the tier), so treat them as soft hints rather than
  guaranteed switches.

### SpaceXAI: Grok Imagine Video

> **id**: `x-ai/grok-imagine-video`

SpaceXAI's fast text-, image-, and reference-conditioned video generator,
producing short clips at 24fps in 480p or 720p across seven aspect
ratios. Its standout differentiator is how short it will go: any
integer from 1 to 15 seconds, starting at 1 — the lowest floor in the
catalog, where the next shortest models start at 2. That makes it well
suited to rapid iteration and high-volume production.

**Tips & pitfalls**

- Duration is any integer 1–15 seconds, so a draft can be as short as a
  single second.
- Two resolutions only: 480p for iteration and 720p for finishing. There
  is no 1080p/4K tier.
- **Silent — no audio generation.** Pair with external audio in post if
  needed.
- Single-frame conditioning only: `first_frame` is supported,
  `last_frame` is not. Use Veo 3.1 or Kling if you need both endpoints
  locked.
- No negative prompt — this model accepts no provider parameters at all.
- OpenRouter publishes nothing either way about audio or a seed here. Both
  controls are offered and the model's own behaviour decides, so try one
  short clip before planning around either.

---

### SpaceXAI: Grok Imagine Video 1.5

> **id**: `x-ai/grok-imagine-video-1.5`

The successor tier, built for the same fast iteration and adding a 1080p
finishing resolution the original stops short of. Duration is any whole
number of seconds from 1 to 15, so you can draft an idea as a two-second
clip and only commit to a full-length take once the prompt is right.
Seven framings — more
than most models — including the 3:2 and 2:3 photographic shapes its
neighbours skip. Works from a text prompt alone or from a supplied
opening still, and accepts no provider parameters at all, which makes it
one of the simplest models here to drive.

**Tips & pitfalls**

- Draft at 480p and one or two seconds; the composition reads clearly
  enough at the low tier to judge before committing to 1080p.
- 3:2 and 2:3 are worth remembering when a clip has to sit alongside
  photography.
- No provider parameters exist to fall back on — everything has to come
  from the prompt and the controls.
- Nothing is published either way about audio or a seed. Both controls
  are offered and the model's default applies.

---

### Black Forest Labs: FLUX.3 Video

> **id**: `black-forest-labs/flux-3-video`

Text- and image-to-video built around controlled, keyframe-driven shots.
You can hand it an opening still, a closing still, or both, and it fills
in the motion between them — and it will continue an existing clip rather
than only starting a new one, so a long sequence can be built a segment at
a time instead of being asked for in one go. Clips run 5 to 20 seconds at
720p or 1080p, across six framings from ultrawide 21:9 through to vertical
9:16, with audio generated alongside the picture.

**Tips & pitfalls**

- Anchor both ends when you know where the shot should finish; a closing
  frame is what separates this from a model you can only point at a
  starting still.
- Build long sequences as a chain of continuations rather than one very
  long request — each segment stays sharper and you can redirect between
  them.
- No deterministic seed, so an idea you like cannot be re-rolled exactly.
  Save the clip you want before iterating on the prompt.
- `safety_tolerance` and `version` are the two provider parameters, both
  free text.

---

### ByteDance: Seedance 2.5

> **id**: `bytedance/seedance-2.5`

The long-form member of the Seedance family: 30 seconds in a single clip,
twice what most video models will give you, aimed at storytelling that has
to hold together across that span. Reference-driven generation, editing an
existing clip, and extending one that already exists. Takes an opening
still, a closing still, or both, offers six framings including ultrawide
21:9, generates audio, and honours a seed. Output is 480p or 720p, with
twelve exact canvas sizes if you need to pin dimensions.

**Tips & pitfalls**

- The 30-second ceiling is the reason to pick this model; if your shot is
  under 10 seconds another model will usually cover it.
- Lock a seed before refining — over a half-minute clip an unseeded re-roll
  changes far more than the line you edited.
- Long clips reward one continuous action described plainly over a list of
  cuts. Ask for a scene, not a sequence of shots.
- `watermark`, `req_key` and `output_format` are the provider parameters.

---

### MiniMax: H3

> **id**: `minimax/hailuo-3`

A lightweight open-weights model aimed at precise, instruction-guided work
rather than free-running scenes. The one to reach for when the clip has to
carry legible text or a brand mark correctly, or when you want an edit
applied to supplied footage instead of a scene invented from scratch.
Everything it makes is 2K — there is no lower tier to trade down to —
across six framings from ultrawide 21:9 to vertical 9:16, in clips of 5 to
15 seconds, with audio.

**Tips & pitfalls**

- Write the instruction, not the scene. This model rewards precise wording
  over atmosphere.
- Put any text you need rendered in quotes exactly as it should appear,
  capitalisation included.
- Every clip is 2K, so there is no lower resolution to draft at. Keep
  drafts short instead and lengthen once the prompt is right.
- Trim the reference set to the images that are doing work; each extra one
  is another thing the model has to reconcile.
- No deterministic seed, so an exact re-run is not available.
- `aigc_watermark` is the single provider parameter.

---

### Runway: Aleph 2.0

> **id**: `runway/aleph-2`

An in-context **video editor**, not a text-to-video model. You attach
footage and give an instruction — change the weather, replace what is on
the wall, take the parked cars out of the street — and it applies that
across the clip while leaving everything you did not ask about alone.
Keyframes let you show it what a moment should look like instead of
describing it. Because the work is done on your footage, the length and
the dimensions of the result come from the clip you supply rather than
from a control here; the eight framings it publishes run from 21:9 down to
9:16. It honours a seed and adds no audio.

**Tips & pitfalls**

- Attach the clip you want edited. There is nothing to work from if no
  footage arrives with the instruction.
- Name the change and nothing else. Re-describing the whole scene invites
  the model to redo parts you wanted kept.
- One instruction per pass holds up far better than a list; run a second
  pass for the second change and you keep the ability to reject either.
- There is no duration, resolution or size control — trim the footage to
  what you want before sending it.
- Batch small corrections into a single pass where you can, rather than
  sending a string of one-second fixes. What a model charges is on
  OpenRouter's pricing page.
- `contentModeration` and `keyframes` are the provider parameters, and both are JSON
  documents rather than free text: whatever you type is carried into
  `provider.options` as the string you typed, and the address gate looks inside it, so
  a link written into either document is checked exactly as a link in a reference field
  is, however deeply it is nested.

---

### Runway: Gen-4.5

> **id**: `runway/gen-4.5`

The Runway model that creates the shot in the first place, where Aleph 2.0
edits one you already have. Text- and image-to-video tuned for cinematic
work: strong motion, high visual fidelity, close adherence to what the
prompt asked for. Deliberately narrow — 720p, landscape 16:9 or portrait
9:16 only, clips of 2 to 10 seconds, animated from a single opening still
when you supply one — and that narrowness is the point. It honours a seed
and does not generate audio.

**Tips & pitfalls**

- Write it like a shot list: subject, action, camera move, lens feel,
  lighting. Prompt adherence is this model's strength.
- Two seconds is a real option; stringing several short beats together
  often beats asking for one ten-second take.
- Only a first frame is accepted. Describe where the shot should end up
  rather than expecting to pin it.
- Landscape and portrait are the only framings — no square, no ultrawide.
- `contentModeration` is the single provider parameter.

---

### Alibaba: HappyHorse 1.1

> **id**: `alibaba/happyhorse-1.1`

Text- and image-to-video in 3-to-15-second clips at 720p or 1080p, with an
unusually wide aspect-ratio range: the usual 16:9 / 9:16 / 1:1 / 4:3 / 3:4
plus ultrawide 21:9 and tall 9:21. That makes it a fit for cinematic
letterbox shots and full-bleed vertical formats the 8-second-capped models
cannot cover in one clip. First-frame conditioning and a seed for
reproducible runs. 1.1 refines 1.0 with the same controls.

**Tips & pitfalls**

- Front-load one clear shot in plain prose; one idea per clip holds
  together far better than crowded multi-subject scenes.
- Use a first-frame image to lock the opening composition and identity,
  then describe only the motion that follows.
- Longer durations (10–15s) tax motion and identity consistency harder —
  reuse a seed when iterating so the clip does not drift between runs.
- Nothing is published either way about audio. The control is offered and
  the model's default applies, so test one short clip before planning a
  soundtrack around it.
- No provider parameters at all.

---

### Alibaba: HappyHorse 1.0

> **id**: `alibaba/happyhorse-1.0`

The first HappyHorse tier: the same wide aspect-ratio range including
ultrawide 21:9 and tall 9:21, 3-to-15-second clips at 720p or 1080p,
first-frame conditioning and seed control. Largely superseded by 1.1,
which refines it with the same controls — reach for 1.0 only when you
need to pin the exact 1.0 generation behaviour.

**Tips & pitfalls**

- Prefer 1.1 for new work; it matches 1.0's controls and resolutions.
- Front-load a single clear shot and keep to one idea per clip;
  multi-subject action remains a weak spot.
- Anchor the opening with a first-frame image and reuse a seed across
  iterations to keep identity stable.
- Nothing is published either way about audio — test rather than assume.
- No provider parameters at all.

---

## Per-model parameter reference

This section enumerates exactly which filter knobs each model exposes,
based on the OpenRouter catalog at the time of writing.
The chat-filter UI auto-hides knobs the model does not support, so this table
is also the spec for the **model-specific** knobs you can change per-message.
The table tracks OpenRouter's published contract, which can narrow between
releases, so a value you saved earlier can fall back to the model's own
default — and if the row was not refreshed against a contract that has since
narrowed, it is withheld on the way out and named in the chat instead — see
[The chat filter UI](#the-chat-filter-ui-uservalves).

Attachments Direct Uploads has already taken are not offered here: the
video filter honours the diversion and does not put one back into the
request or into `input_references`.

A video filter attached by hand to a non-video model does nothing: the
filter acts only on a request whose `model` is its own, in any spelling
the picker can hold. Without that, attaching one to a chat model would
take the person's attachments out of the request and record them where
only the video path reads them.

Four further controls are on every video filter and are in none of these
tables, because they are pipe behaviour rather than anything a model
publishes:

- `Reuse previous videos`
- `Clarifying question limit`
- `Which frame to use from previous video`
- `Show what was reused`

`Reuse previous videos` is on by default, and is what makes a follow-up like
"make it black" edit the clip you just got instead of starting an unrelated
new one. Their defaults and ranges are in
[Video Intent Classifier](openrouter_video_intent_classifier.md); when an
admin turns `VIDEO_INTENT_ENABLED` off, all four disappear from the filter.

### Google: Veo 3.1 / Veo 3.1 Fast / Veo 3.1 Lite

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 4, 6, 8 | Three fixed lengths; no values in between. |
| Aspect ratio | Literal | 16:9, 9:16 | Native composition (no crop). |
| Resolution | Literal | 720p, 1080p, 4K (full + Fast); 720p, 1080p (Lite) | 4K is on the full and Fast tiers only; Lite caps at 1080p. |
| Size | Literal | from `supported_sizes` in catalog | Exact pixel dimensions; used when you need a specific canvas. |
| Frames | Literal | auto / none / first_only / first_last | first/last requires both images attached. |
| Negative prompt | str | free text | Routed via `negativePrompt` passthrough. |
| Audio (`generate_audio`) | Literal | model_default / on / off | Off loses the signature joint-diffusion soundtrack. |
| Seed | int | 0 = model default; otherwise 32-bit integer | Same prompt + seed yields a near-identical clip. |
| Person generation | Literal | "" / allow_all / allow_adult / dont_allow / disallow | Safety gate. `dont_allow` is the Gemini API spelling, `disallow` the Vertex AI one. EU/UK/CH/MENA only allow `allow_adult`. |
| Conditioning scale | float | 0.0 = default; 0.0–1.0 | Bounds and behaviour are unsourced — Google documents no `conditioningScale` on any Veo surface. |
| Enhance prompt | Literal | model_default / on / off | Auto-rewrite prompt (officially Veo 2 only on Vertex; provider may ignore). |
| Provider options JSON | str | raw JSON object keyed by provider slug | Escape hatch — see [Provider passthrough](#provider-passthrough). |

### Kling: Video O1

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 5, 10 | Two fixed lengths. |
| Aspect ratio | Literal | 16:9, 9:16, 1:1 | Square output uses 720×720. |
| Resolution | Literal | 720p only | Single tier. |
| Size | Literal | 1280×720, 720×1280, 720×720 | |
| Frames | Literal | auto / none / first_only / first_last | first/last for controlled transitions. |
| Negative prompt | str | free text | Hard guardrails — Kling honours these strongly. |
| Audio (`generate_audio`) | Literal | model_default / on / off | Native ambient audio. |
| Provider options JSON | str | raw JSON | |

**No seed knob** — Kling's catalog says `seed: false`. Lock visual identity via reference frames + prompt language, not bit-exact replay.

### Kling: Video v3.0 Pro / v3.0 Standard

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 3–15 (any integer) | Any whole number of seconds in range. |
| Aspect ratio | Literal | 16:9, 9:16, 1:1 | |
| Resolution | Literal | 720p | The only tier published. |
| Size | Literal | 1280×720, 720×1280, 720×720 | |
| Frames | Literal | auto / none / first_only / first_last | Both endpoints can be locked. |
| Negative prompt | str | free text | Kling honours these strongly. |
| CFG scale | float | 0 = provider default | New in v3.0; higher follows the prompt more strictly. |
| Audio (`generate_audio`) | Literal | model_default / on / off | Native audio generated in the same pass as the picture. |
| Provider options JSON | str | raw JSON | |

**No seed knob** (`seed: false`). Both tiers publish an identical knob set; the difference is output quality.

### MiniMax: Hailuo 2.3

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 6, 10 | |
| Aspect ratio | Literal | 16:9 only | |
| Resolution | Literal | 1080p only | Native HD. |
| Size | Literal | 1920×1080 | Single canvas. |
| Frames | Literal | auto / none | **No `first_only`, no `first_last`** — Hailuo 2.3 dropped last-frame support, and without a last frame `first_only` would send exactly what `auto` sends. |
| Provider options JSON | str | raw JSON | |
| Prompt optimizer | Literal | model_default / on / off | MiniMax server-side prompt rewriter. |
| Fast pretreatment | Literal | model_default / on / off | Quicker optimiser pass; small loss of quality. |
| Seed | int | ≥ 0 | The catalog says nothing either way (`seed: null`), so the control is offered; left at `0` nothing is sent and MiniMax's own behaviour applies. |

**No audio knob** (`generate_audio: false`). **No negative prompt.**

### Alibaba: Wan 2.7

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 2, 3, 4, 5, 6, 7, 8, 9, 10 | Widest 1-second granularity. |
| Aspect ratio | Literal | 16:9, 9:16, 1:1, 4:3, 3:4 | |
| Resolution | Literal | 720p, 1080p | No 4K. |
| Size | Literal | 10 dimensions | Including 1440×1080 broadcast-safe. |
| Frames | Literal | auto / none / first_only / first_last | FLF2V interpolates between two keyframes. |
| Negative prompt | str | free text | Useful against fast-motion artefacts. |
| Audio (`generate_audio`) | Literal | model_default / on / off | Native audio with multi-language lip-sync. |
| Seed | int | 0 / 32-bit int | Multi-shot continuity uses this. |
| Provider options JSON | str | raw JSON | |
| Last image URL | str | URL | Anchor the closing frame. |
| Reference images JSON | str | JSON array | 9-image structured grid for identity, wardrobe and props. |
| Prompt extend | Literal | model_default / on / off | Wan prompt rewriter. |
| Ratio | str | provider-specific string | Non-standard aspect string passthrough. |

### Alibaba: Wan 2.6

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 5, 10 | OpenRouter SKU caps at 10s. |
| Aspect ratio | Literal | 16:9, 9:16 | |
| Resolution | Literal | 720p, 1080p | |
| Size | Literal | 4 dimensions | |
| Frames | Literal | auto / none | **No `first_only`, no `first_last`** — this model takes no last frame, so `first_only` would send exactly what `auto` sends; upgrade to Wan 2.7 for the pair. |
| Negative prompt | str | free text | |
| Audio (`generate_audio`) | Literal | model_default / on / off | Native synchronised audio with multi-speaker dialogue. |
| Seed | int | 0 / 32-bit int | |
| Provider options JSON | str | raw JSON | |
| Audio reference URL | str | URL | WAV/MP3, 3–30s, ≤15 MB; longer clips truncate. |
| Enable prompt expansion | Literal | model_default / on / off | LLM-based prompt rewriter for short prompts. |
| Shot type | str | e.g. `medium_to_closeup` | **Wan 2.6-only** — controls camera framing; removed in 2.7. |

### ByteDance: Seedance 2.0 Fast / Seedance 2.0 / Seedance 1.5 Pro

| Knob | Type | Values (varies by variant) | Notes |
|------|------|----------------------------|-------|
| Duration | Literal | 4–15 (Fast/2.0); 4–12 (1.5 Pro) | Any whole number of seconds in range. |
| Aspect ratio | Literal | 1:1, 3:4, 9:16, 4:3, 16:9, 21:9, 9:21 (+ 9:21 on 1.5 Pro) | Widest aspect coverage. |
| Resolution | Literal | 480p, 720p (Fast); 480p, 720p, 1080p, 4K (2.0); 480p, 720p, 1080p (1.5 Pro) | Only 2.0 reaches 4K. |
| Size | Literal | 13 (2.0 Fast); 25 (2.0); 21 (1.5 Pro); 12 (2.5) | 2.0 publishes the most exact pixel sizes of any catalog model. |
| Frames | Literal | auto / none / first_only / first_last | |
| Audio (`generate_audio`) | Literal | model_default / on / off | Native audio in same pass as video. |
| Seed | int | 0 / 32-bit int | |
| Provider options JSON | str | raw JSON | |
| Watermark | Literal | model_default / on / off | Visible ByteDance watermark on output MP4. |
| Request key | str | provider routing string | Volcengine ModelArk SKU/endpoint identifier. |

**No negative prompt** on any Seedance variant — not in `allowed_passthrough_parameters`.

### OpenAI: Sora 2 Pro

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 4, 8, 12, 16, 20 | 20s clips; only Seedance 2.5 goes longer. |
| Aspect ratio | Literal | 16:9, 9:16 | No square / cinematic widescreen. |
| Resolution | Literal | 720p, 1080p | 1080p is the finishing tier. |
| Size | Literal | 4 dimensions | |
| Audio (`generate_audio`) | Literal | model_default / on / off | Native dialogue, SFX, ambience — Sora's signature. |
| Provider options JSON | str | raw JSON | |
| Quality | Literal | "" / standard / hd | Hint — resolution drives the actual tier. |
| Style | str | free text | Stylistic hint (e.g. `cinematic`, `documentary handheld`). |

**No frames knob** (catalog says `supported_frame_images: null` — text-to-video only). **No seed knob** (`seed: false`). **No negative prompt.**

### SpaceXAI: Grok Imagine Video

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 1–15 (any integer) | 1-second granularity, shared with the 1.5 tier. |
| Aspect ratio | Literal | 16:9, 9:16, 1:1, 4:3, 3:4, 3:2, 2:3 | Seven framings; Aleph 2 publishes these plus 21:9. |
| Resolution | Literal | 480p, 720p | 480p for drafts, 720p for finishing. |
| Size | Literal | 14 dimensions | e.g. 854×480, 1280×720, 720×1280, 480×480. |
| Frames | Literal | first only | Image-to-video via first frame; no last frame. |
| Audio | Literal | model default / on / off | Offered because nothing is published either way; the model's own behaviour decides. |
| Seed | int | 0 = model default | Offered because nothing is published either way; a repeat is likely rather than guaranteed. |
| Provider options JSON | str | raw JSON | |

**No negative prompt** (`allowed_passthrough_parameters` is empty).

---

### SpaceXAI: Grok Imagine Video 1.5

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 1–15 (any integer) | 1-second granularity. |
| Aspect ratio | Literal | 16:9, 9:16, 1:1, 4:3, 3:4, 3:2, 2:3 | Same seven framings as the original tier. |
| Resolution | Literal | 480p, 720p, 1080p | Adds the 1080p finishing tier. |
| Frames | Literal | first only | Image-to-video via first frame; no last frame. |
| Audio | Literal | model default / on / off | Offered because nothing is published either way. |
| Seed | int | 0 = model default | Offered because nothing is published either way. |
| Provider options JSON | str | raw JSON | |

**No size knob** (no fixed dimensions published). **No negative prompt** (`allowed_passthrough_parameters` is empty).

---

### Black Forest Labs: FLUX.3 Video

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 5–20 (any integer) | Any whole number of seconds in range. |
| Aspect ratio | Literal | 21:9, 16:9, 4:3, 1:1, 3:4, 9:16 | |
| Resolution | Literal | 720p, 1080p | 1080p is the finishing tier. |
| Frames | Literal | first only, first + last | Both endpoints can be locked. |
| Audio | Literal | model default / on / off | |
| `safety_tolerance` | str | free text | Provider parameter; no values published. |
| `version` | str | free text | Provider parameter; no values published. |
| Provider options JSON | str | raw JSON | |

**No seed knob** (`seed: false`). **No size knob** (no fixed dimensions published).

---

### ByteDance: Seedance 2.5

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 4–30 (any integer) | Longest single take in the catalog. |
| Aspect ratio | Literal | 16:9, 4:3, 1:1, 3:4, 9:16, 21:9 | |
| Resolution | Literal | 480p, 720p | |
| Size | Literal | 12 dimensions | e.g. 1280×720, 960×960, 720×1280, 1470×630. |
| Frames | Literal | first only, first + last | |
| Audio | Literal | model default / on / off | Generated alongside the picture in a single pass. |
| Seed | int | 0 = model default | |
| Watermark | Literal | model default / on / off | Provider branding overlay. |
| `req_key` | str | free text | Provider-side request identifier. |
| `output_format` | str | free text | Provider parameter; no values published. |
| Provider options JSON | str | raw JSON | |

---

### MiniMax: H3

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 5–15 (any integer) | Any whole number of seconds in range. |
| Aspect ratio | Literal | 21:9, 16:9, 4:3, 1:1, 3:4, 9:16 | |
| Resolution | Literal | 2K | The only tier published; there is no lower one to draft at. |
| Frames | Literal | first only, first + last | |
| Audio | Literal | model default / on / off | |
| `aigc_watermark` | str | free text | Provider parameter; no values published. |
| Provider options JSON | str | raw JSON | |

**No seed knob** (`seed: false`). **No size knob** (no fixed dimensions published).

---

### Runway: Gen-4.5

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 2–10 (any integer) | Any whole number of seconds in range. |
| Aspect ratio | Literal | 16:9, 9:16 | Landscape or portrait only. |
| Resolution | Literal | 720p | The only tier published. |
| Size | Literal | 1280×720, 720×1280 | |
| Frames | Literal | first only | No last frame. |
| Seed | int | 0 = model default | |
| `contentModeration` | str | free text | Provider parameter; no values published. |
| Provider options JSON | str | raw JSON | |

**No audio knob** (`generate_audio: false` — silent output).

---

### Runway: Aleph 2.0

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Aspect ratio | Literal | 16:9, 4:3, 3:2, 1:1, 2:3, 3:4, 9:16, 21:9 | |
| Seed | int | 0 = model default | |
| `contentModeration` | str | JSON object, typed as text | Provider parameter; no values published. The document is carried as the string you typed and the address gate looks inside it, so a link written into it is checked before the request goes out. |
| `keyframes` | str | JSON list, typed as text | Provider parameter; show a moment rather than describing it. Carried and checked on the same terms. |
| Provider options JSON | str | raw JSON | |

**No duration, resolution, size or frames knob.** This is an in-context editor: the clip you attach sets the length and the dimensions of the result, so none of those are published and none are drawn. **No audio knob** (`generate_audio: false`).

---

### Alibaba: HappyHorse 1.1 / HappyHorse 1.0

| Knob | Type | Values | Notes |
|------|------|--------|-------|
| Duration | Literal | 3–15 (any integer) | Any whole number of seconds in range. |
| Aspect ratio | Literal | 16:9, 9:16, 1:1, 4:3, 3:4, 21:9, 9:21 | The only models offering tall 9:21. |
| Resolution | Literal | 720p, 1080p | 1080p is the finishing tier. |
| Size | Literal | 14 dimensions | e.g. 1920×1080, 1080×1920, 2520×1080, 1080×2520. |
| Frames | Literal | first only | No last frame. |
| Audio | Literal | model default / on / off | Offered because nothing is published either way. |
| Seed | int | 0 = model default | |
| Provider options JSON | str | raw JSON | |

**No negative prompt** (`allowed_passthrough_parameters` is empty on both tiers).

---

## Filter UserValve identifiers (master reference)

The per-model parameter tables above use friendly UI labels ("Duration",
"Person generation"). Internally each maps to a Pydantic `UserValves`
field with a `VIDEO_*` identifier rendered into the filter source. Use
this table when grepping the source, writing tests, or programmatically
constructing filter inputs.

`Type` column reads as Pydantic field type. `Default` is the value
treated as "leave model default" (skipped from the request). `Gate` is
the catalog condition under which the valve renders.

A gate written as "publishes X and it is not `false`" is deliberate: a
model that publishes nothing at all about a capability is a different
case from one that publishes it does not have it. The first gets the
control, and leaving the control alone sends nothing so the model's own
default applies; the second gets no control.

### Core UserValves (pre-existing — every variant reuses these)

| Identifier | Type | Default | Maps to API field | Gate (catalog condition) | Exposed on |
|------------|------|---------|-------------------|---------------------------|------------|
| `VIDEO_PROVIDER_OPTIONS_JSON` | `str` | `""` | `provider.options` (raw JSON object keyed by slug) | always | all 29 |
| `VIDEO_DURATION` | `Literal[0, …]` | `0` | top-level `duration` | `supported_durations` non-empty | 25 (all except FLUX Video Edit, FLUX Video Upscale, Avatar IV, Aleph 2.0) |
| `VIDEO_ASPECT_RATIO` | `Literal["", …]` | `""` | top-level `aspect_ratio` | `supported_aspect_ratios` non-empty | 27 (all except FLUX Video Edit, FLUX Video Upscale) |
| `VIDEO_RESOLUTION` | `Literal["", …]` | `""` | top-level `resolution` | `supported_resolutions` non-empty | 26 (all except FLUX Video Edit, FLUX Video Upscale, Aleph 2.0) |
| `VIDEO_SIZE` | `Literal["", …]` | `""` | top-level `size` | `supported_sizes` non-empty | 19 of 29 |
| `VIDEO_FRAME_MODE` | `Literal["auto", "none"]("first_only", "first_last")` | `"auto"` | decides whether chat-attached images go out as `frame_images[]` keyframes or as `input_references[]`, and a request carries one of the two, never both: with `"auto"` the first image (and the last, on a model that takes both ends) are keyframes unless the pictures go in as references; while `Reuse previous videos` is on, words in the message that give the pictures roles send every picture as a reference on a model that takes reference pictures, and words that ask to start or end on a picture keep the keyframes; when the message says neither, or that control is off, more images than the keyframes take, or a clip or a sound file with the pictures, send everything as references on a model that takes them (in the order attached and up to the 16 a request carries; past that the excess is left out and named in the chat), and otherwise only the keyframes are sent and the rest is left out and named in the chat; `"first_only"` and `"first_last"` keep the keyframes and leave out and name anything else; under `"none"` no picture is sent as a frame or as a reference and every picture is left in the request; a clip or a sound file attached alongside is not a picture and is still sent as a reference while the request carries no frame; the chosen value travels in the request metadata as `frame_mode`, and a filter row not refreshed since this rule carries none, which counts as `"auto"` | `supported_frame_images` non-empty | 24 of 29 |
| `VIDEO_NEGATIVE_PROMPT` | `str` | `""` | passthrough `negative_prompt` (or `negativePrompt` on Veo) | `"negative_prompt"` or `"negativePrompt"` in `allowed_passthrough_parameters` | 8 of 29 |
| `VIDEO_GENERATE_AUDIO` | `Literal["model_default", "on", "off"]` | `"model_default"` | top-level `generate_audio` (boolean) | not published as `false` | 22 of 29 |
| `VIDEO_SEED` | `int` (`ge=0`) | `0` | top-level `seed` | not published as `false` | 19 of 29 |
| `VIDEO_AUDIO_URL` | `str` | `""` | passthrough `audio` (URL) | `"audio"` allowed, **and** `audio` withheld only while the model publishes an `input_modalities` list that omits it. A model whose sweep has not been read publishes no such list and is offered every reference control, so the draw set depends on sweep state until the first read that answers, and a model that has been read keeps the input kinds it last published rather than reopening the draw set on every sweep timeout; a chat turn no longer creates that state, since a request-path refresh carries the previous declarations forward | none with the recorded sweep; Wan 2.6 and 2.7 draw it while the sweep is unread |
| `VIDEO_REFERENCE_VIDEO_URL` | `str` | `""` | passthrough `video` | `"video"` allowed, **and** `video` withheld only while the model publishes an `input_modalities` list that omits it — sweep-state dependent as above, and a chat no longer creates the unread state | none with the recorded sweep; Wan 2.7 draws it while the sweep is unread |
| `VIDEO_REFERENCE_VIDEOS_JSON` | `str` (JSON array) | `""` | passthrough `videos` | `"videos"` allowed, **and** `video` withheld only while the model publishes an `input_modalities` list that omits it — sweep-state dependent as above, and a chat no longer creates the unread state | none with the recorded sweep; Wan 2.7 draws it while the sweep is unread |
| `VIDEO_REFERENCE_IMAGES_JSON` | `str` (JSON array) | `""` | passthrough `images` | `"images"` in `allowed_passthrough_parameters` | Wan 2.7 |
| `VIDEO_LAST_IMAGE_URL` | `str` | `""` | passthrough `last_image` | `"last_image"` in `allowed_passthrough_parameters` | Wan 2.7 |
| `VIDEO_CREATIVITY` | `Literal['', '0', '1']` | `""` | top-level `creativity` | `creativity` published as a list | FLUX Video Upscale |
| `VIDEO_UPSCALE_FACTOR` | `float` (`ge=1.5`, `le=3.0`, both read from the catalogue) | `0.0` | top-level `upscale_factor` | `upscale_factor` published as a range | FLUX Video Upscale |

### New typed UserValves added in this feature (passthrough-param wrappers)

These were added in the verification + upgrade pass so users no longer
need to hand-write JSON for every model-specific knob. Each renders only
when the corresponding string appears in the model's
`allowed_passthrough_parameters`.

| Identifier | Type | Default | Maps to API field | Gate | Exposed on |
|------------|------|---------|-------------------|------|------------|
| `VIDEO_PERSON_GENERATION` | `Literal["", "allow_all", "allow_adult", "dont_allow", "disallow"]` | `""` | passthrough `personGeneration` | `"personGeneration"` allowed | Veo 3.1, Veo 3.1 Fast, Veo 3.1 Lite |
| `VIDEO_CONDITIONING_SCALE` | `float` (`ge=0.0`, `le=1.0`) | `0.0` | passthrough `conditioningScale` | `"conditioningScale"` allowed | Veo 3.1, Veo 3.1 Fast, Veo 3.1 Lite |
| `VIDEO_CFG_SCALE` | `float` (`ge=0.0`, `le=1.0`) | `0.0` | passthrough `cfg_scale` | `"cfg_scale"` allowed | Video v3.0 Pro, Video v3.0 Standard |
| `VIDEO_ENHANCE_PROMPT` | `Literal["model_default", "on", "off"]` | `"model_default"` | passthrough `enhancePrompt` (boolean) | `"enhancePrompt"` allowed | Veo 3.1, Veo 3.1 Fast, Veo 3.1 Lite |
| `VIDEO_PROMPT_OPTIMIZER` | `Literal["model_default", "on", "off"]` | `"model_default"` | passthrough `prompt_optimizer` (boolean) | `"prompt_optimizer"` allowed | Hailuo 2.3 |
| `VIDEO_FAST_PRETREATMENT` | `Literal["model_default", "on", "off"]` | `"model_default"` | passthrough `fast_pretreatment` (boolean) | `"fast_pretreatment"` allowed | Hailuo 2.3 |
| `VIDEO_PROMPT_EXTEND` | `Literal["model_default", "on", "off"]` | `"model_default"` | passthrough `prompt_extend` (boolean) | `"prompt_extend"` allowed | Wan 2.7 |
| `VIDEO_RATIO` | `str` | `""` | passthrough `ratio` | `"ratio"` allowed | Wan 2.7 |
| `VIDEO_ENABLE_PROMPT_EXPANSION` | `Literal["model_default", "on", "off"]` | `"model_default"` | passthrough `enable_prompt_expansion` (boolean) | `"enable_prompt_expansion"` allowed | Wan 2.6 |
| `VIDEO_SHOT_TYPE` | `str` | `""` | passthrough `shot_type` | `"shot_type"` allowed | Wan 2.6 |
| `VIDEO_WATERMARK` | `Literal["model_default", "on", "off"]` | `"model_default"` | passthrough `watermark` (boolean) | `"watermark"` allowed | 5 of 29 |
| `VIDEO_REQ_KEY` | `str` | `""` | passthrough `req_key` | `"req_key"` allowed | 5 of 29 |
| `VIDEO_QUALITY` | `str` | `""` | passthrough `quality` | `"quality"` allowed | Sora 2 Pro |
| `VIDEO_STYLE` | `str` | `""` | passthrough `style` | `"style"` allowed | Sora 2 Pro |

### Conventions for "skip when default"

A valve set to its **default value** (`""`, `0`, `0.0`, or
`"model_default"`) is **NOT** included in the request body — the upstream
provider's own default applies. This matters because most providers
accept different defaults for the same parameter, and forcing a value
overrides them. Specifically:

- `int` / `float` valves → skipped when `0` / `0.0`.
- `str` valves → skipped when `""` (after `.strip()`).
- 3-state Literal valves (`"model_default"`, `"on"`, `"off"`) →
  `"model_default"` is the skip sentinel; `"on"` and `"off"` translate
  to `True` and `False` in the API.
- Top-level Literal valves with empty-string variant
  (`Literal["", "allow_all", …]`) → skipped when `""`.

### Routing (where each valve lands in the OpenRouter request body)

- **Top-level** request fields (`duration`, `aspect_ratio`,
  `resolution`, `size`, `seed`, `generate_audio`, `creativity`,
  `upscale_factor`, `frame_images`, `input_references`): set directly in
  the `/videos` POST body.
  `negative_prompt` is not one of them — it travels as a provider
  setting, as the table above shows.
- **Provider passthrough** fields (everything else —
  `personGeneration`, `watermark`, etc.): go under
  `provider.options.<slug>`, keyed by the provider slug the catalog
  publishes for the model. Written at the request root they are accepted
  and ignored, which is indistinguishable from working.
- `VIDEO_PROVIDER_OPTIONS_JSON` writes to the same place. It is the
  escape hatch for fields the pipe has no typed valve for, not a
  different destination.

---

## The chat filter UI (UserValves)

Each video model gets its OWN filter function in Open WebUI's Functions
table. The display name in the Integrations menu is just the model name
(e.g. `Veo 3.1 Lite`) with a leading space — the leading space is an
invisible sort anchor that pins all video filters to the top of the
dropdown so they don't get lost between `OR Direct Uploads`, `OR Web
Tools`, etc.

When you open the filter's settings icon, you see the per-model knobs
listed in the [Per-model parameter reference](#per-model-parameter-reference)
above, followed by the four reuse-of-previous-video controls documented in
[Video Intent Classifier](openrouter_video_intent_classifier.md). Behaviour
rules:

- A knob set to its **default value** (empty string `""`, `0`, or
  `model_default`) is **NOT sent** to OpenRouter. The model's own default
  applies.
- A knob set to a value the model's **current** catalog entry does not
  accept is **NOT sent** either, and is named in the chat under **Not sent
  with this video** with the reason: either the entry publishes no value for
  that setting at all, or it no longer accepts that particular one. This is
  the request path re-checking a panel row against the catalogue as it is
  today, so it applies to a row that was not refreshed — the install valve
  is off, the activation write was refused, or the entry publishes no
  contract and the row was left exactly as it was.
- 3-state Literals (`model_default`, `on`, `off`) translate to the
  provider as: not-sent / `True` / `False` respectively.
- Numeric knobs (`Seed`, `Conditioning scale`) are skipped when set to 0.
- String knobs (`Style`, `Shot type`, `Reference video URL`, etc.) are
  skipped when blank.
- The `Provider options JSON` knob accepts a raw JSON object keyed by
  provider slug — see [Provider passthrough](#provider-passthrough).
- The Frames knob draws only the modes that model can honour: 4 when it
  publishes both a first and a last frame, 2 when it publishes a first
  frame and no last one, and 2 when it takes neither end as a pair — only
  a `last_frame`, or only reference images. Meaning:
  - `auto`: if you attach images, the first becomes `first_frame` (and if
    the model supports `last_frame` AND you attached more, the last
    becomes `last_frame`), unless the pictures go in as references. While
    `Reuse previous videos` is on, words in your message that give the
    pictures roles send them all as references on a model that takes
    reference pictures, and words that ask to start or end on a picture keep
    the frames. When the message says neither, or that control is off, more
    than the frames take, or a clip or a sound file with the pictures,
    sends everything as references on a model that takes them and the
    frames alone on any other. See
    [Attachments that are not frames](#attachments-that-are-not-frames).
  - `none`: no attached image anchors the clip, and none is sent to the
    model as a reference either. The picture stays in the request; see
    [Attachments that are not frames](#attachments-that-are-not-frames).
  - `first_only`: even if multiple images are attached, only the first is
    used as `first_frame`. Everything else attached is not sent and is
    named in the chat under **Not sent with this video**.
  - `first_last`: attach exactly two images to get start and end keyframes.
    With three or more, the first and last are the keyframes and nothing
    else goes with them: every image in between, and any clip or sound
    file, is not sent and is named under **Not sent with this video** — as
    plain text, with any Markdown punctuation in a name you chose removed,
    so a preference key cannot become a link or an image fetch in the
    stored transcript. When the helper's verdict is `frames` and its plan
    collides with one of the two slots the dropdown filled, the collision is
    resolved in the dropdown's favour and named with a ⚠️ note: the slot
    keeps the picture you set, and the request carries one frame per slot
    rather than two rows competing for the same one.
- Setting `Size` to exact pixel dimensions settles any argument with the
  other two shape knobs: a `Resolution` tier that disagrees with those
  pixels, or an `Aspect ratio` that is not the shape of those pixels, is
  left out and named in a warning notice in the chat. That is this pipe's
  rule rather than OpenRouter's — their video schema says only that
  `size` is interchangeable with `resolution` + `aspect_ratio`, and
  publishes nothing about what happens when the two disagree, so the pipe
  sends the one the user was most specific about instead of a request
  that contradicts itself. (The image API does publish a rejection rule;
  video does not.) Where the `Size` value is itself a tier, only one of
  the two is sent, and `Size` is the one that is kept.
- A free-text knob's value is sent as the text you typed. A value that
  starts with `[` or `{` is read as JSON and must be valid JSON, and the
  error names the knob. A bare number is sent as a number, since several
  provider options take one; `NaN`, `Infinity` and numbers too large to
  write down are refused rather than sent.
- These knobs track the contract the model publishes right now, and that
  contract can narrow between releases. When OpenRouter no longer offers a
  value you have saved, **that one setting** falls back to the model's own
  default and every other setting you saved stays exactly as it is. The same
  is true in the other direction: saving your settings after a release that
  withdrew a value succeeds, and that one value is **dropped** from what is
  stored — the rest of your settings are written and nothing else changes.
- **Changing any control in a video filter's settings — in the in-chat valve
  panel or the Admin form — replaces that filter's whole stored settings row.**
  The in-chat panel (Controls → Valves, any user with the chat-valves
  permission) re-posts the entire stored `valves` object about half a second
  after any single control changes; there is no Save to press. The form is
  built from the live schema while the stored values are fetched raw and saved
  with "only what was set", so a field the model no longer publishes is dropped
  on that write — and because the write replaces the row, the withdrawn value
  is not kept for later. That is the intended outcome of the guard, not a loss
  of unrelated settings.
- These fields track the model's live published contract, so when
  OpenRouter narrows that contract — a duration withdrawn, a ratio
  removed, an upscale bound lowered — a stored value that no longer fits
  is dropped on its own, and every value that still fits is kept.

The filter is **always-on by default** for its model
(`AUTO_DEFAULT_VIDEO_FILTERS`). Disabling it for a single chat usually
means the model can't function — these filters provide essential per-model
parameters, not optional ergonomics. If you do disable, the model receives
defaults for everything.

---

## The `help` command

In any video-model chat, send a single message containing only the word
`help` (case-insensitive). With Open WebUI's memory on, the saved memories it
adds to the end of a message are left out, both here and in the description
sent to the video model. The pipe short-circuits before submitting a
generation job and returns the model's help blurb directly:

- **Best known for**: research-grounded paragraph (signature features,
  use cases, position vs siblings).
- **Output capabilities**: live durations, aspect ratios, resolutions,
  frame controls, what Frames on `auto` does with pictures beyond the
  frames (for a model that takes frames), audio, seed — read from the live
  catalog.
- **Controls**: every control this model's filter draws — the model's own
  settings, each with a one-sentence description tailored to it, then the
  four reuse-of-previous-video controls, which read the same on every
  model because they are pipe behaviour. With `AUTO_ATTACH_VIDEO_FILTERS`
  off there is no panel carrying those controls on the model, so the card
  lists no controls at all. On the fallback card the descriptions are each
  control's own rather than a curated sentence, and the reuse controls come
  off that model's filter with everything else.
- **Tips & pitfalls**: 3–4 practical bullets — what works, what fails,
  prompt patterns.

A model the pipe has no curated blurb for gets the fallback card, which
reads its capabilities from the catalog instead. That card carries the same
**Controls** section the curated cards do, read from that model's own filter,
so a model with no written blurb still names every control the chat panel
installs for it. It also carries a retention line, and it is a fallback-only
statement: it reports the same three-state answer the ZDR filter itself uses —
ZDR-capable, not ZDR-capable, or not established, because OpenRouter's ZDR list
has not been read yet. The curated cards say nothing about retention.

The blurb quotes no rates. What a model charges is on OpenRouter's pricing
page, which is the only copy of it that cannot go stale. What a particular
generation was billed is reported on the status line when it finishes, as
long as usage details are on: that is your own Show usage details setting
once you have set it, and the site default your administrator chooses
until then.

The written-up part of each blurb ships with the pipe; everything about
capabilities is read from the catalog at the moment you ask. So a model
that gains a resolution shows it on the next `help` — nothing has to be
updated or redeployed for that.

---

## Frame images and image-to-video

Most models accept up to two images as **frame references** that anchor
the start and/or end of the generated clip. To use this:

1. Attach images via the paperclip icon in chat (or drag-drop).
2. Set the filter's `Frames` knob to `auto`, `first_only`, or
   `first_last` (depending on intent, and only the modes that model
   offers — a model that publishes no last frame draws `auto` and
   `none` alone).
3. Send your prompt. The pipe encodes each image as a base64 data URL,
   wraps it in OpenRouter's `frame_images[]` schema, and submits.

Constraints (admin-tunable):

- **`VIDEO_FRAME_IMAGE_MIME_ALLOWLIST`** (default
  `image/jpeg,image/png,image/webp`): wrong-MIME images fail before
  submission. A frame the pipe itself extracted from a prior video in
  the chat is re-encoded to the first listed type it can write — JPEG,
  then WebP, then PNG — before it is stored, so a list without
  `image/png` no longer rejects the pipe's own frame. A non-empty list
  naming none of `image/jpeg`, `image/png` and `image/webp` cannot be
  saved: there would be no type left for that conversion, so the save is
  refused with a message naming the three. An empty value is accepted and
  permits no type at all, and so does a value already stored that names
  none of the three — it is left empty on load, which refuses every frame
  rather than turning frames back on, and the log names the valve and
  the value it replaced. Either way there is no type to write a
  pipe-extracted frame in: that one frame is left out with a note in the
  chat and the video still renders.

The pipe puts no size limit of its own on a frame or a reference: an image is written into the request whatever its size, and OpenRouter, which knows what each model and provider accepts, is the one that refuses one that is too large, with its refusal reaching the person through the error template. The only thing the pipe does to the size of a frame is on one it extracts itself from a prior video: that frame is bounded to 1920 on its long edge before it is encoded.

The allowlist is strict for **frames**, because the clip was meant to be anchored on them: a frame that breaks it fails the whole request. The same list is applied again to anything sent only as a reference (below), and there a file that breaks it is left out with a warning notice in the chat naming it and the reason, while the video still renders — with one exception: a reference the **file host** refuses, whether a clip, a sound file or a picture handed over as a link, stops the request instead, naming the host and quoting what it said, because rendering without a reference the request was built around would be the silent degradation. What is never measured about a reference picture is its **pixel** dimensions, because OpenRouter publishes no pixel range for one.

Per-model frame support:

| Model | first_frame | last_frame |
|-------|:-----------:|:----------:|
| Veo 3.1 / Fast / Lite | ✅ | ✅ |
| Kling Video O1 | ✅ | ✅ |
| Kling v3.0 Pro / Standard | ✅ | ✅ |
| Hailuo 2.3 | ✅ | ❌ |
| Wan 2.7 | ✅ | ✅ |
| Wan 2.6 | ✅ | ❌ |
| Seedance 2.0 / 2.0 Fast / 1.5 Pro | ✅ | ✅ |
| Sora 2 Pro | ❌ | ❌ |

If you attach an image to a Sora chat, it's not used as a frame — Sora's
catalog has no `supported_frame_images`. It is sent as a reference
instead, as described next.

---

## Attachments that are not frames

What you attach goes in as frames or as references, never both. A **frame**
is a picture that fixes the start or the end of the clip. A **reference**
is material the model draws on rather than a fixed start or end point: a
picture, a clip or a sound file. OpenRouter's video guide says that when a
request carries both, the frames take precedence and the request is
treated as image-to-video, and HeyGen Video refuses the mix outright, so
the pipe settles it in one place, after the video helper has read the
message and before it reads or uploads any attachment for the request. The
links typed into a model's own reference controls, such as Reference
images JSON, are a separate channel that this choice does not touch.

The two modes are what the request then carries:

- **Frames.** The frames are sent, and whatever would have gone along as a
  reference is not sent: each is named under **Not sent with this video**
  with the reason, and the render still goes ahead. A name in that list is
  shown as plain text with its Markdown punctuation removed, so a
  preference key you chose cannot become a link or an image fetch in the
  stored transcript.
- **References.** Every picture goes in as a reference, in the order you
  attached them, together with any clip or sound file, and no frame is
  sent.

What decides, in this order:

1. **The Frames setting.** `none` sends no picture, `first_only` and
   `first_last` send frames and nothing else. Only `auto` goes on.
2. **A frame taken from an earlier video** and placed in a frame slot keeps
   the frames.
3. **What the message says**, as read by the video helper (the classifier
   behind `Reuse previous videos`). Words that make a picture the opening
   or the closing image ("start from the first picture and end on the last
   one") mean frames. Words that give the pictures a role in the scene,
   who or what appears, where it happens or how it looks ("the first
   picture is the environment and the second the character", "in the style
   of these") mean references, on a model that takes reference pictures;
   on any other model the frames are sent. Words that do both mean frames.
   This holds even when the frames would have fitted the pictures
   exactly: two pictures given roles on a model with an opening and a
   closing slot go in as two references.
4. **Otherwise, what is attached.** A message that says nothing about the
   pictures ("make a video of these"), the helper being off, or a helper
   that returned no usable answer leaves the choice to the attachments.
   Pictures that fit the frame slots go in as frames when nothing else is
   attached, and nothing needs settling. When more is attached than the
   frames take, or a clip or a sound file comes with the pictures,
   everything goes in as references on a model that takes reference
   pictures, and as frames, with the rest named, on any other.

Any attachment on a model with no frame support, and any clip or sound
file attached without a picture, goes in as a reference whatever the
message says, subject to the checks every reference passes (below), and
with Frames set to `none` no picture is sent at all (below).

The helper answers before it plans anything with two fields: the words of
the message that say how the pictures are used, copied word for word, and
a verdict, `frames`, `references`, `not_said` (the message does not say) or
`none` (nothing is attached). Only the verdict reaches the choice above; the
words are there so that the helper quotes the message before it decides. A
missing or unknown verdict counts as `not_said`. The helper's plan for the
person's own pictures, which picture opens and which closes, is applied
only when the verdict is `frames`; with any other verdict the plan's
entries for attachments are ignored, so a stray plan cannot move a picture.
Its plan for an earlier video is not affected.

**A model takes reference pictures** when OpenRouter's description of it
mentions references and the model is not on the list of models measured to
ignore them (below). OpenRouter publishes no field that says which models
take references; its reference-to-video guide tells the reader to confirm
it from the model description. The model list cuts descriptions short, so
the pipe reads the full text from the website catalogue the model sync
already fetches, and a description counts as mentioning references when it
contains a word that starts with "referenc". A description that says
nothing about references sends frames. The answer is kept in memory and
replaced each time the sync reads the catalogue; a read that returns no
rows leaves the previous answer. Until a read has answered, right after a
restart or on an install where the model sync never runs, and for a model
the answered catalogue has no row for, the pipe has no description to go
by: it counts the model as not taking references, so a request that would
carry both sends its frames. The Frames control states the rule for every
model; the `help` reply for a model says which of four cases applies to
it, read from the same answer at the moment it is asked: the description
mentions references, it mentions them but the model is on the measured
list, it does not mention them, or it has not been read.

### Models measured to ignore reference pictures

A description can mention references for a model that does not use them.
Two models were measured, and the pipe sends them frames whatever their
descriptions say:

| Model | What the measured request did |
|-------|-------------------------------|
| `alibaba/wan-2.6` | The job was accepted and billed, and the clip ignored the pictures: it showed unrelated toys made from the prompt's words. |
| `minimax/hailuo-2.3` | The clip opened on the first picture exactly, as a first frame, and never used the second. |

Measured on the dev box on 24 October 2026 with Frames on `auto`, two or
three invented pictures and a prompt that did not name them, sending the
pictures as references only. The same run found the pictures used by the
other eleven models whose descriptions mention references: `x-ai/grok-imagine-video`,
`heygen/heygen-video-1` (billed at its reference-to-video price),
`bytedance/seedance-2.0`, `bytedance/seedance-2.0-fast`,
`bytedance/seedance-2.0-mini`, `bytedance/seedance-2.5`, `alibaba/wan-2.7`,
`alibaba/wan-3.0`, `alibaba/happyhorse-1.0`, `alibaba/happyhorse-1.1` and
`minimax/hailuo-3`. The seventeen other video models in the catalogue as
fetched that day have descriptions that say nothing about references; they
were not measured and are sent frames. The list is one constant beside the
code that reads the descriptions, and it is the only thing that overrides a
description: a model not on it follows its description, so a new model
whose description over-claims is sent references until a test shows it
ignores them.

One request carries at most 16 references, the request format's own
ceiling; past that the excess is left out and the **Not sent with this
video** list says how many and why, and the render still goes ahead.

Open WebUI keeps pictures out of the request-level file list — it feeds
them to a chat as `image_url` parts — so the filter reads the turn's own
attachment list off `metadata["user_message"]` and merges the two. A
picture attached beside a document still anchors the clip.

The intent classifier sees the same list. Before this was fixed, a
reference was invisible to it while remaining visible to the video model:
the classifier was told the user had attached nothing, so a turn whose
only attachment was a clip was downgraded to `text_to_video` and paid for
a render that carried the clip along unreferenced. A clip-only turn now
keeps the intent the user's own attachment implies.

A frame slot holds one frame. Two attached pictures fill the two slots,
and when the helper's verdict is `frames` and its plan names a slot the
other picture already holds, the plan is resolved rather than obeyed: the
picture you set in the Frames control keeps the slot, and the collision is
named in the disclosure block. The turn still goes out with one frame per
slot.

Frames set to `none` is the one case that sends no picture and says
nothing about it: you asked for none, so no image is sent as a frame or as
a reference. Every picture is left in the request, so they stay in the
conversation and are still there if you change the knob and send again. A
clip or a sound file attached alongside is not a picture and is not
covered by that: it is still sent as a reference while the request carries
no frame, and, like any reference the request cannot carry, it is left out
with a note in the chat.

A picture that goes in as a reference goes as an image reference. Clips
and sound files go as video and audio references, on the models that declare they read
them: OpenRouter publishes the kinds each model takes, and one that does
not name a kind is not sent that kind — the file is left out with a
notice saying the model does not take it, rather than sent somewhere it
would be discarded without a word. Each reference is checked against the
frame image allowlist above; a clip or sound file travels by way of a public
file host, whatever its size.
Where **Fall back to the other host** is on, that second host is not
offered a refusal the first one made about the file itself — a type the
pipe cannot declare, an empty file, or the turn's
upload budget already spent — because it would refuse the same file for
the same reason. The refusal is reported once and no second host is
announced for an attempt that never begins.
The pipe's fixed 2 GiB per-item receive ceiling bounds only the finished video coming back, not
anything you attach — and the read-back that reuses a frame from a clip
this pipe generated is bounded by it too, so the valve that admits a clip
is the one that reads it. A request carries at most 16 references, and a
reference that fails on kind, format or count is
left out with a warning notice naming it and why, and the render still
goes ahead; a clip that fails on pixel size
is left out the same way, and one the file host refuses stops the
request instead, so that nothing is generated and billed from a prompt the
attachment was meant to anchor. A **picture** is held to the same allowlist
and count as any other reference. An image reference is sent as-is and the pipe cannot know whether
the model read it: the video catalog has no field that says which models
honour image references, and the description the pipe goes by is prose that
can over-claim, as the models measured above show.

A turn with attachments and **no typed words** is refused rather than
submitted: the intent classifier is off for a textless turn, so nothing would
stand in for the words, and the reply names what is missing — *Video generation
needs a prompt in your message. Add words describing the video you want — an
attachment alone is not enough.* That card also keeps the **Not sent with this
video** list, exactly as the submitted and failed paths do: the encoder has
already decided which attachments will not travel by the time the turn is
refused, and the message Open WebUI stores for it is the only place that
decision survives a reload.

Whether an attachment also stays visible in the chat as a normal
attachment depends on Open WebUI's **File context** capability for that
model. While it is on — Open WebUI's own default — Open WebUI answers an
attachment-bearing turn with an extra retrieval round-trip whose text
would be pasted into the video prompt, so the pipe hands the files to the
model and takes them out of the request. Where an admin has
`UPDATE_MODEL_CAPABILITIES` on, the pipe unticks File context on video
and image models, and from then on the attachments stay in the chat as
well as being sent. Files that are not images, clips or sound — a PDF,
say — are left alone either way.

A picture attached with Frames set to `none` stays in the request under
either setting, because it is the one attachment with no model-side
role. Where File context is still on for a video model — the admin has
`UPDATE_MODEL_CAPABILITIES` off, or has re-ticked File context on one
model — that retained picture costs one `generate_queries` round-trip
instead of being dropped. On the default install, where the pipe writes
`file_context: False` for media models, the two settings coincide.

---

## Multimodal references (Wan 2.7)

Wan 2.7 is the only catalog model that exposes more than one kind of
reference. Two of its controls are drawn:

- **Reference images JSON** (`images` passthrough): JSON array — Wan
  2.7's 9-image structured grid for identity/wardrobe/props/environment
  anchoring without describing them in text.
- **Last image URL** (`last_image` passthrough): closing-frame anchor;
  used together with `first_frame` for controlled in-between motion.

Wan 2.7 also publishes `video`, `videos` and `audio` in its
`allowed_passthrough_parameters`, and Alibaba documents clip and voice
conditioning for the model. **Neither is offered here.** OpenRouter
declares Wan 2.6 and Wan 2.7 as accepting only text and image input, and
a reference of a kind a model does not declare is refused at submission —
so drawing those controls would have offered a setting whose only outcome
is a failed job. The gate that withholds them reads the model's own
declared input modalities, so if OpenRouter later declares video or audio
input for these models, the controls appear again with no code change.

JSON arrays must be valid JSON. Example for `Reference images JSON`:

```json
["https://example.com/character.png", "https://example.com/style-ref.png"]
```

If the array is malformed JSON the filter raises an error before
submission and the chat shows a clear failure message — no half-submitted
job.

---

## Provider passthrough

The OpenRouter `/videos` API accepts a `provider.options.<slug>` block
that is "spread into the upstream request body". This lets each provider
expose model-specific parameters that aren't part of the universal core
fields.

For each model, the typed valves exposed in the filter UI cover all the
parameters listed in OpenRouter's `allowed_passthrough_parameters` for
that model. So most users never need to write raw JSON.

For advanced users or future fields not yet typed, the
`Provider options JSON` valve accepts a raw object keyed by provider slug:

```json
{
  "google-vertex": {
    "experimentalFlag": "value"
  }
}
```

The pipe deep-merges this into `provider.options` after typed valves are
written, and forwards whatever nesting was written. It does not move a value
between a `parameters` wrapper and the slug in either direction, because both
placements are in use and neither is right everywhere: OpenRouter's own
provider-specific video options cookbook posts
`options.<slug>.parameters` for `google-vertex`, while a recorded probe against
the `seed` provider showed a knob under `parameters` accepted with a job id and
never applied, and the same knob written directly under the slug taking effect.
Which placement a provider reads is the operator's call, so the pipe does not
choose one for them.

An address written into a provider option is address-checked before the request
is sent, exactly like a link typed into one of the typed valves. The check reads
the value rather than recognising a key, so it reaches inside a value that is a
JSON document as well as inside a bare link; a refusal names the path the
address was found at, for example `provider.options.runway.keyframes[0].image`.
Nothing is rewritten on the way out, so a value that passes the check is
forwarded exactly as it was written, and a provider option too large or too
deeply nested for the check to certify is refused rather than sent. The check
runs twice per turn — once before the request takes a slot, once while the
payload is built — and the two passes share one per-request record, so each
distinct address is resolved once per turn rather than once per pass.

OpenRouter's video request schema defines exactly one provider property,
`options`. Chat-routing and privacy fields — `only`, `order`, `sort`,
`max_price`, `zdr`, `data_collection` and the rest — are not part of it, and
the schema does not reject unknown keys, so sending them would be accepted
and ignored. The pipe withholds them and logs which ones it withheld, so a
preference that cannot be honoured on this transport is visible rather than
silently absent.

That withholding covers what the **request itself** asked for — an operator's own
routing preferences, written by hand or by a filter. It is not how Zero Data
Retention is handled: a turn the pipe has decided must be ZDR-protected is not
sent on this transport at all. `provider.zdr` would be dropped like any other
undefined key, so instead the pipe refuses the turn before anything is sent, naming
the control that asked for it. A request nobody asked to be ZDR-protected goes out
as usual, with its `only`, `order`, `sort` and `max_price` withheld exactly as above.

The same reasoning decides which provider carries an attachment. The video
request carries no routing field, so a pin cannot be honoured on it and no
provider filter is generated for a video model. Where a caller still names a
provider in `order` — an API caller posting `provider` on the body, or a
third-party filter writing metadata — the pipe uses it as the hint for which
company's `options` key carries an attachment that cannot be duplicated across
providers, and a base slug matches every region of its provider, so
`google-vertex/eu` and `google-vertex` name the same one. `ignore` is read the
same way: an excluded provider never receives the attachment. The pin still
never reaches the wire. On the image endpoint `only` *is* accepted, so there the
pin decides which company serves.

---

---

### Alibaba: Wan 3.0

> **id**: `alibaba/wan-3.0`

The generalist of this catalogue, and the one to reach for when you do not
yet know what you need. Clips run any whole number of seconds from 2 to
30 — the longest range published here — across three resolutions from
480p to 1080p and five framings. It generates its own audio, honours a
seed, and animates from an opening still when you supply one. It accepts
no provider parameters at all, so what you see in the settings is the
whole surface.

**Tips & pitfalls**

- Draft at 480p and move up once the prompt is right; finding the shot at
  the lowest tier and stepping up for the keeper is the whole discipline
  for this model.
- Thirty seconds is available but rarely the right first ask — a mistake
  at second three costs the whole clip.
- Only a first frame is accepted, so describe where the shot should
  finish rather than expecting to pin the closing image.
- Audio is generated with the video; say so in the prompt if you want it
  sparse.
- Fix a seed before iterating, or every re-run changes the staging as
  well as the wording you meant to test.
- The five framings run 16:9 to 9:16 — there is no ultrawide.

---

### Alibaba: Wan 3.0 Prime

> **id**: `alibaba/wan-3.0-prime`

The higher-fidelity tier of Wan 3.0. Everything about how you drive it is
identical to its sibling — 2 to 30 seconds, 480p through 1080p, the same
five framings, generated audio, a seed, an optional opening still — so a
prompt developed on Wan 3.0 moves here unchanged. What differs is the
fidelity of the render. Find the shot on Wan 3.0 and render the keeper
here.

**Tips & pitfalls**

- Draft on plain Wan 3.0, finish here. The two take the same settings, so
  nothing has to be re-tuned when you switch.
- Treat it as a finishing choice rather than a default; Wan 3.0 is the
  one to explore on.
- A long take at 1080p is the heaviest render available here — be sure
  of the prompt first.
- Only a first frame is accepted; describe the ending rather than trying
  to pin it.
- Fix a seed before iterating so the staging holds still while you change
  the wording.

---

### MiniMax: H3 Max

> **id**: `minimax/hailuo-3-max`

The widest-framing model in MiniMax's line and the one with the most
flexible clip length in its family: any whole number of seconds from 5 to
15. Six framings including the 21:9 ultrawide its siblings skip, at 480p
or 768p. It animates from a supplied first frame, a last frame, or both,
so you can pin where a shot starts and ends and let the model find the
motion between. It does not generate audio and does not honour a seed.

**Tips & pitfalls**

- Supply both a first and a last frame when you know the beginning and
  the end — bookending steers the shot far harder than describing the
  motion in words.
- There is no seed, so the same prompt twice gives two different clips.
  Iterate by generating a few and choosing, not by locking a draw.
- Draft at 480p and step up to 768p once the framing and motion are
  right.
- 21:9 is available here and on few other models, so this is the one to
  use when you need a true ultrawide.
- No audio is generated; the clip arrives silent.
- Five seconds is the shortest it will make — for a shorter beat,
  generate five and trim.

---

### ByteDance: Seedance 2.0 Mini

> **id**: `bytedance/seedance-2.0-mini`

The lightest tier of the Seedance family. Clips run 4 to 15 seconds at
480p or 720p across seven framings from 21:9 down to 9:21, and you can
either pick a framing or pin exact pixel dimensions from the thirteen
sizes it publishes. It generates its own audio, honours a seed, and
anchors on a first frame, a last frame, or both. Supplying a reference
clip builds on footage you already have rather than inventing the whole
shot, and it reaches the model only when your administrator has turned
on sending media to a file host.

**Tips & pitfalls**

- Building on a clip you already have is the more controllable path — the
  model works from your footage instead of inventing the whole shot.
- Your media only reaches the model if sending media to a file host is
  turned on; with that off the reference is left out and the chat says so.
- Pin a size rather than an aspect ratio when the output has to drop into
  a fixed frame.
- Bookend with a first and last frame when you know both ends of the shot.
- Fix a seed before iterating so the staging holds while you change the
  wording.
- Resolution and length both drive how heavy a render is, so raise them
  only when the shot needs it.

---

### HeyGen: Avatar IV

> **id**: `heygen/avatar-iv`

Animates a single photograph into a lip-synced talking head. It is unlike
everything else in this catalogue: there is no duration control, because
the length is however long the speech takes, and no prompt-driven scene,
because the picture is the scene. You give it one still and either a
script to voice or an audio track to lip-sync to. Rather than only
matching mouth shapes, it reads tone and rhythm and drives head motion
and expression from them. It renders at 720p or 1080p in 16:9, 9:16 or
1:1, and almost everything worth setting lives in the provider
parameters rather than the ordinary controls.

**Tips & pitfalls**

- Length is set by the speech, not by a control — a longer script is a
  longer clip, so trim the script to trim the video.
- Supply either a script or an audio track. An audio track lip-syncs
  directly; a script is voiced by HeyGen text-to-speech and needs a
  `voice_id`.
- `voice_id` is an opaque identifier from HeyGen's own voice list, not a
  name you can invent — look it up in your HeyGen account first.
- `expressiveness` takes `high`, `medium` or `low` and defaults to `low`,
  so if the delivery looks flat it is doing exactly what it was told.
- `motion_prompt` is free text describing body motion and gestures, and
  applies to photo avatars.
- `remove_background` and `background` are separate: the first strips
  what was behind the person, the second supplies a flat colour or an
  image to replace it.
- The provider parameters are `voice_id`, `voice_settings`,
  `motion_prompt`, `expressiveness`, `fit`, `remove_background`,
  `background`, `caption` and `title`.

---

### Black Forest Labs: FLUX Video Edit

> **id**: `black-forest-labs/flux-video-edit`

Changes footage you already have rather than generating a scene. You
supply a clip and an instruction, and it applies that change across the
video. Because the work is done on your footage, the length, the framing
and the resolution of the result all come from the clip you send — which
is why this model publishes no duration, aspect ratio or resolution
control at all. It does not honour a seed and does not generate audio;
the soundtrack is whatever your source carried.

**Tips & pitfalls**

- Attach the clip you want changed. With sending media to a file host
  turned off, the clip is left out and there is nothing to edit.
- Name the change and nothing else. Re-describing the whole scene invites
  it to redo parts you wanted kept.
- The result takes its length, framing and resolution from your source —
  trim and crop before sending, because there is no control to do it
  afterwards.
- One instruction per pass holds up better than a list.
- There is no seed, so two runs of the same instruction will differ.
- `safety_tolerance` is the one provider parameter.

---

### Black Forest Labs: FLUX Video Upscale

> **id**: `black-forest-labs/flux-video-upscale`

Enlarges footage you already have. It is the most narrowly scoped model
in this catalogue: it publishes no duration, framing or resolution
control, because all three are decided by the clip you supply and by how
far you ask it to enlarge. Its two settings are how much bigger to make
the video, between 1.5 and 3 times, and which of two modes it works in:
one preserves the source exactly and sharpens it, the other restores and
invents fine detail that was not there.

**Tips & pitfalls**

- Attach the clip you want enlarged. With sending media to a file host
  turned off, there is nothing to upscale.
- A 3× pass on a long clip is the heaviest thing you can ask of it —
  enlarge only as far as the result actually needs.
- Choose the mode deliberately rather than leaving the default: faithful
  suits faces, products and brand assets; inventive suits textures,
  crowds and scenery.
- Enlarge once, not twice — a second pass compounds whatever the first
  one invented.
- Trim the clip before sending it; the source is capped at 20 seconds,
  2K and 50 MB.
- There is no seed, so two passes will not invent the same detail.
- `safety_tolerance` is the one provider parameter.

---

## Pricing and cost display

No rate is quoted anywhere in this pipe. Nothing in the `help` reply, in a
model's filter, or on this page states what a model charges. OpenRouter's
pricing page is the one place to read them, and it is the only copy that
cannot go stale: a figure written down anywhere else stops being true on
the day OpenRouter changes it, and nothing reports that day.

What is reported is what a generation actually came to. Where OpenRouter's
poll response carries a charge above zero, the **final status line** shows
it, as long as usage details are on: that is your own Show usage details
setting once you have set it, and the site default your administrator
chooses until then. The figure is what that specific generation was
billed, not a rate.

---

## Output rendering and message format

When generation succeeds, the assistant message contains:

```markdown
[openrouter:v1:videojob:<job_id>]: #
[openrouter:v1:videomodel:<model_id>]: #

<video>
/api/v1/files/<owui_file_id_1>/content
</video>

<video>
/api/v1/files/<owui_file_id_2>/content
</video>

```

A model that returns more than one clip for a single job gets one
`<video>` block per clip, in the order OpenRouter returned them, each
stored as its own file. If some clips download and others do not, the
ones that arrived are still delivered rather than the whole job being
thrown away.

The clip URL the pipe downloads is built from your configured `BASE_URL`,
and a gateway on a private address is exempt from the SSRF address check
for that download, so a self-hosted gateway is not refused by its own
gate. The exemption is by parsed origin (scheme, hostname, effective
port) and covers that one download only — a link a person attaches or
pastes is still checked, even on the gateway's own host — and a
cleartext `http://` gateway still needs `ALLOW_INSECURE_HTTP` with the
host allowlisted. Because the origin is exempt rather than validated, that
one download is not pinned to a resolved address, so a DNS answer for
the gateway's host can change between the check and the connection.

That download is held to the job's own content path. The job id is
whatever OpenRouter returned, so before it is used the pipe reduces it to
one inert path segment — characters outside `[A-Za-z0-9._-]` become `_`,
leading and trailing `.`, `_` and `-` are dropped, and the result is cut
to 128 characters — which means the request is always
`{BASE_URL}/videos/{id}/content` and a `..` inside the id cannot walk it
onto another path on the exempt origin. An ordinary id is unchanged by
that. The same reduction is applied at both of the pipe's readers, the
submit answer and the `videojob` marker it reads back on resume, so the
resume arm obeys the same rule rather than bypassing it.

A job where some clips did not arrive says so, below the ones that
did, naming every step that lost one, with its count — a clip the pipe
could not fetch could not be fetched, without saying where it was lost,
and a clip Open WebUI's storage refused could not be saved to storage:

```markdown
[openrouter:v1:videojob:<job_id>]: #
[openrouter:v1:videomodel:<model_id>]: #

<video>
/api/v1/files/<owui_file_id_1>/content
</video>

1 of the 3 clips this job delivered could not be fetched and are not
shown above.
```

When both steps lost a clip, the sentence names both and says how many
each took, and the leading number is still the total that went missing:

```markdown
[openrouter:v1:videojob:<job_id>]: #
[openrouter:v1:videomodel:<model_id>]: #

<video>
/api/v1/files/<owui_file_id_1>/content
</video>

2 of the 3 clips this job delivered could not be fetched (1) or saved
to storage (1) and are not shown above.
```

When Open WebUI's Max Upload Size refused any of the clips, a second
sentence names the setting and how many clips it refused:

```markdown
[openrouter:v1:videojob:<job_id>]: #
[openrouter:v1:videomodel:<model_id>]: #

<video>
/api/v1/files/<owui_file_id_1>/content
</video>

2 of the 3 clips this job delivered could not be saved to storage and
are not shown above. Open WebUI's Max Upload Size (Admin Panel >
Settings > Documents) refused 2 of them.
```

When *every* clip the pipe tried was lost, the card is a different
sentence, and it names the cause rather than guessing at a party. The
download step reports why it refused, and the card repeats that reason:

```markdown
[openrouter:v1:videojob:<job_id>]: #

### Video generation failed

None of the 3 clips this job delivered could be fetched: the clip is
over the pipe's per-item receive ceiling.
```

- **`blocked_by_policy`** — the pipe's own download policy refused the
  clip before any byte was sent, and the card names
  `ALLOW_INSECURE_HTTP` and `ENABLE_SSRF_PROTECTION` as the two valves
  behind that decision.
- **`too_large`** — the clip is over the pipe's per-item receive ceiling of 2 GiB.
- **`mime_not_allowed`** — the clip's type is not in
  `VIDEO_OUTPUT_MIME_ALLOWLIST`.
- **`http_error`** — the request went out and OpenRouter answered with
  an error. This is the only cause that names OpenRouter, because it is
  the only one that is a conversation with the provider.

A clause is added only when every lost clip carries the *same* cause.
Three clips lost to two different causes get the plain sentence with no
party named at all, because naming one of the two valves would send you
to change a setting that was not what stopped you. The card says nothing
about what the job cost either way: the charge is recorded to the ledger
the dashboard reads regardless, and a total-loss card asserts nothing
about billing.

Both numbers in that sentence are counted from the clips the pipe
actually tried to fetch, so a job that reported twenty clips but is
fetched at most sixteen at a time is counted against the sixteen, not
against the twenty. Sixteen is the attempt count: the pipe's own bound on
one request's downloads, and the number of clips it really did try. It
never names a clip the pipe did not attempt as undelivered. Where the job
reported more clips than that, the card names the job's own count
separately and says which is which — *The job produced 20 clips; this pipe
fetches the first 16.* — so the attempt count is never read as a
production count, and the sibling shortfall card counts against the same
sixteen for the same reason. It says nothing about what the job cost: the
charge, when the provider reported one, is on the final status line as long
as usage details are on: that is your own Show usage details setting once
you have set it.

The two `[label]: #` lines are CommonMark **reference-link definitions**.
They render as nothing — they are invisible markers used internally for
[resume](#resume-recovery-and-disconnect-resilience). The marked.js
parser treats them as label-only references with no body, so they don't
appear in the rendered chat. They are also stripped from what the provider
is sent: every `[openrouter:v1:…]: #` line is a hidden marker line, so a
video turn's **job id and model** never reach the next request as
assistant text. The disclosure block's **visible** text — the blockquote,
the prompt and the thumbnail reference — is ordinary text and is still
sent, as before. The strip is a *line* filter, so a marker-shaped line a
user typed on a line of its own is removed in any of the three families,
while the same text inline is preserved.

A marker body may not contain a square bracket. The label ends at the
first `]`, so a `]` in the body would close it early, and an unescaped `[`
inside it makes the line an ordinary paragraph — the `openrouter:v1:`
namespace and the model's own prompt text would then appear as literal
text at the top of the reply. The pipe replaces a bracket in a body with a
space before the line is written, and refuses outright to serialize one.

The `<video>` tag with the URL on its own line is the only format that
marked.js tokenises as a single CommonMark "type 7 HTML block". Without
the blank lines and the URL on a separate line, marked merges adjacent
`<video>` blocks into one HTML token (HTMLToken's non-greedy regex then
matches only the first, hiding the rest).

The message always ends with a newline — defensive against any later
concatenation that could smash markers from a follow-up message into
inline text.

The video file itself is stored in Open WebUI's file storage backend
(local, S3, GCS, or Azure depending on `STORAGE_PROVIDER`), inserted
into the `files` table, and linked to the chat message via
`Chats.insert_chat_files`. When the turn carried a message id, the file
appears in the chat's Files panel and can be downloaded directly.

Which link is made depends on the conversation, and the pipe writes the
upload metadata the way Open WebUI's own image upload reads it
(`upload_image` in `routers/images.py`), so a channel and a
chat are never both named:

- **A saved chat** — the link is a `chat_file` row, made under **the
  account the file was uploaded as**. That is the Files-panel sentence
  above, and it is the only case it describes. Open WebUI re-checks
  that ownership before the insert
  (`insert_chat_files` in `models/chats.py`, "Only link files the
  caller can read"), so a row naming an identity that cannot read the
  file is not written at all.
- **A saved chat on a turn with no message id** — there is no link,
  and none is attempted. `chat_file` has to name the message the file
  belongs to, and Open WebUI's own read path gates on both ids
  (the chat-link guard in `upload_image`); a row written under an
  empty message id would attach the file to no message while still
  granting it to every holder of the chat's share link, because
  `get_shared_chat_ids_by_file_id` joins on `(chat_id, file_id)` and
  never reads `message_id`. The file is still stored and still openable
  by the account it was uploaded as, its link is still in the reply, and
  one `DEBUG` line records that it was not linked.
- **A channel conversation** (`chat_id = "channel:<id>"`) — the link is
  the channel's own `channel_file` row, and that row is the only thing
  that makes a generated file readable by a second member
  (the channel-membership arm of `has_access_to_file` in `utils/access_control/files.py`), so
  **every member** of the channel can open the file and not just the
  person who triggered the generation. What Open WebUI decides from is the *uploader's*
  membership, not the requester's: if the request's user could not be
  resolved, the upload falls back to the storage account, which is a
  member of nobody's channel, and the file stays unattached. That is
  Open WebUI's rule, not a gap in the pipe.
- **A temporary or local chat** — there is no link, and none is
  attempted: those ids name a conversation with no `chat` row, so a
  link would reach an insert whose foreign key cannot resolve. Nothing
  is lost but the chat's own message history, which those chats never
  had.

The link is always made under the account the file was uploaded as, and
**that is the only account that can open it**: Open WebUI serves file
content to the owner, an admin, or a user with an explicit access grant
(`get_file_content_by_id` in `routers/files.py`,
the ownership check in `has_access_to_file`, `utils/access_control/files.py`). So a
request whose user could not be resolved — the fallback storage
account was used — leaves a listed picture the person cannot load
(**404**). The row is a link into a chat, never an access grant for the
requester.

---

## Resume, recovery, and disconnect resilience

The `[openrouter:v1:videojob:<job_id>]: #` marker is the recovery
mechanism. The marker is **persisted on submit**: immediately after
the adapter receives a job_id from OpenRouter (and before the bg poll
loop starts), the adapter emits an OWUI socket `'message'` event with
a pending content block. OWUI's socket handler routes that event to
`Chats.upsert_message_to_chat_by_id_and_message_id`, so the marker
appears in the chat DB even if the pipe process dies a second later.
At end-of-stream, OWUI's stream finalizer overwrites the message with
the final success/failure content (a full replacement, not an append),
so the pending marker is cleanly replaced — no flash, no duplication.

The marker is keyed on the assistant `message_id`, so only an action that
re-invokes the pipe *under the same message id* reaches the resume path. The
read behind the marker is authorised too: for a `channel:` chat the requester
must be admitted to that channel before the stored turn is read at all.
Open WebUI's **Continue Response** does (it re-sends the existing
assistant message id); **Regenerate** does not — it mints a fresh
`uuid4` as a sibling under the same user message, so it starts a new,
separately billed job.

Every time `pipe()` is invoked for a video chat:

1. The adapter looks up the assistant message and scans for an existing
   marker. For a `channel:` chat that lookup is authorised against the
   channel first, against Open WebUI's own predicate: a requester the
   channel does not admit reads nothing, and the turn starts a new job
   instead. The markers it scans for are ones the pipe itself wrote: every
   `videojob` marker is serialized by the pipe from a job id OpenRouter
   returned, on a line of its own, and free text interpolated into a rendered
   block beside it is whitespace-flattened onto a single line, so no line of
   the message body can be one.

   The id read back off that marker is held to the same rule as the one read
   off a submit answer: it is reduced to one inert path segment before it
   becomes a request path, and a marker body that no longer reduces to
   anything usable names no job. So a stored message cannot carry a job id
   into the request that polling and the clip download build, on this arm or
   the submit one.

   The provider's own failure text cannot add a marker either. When a job
   ends in failure, the reason OpenRouter reported is placed under the
   `### Video generation failed` heading with its line structure flattened,
   so it is prose on one line rather than a line of its own that the resume
   scan would read as a marker the pipe wrote.
2. If a marker is found AND a final ending also exists — a `<video>`
   block, or a `### Video generation failed` heading — the
   adapter returns the cached content (no re-poll, no double-submit).
3. If a marker exists but no `<video>` block, the adapter resumes
   polling that job_id — skipping submission.
4. If no marker, the adapter submits a new job AND emits the pending
   marker via the `'message'` event before spawning the bg poll loop.

This handles:

- **Browser refresh** during generation — reload picks up where it left
  off.
- **OWUI process restart** — the marker survives in the message body
  (DB-persisted via the on-submit `'message'` emit). When the user
  re-engages the chat and triggers a new pipe call, the resume path
  picks up the marker and re-polls. The pipe does NOT proactively scan
  chat history at startup for orphan jobs — recovery is user-driven on
  the next request. (Auto-startup-recovery is a v1.1 concern.)
- **Client disconnect mid-poll** — the in-process bg task continues. Its
  result populates the active-task registry. When the user returns and
  the chat re-fires `pipe()`, the resume path sees the in-flight or
  completed bg task and delivers the result.
- **A burst of status-poll errors** — `VIDEO_STATUS_POLL_MAX_ERRORS`
  consecutive failures ends the watching, not the job. An endpoint that
  is not answering says nothing about the render, so the persisted card
  is the still-running one: the marker stays and the resume offer is made
  wherever the marker can be stored. The user's circuit breaker is still
  charged once, because the endpoint that would have answered this job is
  the thing that did not, and a burst is one failed call like any other. A
  later poll that reports `failed` or `expired` still ends the job for real.
  Only transport-shaped failures count against this budget — a connection
  that failed, a read that timed out, or a status OpenRouter reported
  itself. A fault of the pipe's own code is neither counted nor retried: it
  would read identically on every attempt, so the pipe logs it with its
  traceback, names itself as the party at fault rather than blaming
  OpenRouter, and stops the watching on the first attempt with the same
  resumable card. It is still charged once against the request breaker,
  like any other failure after the job was submitted.
- **Scattered status-poll errors** — the same valve bounds a second,
  larger way. `VIDEO_STATUS_POLL_MAX_ERRORS` consecutive failures ends
  the watching as above, but any successful poll resets that tally, so an
  endpoint failing every other poll never runs one out. A cumulative
  budget of that value times five, counted across the whole watch however
  the errors are spaced, ends it too — the same card, the same resume
  offer, the same single breaker charge, worded for the scattered case.

What does NOT survive:

- **Chats with no stored row** (chat IDs starting with `temporary:`, `local:` or `channel:`): Open WebUI does
  not persist these to chat storage, so markers can't be written. The
  on-submit `'message'` emit is skipped for all three. `local:` is Open WebUI's legacy
  spelling of `temporary:`; `channel:` is an ordinary channel invocation, not an edge case —
  it is the one that *is* recoverable, and a channel resume additionally requires the
  requester to be admitted to that channel.
  They complete in-process but aren't recoverable across process
  restarts. What is lost is the chat's own message history, and nothing
  else: a generated video in a `channel:` conversation **is**
  attached to that channel, as a `channel_file` row, so the channel's
  members can open it, and so is a generated image on the direct image
  route. A generated image on the **chat route** is the exception and stays
  inline in the message, which is Open WebUI's own default for an inline
  image (`ENABLE_CHAT_RESPONSE_BASE64_IMAGE_URL_CONVERSION` off), so the
  channel's members still see it in the conversation rather than as a
  separate file. The second consequence is that on those three
  shapes the in-process handles — the active-task entry and the message
  lock — are the *only* duplicate-bill protection there is, which is why
  they are held until the owner's answer has been emitted, and why the
  entry is held even longer when the owner was stopped rather than
  finished. Holding the entry to the lifecycle's end is also what lets
  `pipe.close()` reach an orphan: `_stop_video_tasks` cancels exactly what
  `_video_active_tasks` holds, so a claim dropped by the request that
  started it is a job no shutdown can reach.
- **OpenRouter job expiry**: OpenRouter videos expire after a
  provider-specific window (typically days). Resuming a too-old job
  returns an `expired` terminal status which the adapter renders as a
  visible failure block.

A job that goes silent past `VIDEO_MAX_POLL_TIME_SECONDS` is *not* a
failure: the adapter persists pending content carrying the same marker,
so Continue Response on that message resumes the identical job.

A turn refused at the per-user cap on the resume path is likewise
persisted as a pending card, not a failure card. The job it found is
still running at OpenRouter and is still billed; the refusal only means
this turn could not take the slot it needed to go and collect it. The
card names the cap, keeps the marker, and is stored where the waiting
card was, so a later Continue Response — press Continue again, not
Regenerate — picks the *same* job back up once one of the user's other
jobs finishes. Writing a terminal card there instead would make the
refusal permanent: every later Continue on that message would short
circuit on it and return it verbatim, and the job would stay billed at
OpenRouter with no way to reach it.

`Pipe.close()` cancels in-process video lifecycle tasks during pipe
restart or OWUI shutdown. OpenRouter does not expose a cancel endpoint
for these jobs — persisted markers are the recovery mechanism on the
next request.

---

## Concurrency limits

Two valves cap simultaneous generations:

- **`MAX_CONCURRENT_VIDEO_GENS`** (default 2): global cap per pipe
  process. One semaphore object is the gate for the life of the
  process on one event loop, and a valve change resizes it in place
  rather than replacing it. A higher value admits that many more jobs
  at once; a lower one binds from the moment it is saved, counting the
  jobs already running — those finish first, and no new job starts
  until the pool is back under the new number. When exhausted, new
  requests wait silently in the semaphore queue. The permit is taken
  before the turn does any media work, so the ffmpeg frame-extraction
  ladder, the frame encoding and the file-host relay all run inside the
  held window as well as submission and polling.
- **`MAX_CONCURRENT_VIDEO_GENS_PER_USER`** (default 2): per-user cap.
  Implemented as a counter + per-user lock. The check runs before any
  frame is extracted or any reference relayed, so a turn over the cap
  costs no media work. The two arms of the check read differently,
  because they leave different things behind. A **new** generation over
  the cap returns an immediate visible error in chat, naming the cap,
  and leaves nothing running — the user must wait for one of their
  existing jobs to complete. A **resumed** generation over the cap also
  returns a visible card immediately, but the job it found in the
  message keeps running and keeps its bill, and the card is written as
  a pending card: the same marker, the cap named, and a note that the
  job is still running. Continue Response on that message again — not
  Regenerate — resumes the identical job once a slot frees.

If two requests target the same `(chat_id, message_id)` (e.g. a user
hits send twice on the same message slot), the active-task registry
deduplicates: one is the **owner** (does the work), the other is a
**waiter** (awaits the owner's bg task and emits the result on its own
chat connection). This holds even across browser tabs. The claim is held
until the owner's answer has been **emitted**, not merely computed: the
active-task entry and the message lock are both released from the owner's
own `finally`, after its `chat:completion`, so a second request arriving
in the window between "the job is done" and "the answer is out" waits and
is served the same result rather than starting a second job. On the
cancel path — Open WebUI's **Stop**, which cancels the request and leaves
the shielded lifecycle polling a job OpenRouter still bills — the message
lock is still released when the request returns, but the active-task entry
is not: the lifecycle that owns it drops it when it finishes, so the entry
is released once the lifecycle has finished *and* the owner has emitted,
whichever is later.

A request that arrives with no usable `chat_id`/`message_id` metadata —
the plain API route — is keyed on `(f"api:{request_id}", "")` instead,
so it starts the job rather than being refused, and two such calls never
share one job. The key is per **request**, not per conversation: a client
that retries the same logical request gets a new `request_id` and
therefore a second job. The `chat_id` itself stays empty throughout, so
the finished video is never attached to a chat that does not exist.

A **rejected** job on that leg now leaves the pipe as an HTTP error
rather than as a card: the status the pipe resolved on the status line and
the same number in `error.code` (the upstream status, and `502` when the 200
from `/videos` was not an OpenRouter document), or a `500` carrying
`Video generation failed.` when the fault is one the pipe owns. An
**accepted** one answers with the clip when the job succeeds, and leaves the same
way when the lifecycle that watches it fails: a rewritten status-poll body on that
arm is a `502` naming the endpoint and the `Content-Type` and quoting no excerpt,
on both the turn that submitted the job and one that joins an active one. See
[Error Handling & User Experience](error_handling_and_user_experience.md#c-api-callers-with-no-chat-http-error-instead-of-a-card).

Single-worker only: `_video_active_tasks` is process-local. Multi-worker
deployments would lose the dedupe guarantee — that's why this is a
single-worker constraint and documented as such. Multi-worker exact-once
would need a Redis lock and is a v1.1+ concern.

---

## Configuration valves (admin)

Nineteen admin valves and sixteen per-model filter valves control the video subsystem. The admin ones are all visible in Admin →
Functions → OpenRouter pipe → Valves; the per-model filter ones live on each generated video filter, in the rows that follow the core table.

| Valve | Default | Range | Purpose |
|-------|---------|-------|---------|
| `ENABLE_VIDEO_GENERATION` | `True` | bool | Master kill switch. A video-generation model is never answered from as a Fusion panel, judge or synthesis member: a Fusion turn that names one takes the ordinary chat path and starts no job. False removes all video models from `pipes()` output and deactivates all installed per-model video filter rows at the next model-list refresh; the rows are identified by their source, so a hand-made copy of one of these filters' source is switched off too. `AUTO_INSTALL_VIDEO_FILTERS` is the install valve for that family. Turning it back on re-activates a filter the pipe itself switched off whose family's install valve, `AUTO_INSTALL_VIDEO_FILTERS`, is still on; a row that valve has retired stays off until that valve comes back on. A row the pipe re-arms comes back private rather than shared: Open WebUI puts every filter marked Global at the front of every model's list, so a row an admin made Global is made private again in the same write that re-enables it. The pipe keeps a fingerprint of the filter's settings (valve values, name and Default Filter tick) from the moment it switches it off. A change to them afterwards is read as an edit and the filter still comes back; switching it on or off by hand, or saving the same values again, is read as the admin's choice and the filter stays as the admin left it. A change and a switch by hand made between two model-list refreshes read as an edit, so the filter comes back that once. A filter an earlier version switched off has no fingerprint and behaves as before: a later write by an admin leaves it off. |
| `AUTO_INSTALL_VIDEO_FILTERS` | `True` | bool | Install per-model filter rows in OWUI Functions table on `pipes()`. A model whose catalogue entry publishes no video contract is left as it is: any filter it already has is kept, and none is installed for it, and the same holds for a model whose install this pass could not write. With this off, an installed row whose stored source is out of date is logged but never rewritten, so every fix to that filter stays undelivered until it is on. Turning this off retires the rows the pipe installed for it - switched off, not deleted, so their settings survive - and turning it back on brings them back; a copy an admin installed by hand carries no such record and is left alone until the first refresh with this valve on claims it, and it is retired from that refresh on. A row the pipe re-arms comes back private rather than shared: Open WebUI puts every filter marked Global at the front of every model's list, so a row an admin made Global is made private again in the same write that re-enables it. The pipe keeps a fingerprint of the filter's settings (valve values, name and Default Filter tick) from the moment it switches it off. A change to them afterwards is read as an edit and the filter still comes back; switching it on or off by hand, or saving the same values again, is read as the admin's choice and the filter stays as the admin left it. A change and a switch by hand made between two model-list refreshes read as an edit, so the filter comes back that once. A filter an earlier version switched off has no fingerprint and behaves as before: a later write by an admin leaves it off. A row an earlier install of this pipe wrote — the pipe function was renamed or re-created, so its record names an id Open WebUI no longer loads as a pipe — is retired too. |
| `AUTO_ATTACH_VIDEO_FILTERS` | `True` | bool | Attach each filter to its corresponding video model row. Turning this off detaches the filters the pipe attached; a filter id an admin attached by hand is left alone. A `help` reply on a video model lists no controls at all, because the panel that card describes is not on the model. A pass that cannot find the panel it was told to attach leaves the existing one in place and tries again at the next pass. |
| `AUTO_DEFAULT_VIDEO_FILTERS` | `True` | bool | Keep per-model filter enabled by default per chat (**re-asserted on every catalog metadata sync** — admins who manually disable a filter will see it re-defaulted on the next sync; set to `False` to opt out). A pass that cannot find the panel it was told to attach leaves the existing one in place and tries again at the next pass. |
| `VIDEO_INITIAL_POLL_DELAY_SECONDS` | `5.0` | 0.0–60.0 | Wait before the first poll on a freshly submitted job. |
| `VIDEO_POLL_INTERVAL_SECONDS` | `5.0` | 1.0–60.0 | Base polling interval. |
| `VIDEO_POLL_BACKOFF_FACTOR` | `1.2` | 1.0–4.0 | Multiplier applied to the interval after each non-terminal poll. |
| `VIDEO_POLL_INTERVAL_MAX_SECONDS` | `20.0` | 1.0–120.0 | Cap on the polling interval after backoff. |
| `VIDEO_MAX_POLL_TIME_SECONDS` | `1800` | 30–7200 | Max time a job may go silent — reset by every status check that reports the job still running. On expiry the card is persisted as still running, not failed. Floored at `VIDEO_POLL_INTERVAL_MAX_SECONDS` + the HTTP read timeout. |
| `VIDEO_STATUS_POLL_MAX_ERRORS` | `5` | 1–25 | Tolerable consecutive status-endpoint failures or error answers, and (as a multiple of this value) such failures in total across one watch, before the pipe stops polling; the job is not failed. A fault of the pipe's own code is not counted and is not retried. |
| `VIDEO_DOWNLOAD_CHUNK_SIZE` | `1048576` | 65536–8388608 | Chunk size in bytes for streaming download. |
| `MAX_CONCURRENT_VIDEO_GENS` | `2` | 1–100 | Global concurrency cap per pipe process. Applies on the next generation, with no restart; a lower value binds from that moment and jobs already running finish first. |
| `MAX_CONCURRENT_VIDEO_GENS_PER_USER` | `2` | 1–25 | Per-user concurrency cap. |
| `VIDEO_FRAME_IMAGE_MIME_ALLOWLIST` | `image/jpeg,image/png,image/webp` | comma-list | Allowed MIMEs for frame images. A frame extracted by the pipe from a prior video is re-encoded to the first listed type it can write (JPEG, then WebP, then PNG) before it is stored. A non-empty list naming none of `image/jpeg`, `image/png` and `image/webp` is refused at save time; empty is accepted and permits no type, and so is a stored value that names none of the three, which is left empty on load. In either case the pipe's own frame is left out with a note, and the video still renders. |
| `VIDEO_OUTPUT_MIME_ALLOWLIST` | `video/mp4,video/webm` | comma-list | Allowed MIMEs for downloaded video (header first; bytes consulted only when the header is unlisted). |
| `VIDEO_REFERENCE_ALLOWED_DOMAINS` | `""` | comma-list | Hosts a per-user reference URL may name before this pipe forwards it. Applies to the filter's own reference fields, **and** to any key under the free-text `provider.options` box and to the JSON controls (`VIDEO_KEYFRAMES`, `VIDEO_BACKGROUND`, `VIDEO_CAPTION`, `VIDEO_VOICE_SETTINGS`, `VIDEO_CONTENT_MODERATION`), on the same check over every address in the built request. Exact-or-parent host match, case-insensitive; a bare host matches on any port, a `host:port` entry names that host on that port only, and a URL with no port is read as the port its own scheme implies; empty means unrestricted, which is the default. Additional to the `https://`/SSRF address check, which still runs either way; takes no `!` block entries and no CIDR ranges, and (unlike `ALLOW_INSECURE_HTTP_HOSTS`) a listed parent covers its subdomains. A link the media relay published for this request is recorded as the pipe's own and goes out whatever this holds; a host address a user typed is not recorded and is not exempt.The image side has its own valve, `IMAGE_REFERENCE_ALLOWED_DOMAINS`, on the same dialect; the two are separate so an operator can bound one family and leave the other open. |
| `VIDEO_AIGC_WATERMARK` | `str` | `""` | passthrough `aigc_watermark` | `"aigc_watermark"` allowed | H3, H3 Max |
| `VIDEO_BACKGROUND` | `str` | `""` | passthrough `background` | `"background"` allowed | Avatar IV |
| `VIDEO_CAPTION` | `str` | `""` | passthrough `caption` | `"caption"` allowed | Avatar IV |
| `VIDEO_CONTENT_MODERATION` | `str` | `""` | passthrough `contentModeration` | `"contentModeration"` allowed | Aleph 2.0, Gen-4.5 |
| `VIDEO_EXPRESSIVENESS` | `Literal["", "high", "medium", "low"]` | `""` | passthrough `expressiveness` | `"expressiveness"` allowed | Avatar IV |
| `VIDEO_FIT` | `Literal["", "contain", "cover"]` | `""` | passthrough `fit` | `"fit"` allowed | Avatar IV |
| `VIDEO_KEYFRAMES` | `str` | `""` | passthrough `keyframes` | `"keyframes"` allowed | Aleph 2.0 |
| `VIDEO_MOTION_PROMPT` | `str` | `""` | passthrough `motion_prompt` | `"motion_prompt"` allowed | Avatar IV |
| `VIDEO_OUTPUT_FORMAT` | `str` | `""` | passthrough `output_format` | `"output_format"` allowed | Seedance 2.5 |
| `VIDEO_REMOVE_BACKGROUND` | `Literal["model_default", "on", "off"]` | `"model_default"` | passthrough `remove_background` | `"remove_background"` allowed | Avatar IV |
| `VIDEO_RETURN_LAST_FRAME` | `str` | `""` | passthrough `return_last_frame` | `"return_last_frame"` allowed | Seedance 2.0 Mini |
| `VIDEO_SAFETY_TOLERANCE` | `str` | `""` | passthrough `safety_tolerance` | `"safety_tolerance"` allowed | FLUX.3 Video, FLUX Video Edit, FLUX Video Upscale |
| `VIDEO_TITLE` | `str` | `""` | passthrough `title` | `"title"` allowed | Avatar IV |
| `VIDEO_VERSION` | `str` | `""` | passthrough `version` | `"version"` allowed | FLUX.3 Video |
| `VIDEO_VOICE_ID` | `str` | `""` | passthrough `voice_id` | `"voice_id"` allowed | Avatar IV |
| `VIDEO_VOICE_SETTINGS` | `str` | `""` | passthrough `voice_settings` | `"voice_settings"` allowed | Avatar IV |
Tuning hints:

- **High-volume deployments** with many users: bump
  `MAX_CONCURRENT_VIDEO_GENS` (process-wide cap) but keep
  `MAX_CONCURRENT_VIDEO_GENS_PER_USER` low (per-user fairness). Watch
  memory pressure — each lifecycle pins a temp file ~50 MB to ~500 MB.
  The cap binds during the edit, so lowering it stops new jobs at once even
  while the ones already running drain.
- **Long jobs** (Sora 20s clips): no change needed.
  `VIDEO_MAX_POLL_TIME_SECONDS` bounds silence, not duration, so a render
  that keeps reporting progress runs to completion at any length.
- **Slow networks** to OpenRouter: bump `VIDEO_POLL_INTERVAL_MAX_SECONDS`
  to reduce poll storm.
- **Smaller storage budgets**: the per-item receive ceiling is fixed, so an oversized generated video is refused with a message that names the ceiling, before it reaches the file backend.
  The pipe sets no limit of its own on what users send *out*; to bound what can be attached at all, use Open WebUI's own **Max Upload Size** (Admin Panel > Settings > Documents).

---

## Errors and troubleshooting

### "### Video generation failed" and a body that is not OpenRouter's

The card says the endpoint answered with a body that is not an OpenRouter response, and
names the upstream `Content-Type` beside it. That is a proxy, CDN or WAF in front of the
deployment rewriting the reply — the request was accepted, and what came back was not a
document. Three things follow from it, and none of them is a failed call:

- **It is not charged to your breaker.** The network path produced that body, not
  OpenRouter, so five rewrites inside `BREAKER_WINDOW_SECONDS` will not open your circuit
  for your chat requests. Every other failure after the request is accepted — a job id the
  provider did not return, a provider-reported error, a poll that fell over — is charged
  exactly once, as before, except a clip the pipe's own download policy refused and a
  completed video none of whose clips Open WebUI stored, which are not charged.
- **It is not retried.** The request may already have run and been billed upstream, and a
  rewritten reply is rewritten again.
- **The excerpt is quoted, not scrubbed, and fenced.** The first 200 characters of what
  arrived appear inside a code block, verbatim: a WAF's own words are the evidence, and
  `docs/security_and_encryption.md` is explicit that the fence is containment rather than
  redaction. On a **channel** chat the excerpt is withheld entirely and the card keeps only
  the diagnosis that names nobody — the endpoint and the `Content-Type` — because every
  member of the room reads it.

This card is built from the exception rather than rendered through
`SERVICE_ERROR_TEMPLATE`, unlike a picture-only image generation's. That is deliberate and
it is load-bearing: `_extract_video_job_marker` and `_looks_like_final_video_content` parse
the `[openrouter:v1:videojob:…]` markers and the literal `### Video generation failed`
heading back out of the persisted transcript when a turn continues, and the template has no
marker placeholder. The video card therefore borrows the fence and the channel withholding,
and keeps its own heading and markers.

### "AUTO_ATTACH_VIDEO_FILTERS is enabled but no OpenRouter Video Generation filters are installed"

The catalog manager couldn't ensure per-model filter installs. Causes:

- `AUTO_INSTALL_VIDEO_FILTERS` is False — turn it on.
- The pipe's API key is invalid — `pipes()` exited early before installing.
- Open WebUI's `Functions` table is read-only or has a permission issue
  for the pipe's user context. Each affected model keeps the panel it already
  carries, and the pipe retries on the next pass; once the write lands
  the panel is installed and attached as usual.

### Filter is in Filters list but not toggled on

The per-model filter row exists but isn't auto-attached to the model.
Either `AUTO_ATTACH_VIDEO_FILTERS` is `False`, or the catalog metadata
sync hasn't run since the last filter install. Toggle the auto-attach
valve off → save → on → save to force a resync, or restart the pipe.
If the toggle above is already on and the model is still not attached,
the model is one whose catalogue entry publishes no video contract: it
has no filter to attach, and `AUTO_ATTACH_VIDEO_FILTERS` does not
detach a panel it left alone earlier either. Switching the valve off
does release the panels the pipe attached — including a model in exactly
that state — so an off/on cycle is the way to clear one.

### "Generated video is empty" / "Generated video temp file is missing"

The download step failed mid-stream or wrote zero bytes. Check:

- OpenRouter job status was actually `completed` (not `failed`/`expired`).
- The clip URL is not refused by the pipe's own address policy. It is built from your
  `BASE_URL`, and a gateway on a private address is exempt for that download, so an
  ordinary private gateway is not the cause; a cleartext `http://` gateway is, unless
  `ALLOW_INSECURE_HTTP` is on with the host allowlisted. Check the log line
  `Remote streaming download blocked by security policy` for the reason.
- Open WebUI's `AIOHTTP_CLIENT_TIMEOUT` is not cutting the clip. When that environment
  variable is set on Open WebUI, a clip that has not finished arriving within that many
  seconds is cut, retries included, and the log line says
  `did not finish within Open WebUI's AIOHTTP_CLIENT_TIMEOUT`. Unset, which is Open WebUI's
  default, the pipe applies no time limit to the download.
- Downstream storage (`STORAGE_PROVIDER`) is healthy and writable.
- The pipe process has filesystem write permission to its temp dir.

### "Generated video was not stored" / "Generated video could not be stored in Open WebUI"

OpenRouter completed the job and the pipe downloaded the clips, but Open WebUI
stored none of them. The generation is billed and its cost is recorded. The
card does not count toward the user's request limit, and the user's earlier
failures are cleared, as they are by a video that is delivered.

- **"…larger than Open WebUI's Max Upload Size (Admin Panel > Settings >
  Documents)"** — Open WebUI's upload handler answered `413` because a limit is
  set under that setting and the clip is bigger. Open WebUI sets no limit by
  default. Raise or clear the setting in Open WebUI; the pipe has no setting
  for it. The WARNING in the log reads
  `Open WebUI's Max Upload Size refused <file>, so it was not stored`.
- **"…the upload failed"** — Open WebUI's storage did not take the file (the
  log carries `Failed to streaming-upload … to OWUI storage` with the error),
  or the request carried no user or request to store the file under (the log
  says the job `has no resolved storage identity`).

### "The selected video model does not accept frame images"

You attached an image to a chat with a model that has no
`supported_frame_images` (e.g. Sora 2 Pro) AND set Frames to anything
other than `none`. Either pick a frame-capable model or set Frames =
`none`.

### "Not sent with this video: … a video request takes frames or references, not both"

A picture, clip or sound file you attached was left out because the
request was already carrying frames, and what you attach goes in as frames
or as references, never both. With Frames on `auto` the pipe sends references
instead only on a model that takes reference pictures and only when your
message does not ask to start or end on a picture; Frames set to
`first_only` or `first_last` sends the frames. To send pictures as
references, say in your message what they are, such as the character or the
place, on a model that takes reference pictures; on any other model attach
no more pictures than it has frame slots. How the choice is made is under
[Attachments that are not frames](#attachments-that-are-not-frames).

### "Frame image MIME 'application/octet-stream' is not allowed"

The attached image's content_type wasn't in
`VIDEO_FRAME_IMAGE_MIME_ALLOWLIST`. The pipe reads the type from the file
record, and falls back to one derived from the file's own name when the
record carries none, so reaching this with a name the platform cannot type
means neither a recorded type nor a usable extension was available — re-attach
via the chat input rather than via URL ingestion.

This error can only come from a **user-attached** frame. A frame the
pipe extracted from a prior video in the chat is re-encoded before it
is stored, so it is uploaded under a listed type; a list naming none
of `image/jpeg`, `image/webp` and `image/png` is the one case where the
extracted frame cannot be converted, and there it is left out with a
note in the chat rather than failing the request.

### Generation status shows "expired"

OpenRouter timed out the upstream provider and discarded the job. The
adapter renders a visible failure block. Re-submit the prompt to start
a fresh job.

### "Multiple OpenRouter Video Generation filter candidates found"

Log warning. Indicates two or more filter rows match the marker for the
same model. The pipe uses the active, most recently updated one, which is
also the row the "Multiple ... candidates found" warning names. The warning is
written once for a given set of rows after each restart, and again when the set
changes; a repeat of the same set is written at `DEBUG`. The pipe remembers the
300 most recent filter-row warnings, so a set it has forgotten since is written
again. Manually delete duplicates from Admin → Functions if you want to clean up.

### Chat reload after disconnect shows duplicate video

Was a bug in earlier versions where the bg task and outer adapter both
emitted the same content. Fixed in the current bundle — the bg task no
longer emits, only the outer/waiter does. If you still see duplication,
ensure you're running the latest bundle.

### Two `<video>` players for one generation

Same root cause as above (duplicate emit), and distinct from a job that
legitimately returned two clips: a genuine multi-clip generation has one
marker pair and one player per clip, while the duplicate-emit bug
repeats the whole content block, markers included. Fix is in the current
bundle. Symptom in older bundles: chat assistant message contains the
entire content block twice, with the second copy's marker
`[openrouter:v1:videojob:...]` visibly leaked because there's no newline
before it.

---

## Architecture overview

Roughly, in order of who-calls-who:

```
pipe()
  └─ orchestrator dispatches to VideoGenerationAdapter.generate() if
     model.features has "video_generation"
        ├─ help short-circuit (prompt == "help" → render_video_help)
        ├─ resume check (read message → scan for [videojob:...] marker)
        ├─ intent classification, when it is switched on and the turn
        │  qualifies — may answer with a clarification instead of a job,
        │  and degrades open if it fails
        ├─ acquire user slot
        ├─ choose frames or references — a request carries one, never both —
        │  from the Frames choice, what the helper's reading of the message
        │  says about the pictures and whether the model takes reference
        │  pictures; what cannot go is named as not sent, before any
        │  attachment is read
        ├─ prepare attachments
        │     ├─ frame images inlined as data URLs
        │     └─ clip and sound references need a public https link, so
        │        with the file-host valves on the pipe uploads them and
        │        sends the link (media_relay); without those valves such
        │        a reference is left out with a notice. A reference is
        │        only uploaded when the requester owns the file and the
        │        stored record names its media type, at most sixteen per
        │        request, inside one wall-clock budget for the whole
        │        request, shared evenly across the turn's attachments
        │        rather than first-come; the chat is told which host and
        │        for how long
        │        BEFORE the first byte is sent, and nothing is uploaded
        │        when that could not be delivered. A file that did go out
        │        is written into the message Open WebUI stores, so the
        │        record survives a reload and a resumed job
        ├─ build the request body (top-level fields the model publishes,
        │  the rest under provider.options.<slug>), resolving and checking
        │  every address it carries — done before the global slot is taken,
        │  since the hosts come from the request and decide how long the
        │  lookups block
        ├─ acquire global semaphore
        ├─ submit job via OpenRouterVideoClient.submit(); read the job id
        │  out of the accepted payload
        ├─ emit pending content via OWUI socket 'message' event
        │      (routed to Chats.upsert_message_to_chat_by_id_and_message_id —
        │       persists the [videojob:<id>] marker BEFORE the bg task starts)
        ├─ spawn _run_lifecycle_after_submit() as bg asyncio.Task
        │     ├─ poll with backoff until terminal status
        │     ├─ download each generated clip (streaming, bounded, capped
        │     │  number of outputs)
        │     ├─ Check declared type against VIDEO_OUTPUT_MIME_ALLOWLIST, sniffing only if unlisted
        │     ├─ stream-upload to OWUI storage (per-backend: Local/S3/GCS/Azure)
        │     ├─ insert Files row + link to chat
        │     ├─ build success content (markers + <video> blocks)
        │     └─ return VideoLifecycleResult — emits status lines, but never
        │        the message content
        ├─ outer awaits bg task with asyncio.shield (survives client disconnect)
        ├─ outer emits status line + chat:completion (the SOLE emit)
        ├─ outer finally releases the active-task entry + message lock
        │  (AFTER the emit, so a second request in the emit window is served
        │   the same job rather than starting one; on the cancel path the entry
        │   is released by the lifecycle instead, when that job finishes)
        └─ outer returns content string
              └─ functions.py wraps as SSE chunk, OWUI middleware accumulates,
                 stream finalizer upserts to message DB (one write).

  └─ if AUTO_INSTALL_VIDEO_FILTERS:
        ensure_openrouter_video_gen_filter_function_ids(available_models)
          ├─ one settings row per video model, built from its own contract
          ├─ a model with no published contract gets none
          └─ each install in own try/except — a model whose install could not be
             written keeps the panel it already carries, and only for that model

  └─ if not ENABLE_VIDEO_GENERATION:
        (from _deactivate_switched_off_filters, before any install)
        _retire_variant_video_filters() switches off every active per-model video
        filter row this pipe owns, and marks it pipe-owned, so
        ENABLE_VIDEO_GENERATION=True brings it back
```

Key invariant: **exactly one `_emit_completion` per dedupe key** — the
`(chat_id, message_id)` pair for a chat turn, and the
`(f"api:{request_id}", "")` pair for a request that carries neither.
The bg task does the work and returns the result;
the outer (or waiter for de-duped re-entries) is the sole emitter. This
prevents the duplicate-content / leaked-marker bug class. The dedupe
handles are released once both conjuncts hold — the owner's answer is out
**and** the lifecycle is finished — so the interval the job is running is
covered and the residual window is only Open WebUI's own write of the
final row, the pipe has no write path for it. When the owner was stopped
instead of finishing, the second conjunct is the lifecycle's own, and it
is the lifecycle that releases the entry.

Second invariant, on the way in: **a clip or a sound file is only ever
sent as a link**. OpenRouter takes those references as https URLs, so
there is no inline-data path for them to fall back to — a file that
cannot be given a link is left out and the user is told why, rather than
being encoded into the request and silently dropped at the other end.
Pictures are the exception: a frame image is always inlined, and an image
reference is inlined too unless it has been sent to the file host as well.

Third invariant, on the same way in: **nothing is published without the
user being told first, and only the owner of a file may publish it**. The
upload is anonymous — that is what lets it work with no account — so it
carries no credential anybody here could later use to delete it, and the
notice says so rather than implying a takedown that nobody can perform.
The notice is a precondition, not a formality, so it is refused — and the
upload does not happen — when it is empty, when the chat will not carry
it, and when the operator's own `FILE_HOST_NOTICE` template holds a
placeholder the pipe cannot fill. That last one is named in the server log
by the placeholder itself, so a typo is a repair rather than a mystery.
Two chats cannot be warned at all, and both refuse the request rather than
publishing quietly: a `channel:` conversation, which Open WebUI hands an
emitter with no `notification` branch, and a request it runs on its own
behalf such as a sub-agent's, whose emitter returns before the socket. The
error names which of the two it was and where to send the attachment
instead. The line itself is shown live to a person watching the chat; the
written record the finished message keeps is what one who is not gets.
Read access inside Open WebUI is granted by sharing a chat, a channel, a
knowledge base or a workspace model; publication is not, so a reference
the requester can open but does not own is withheld with a note.

Key files:

- [`integrations/video.py`](../open_webui_openrouter_pipe/integrations/video.py)
  — `VideoGenerationAdapter` (entry point, lifecycle, emit).
- [`integrations/video_client.py`](../open_webui_openrouter_pipe/integrations/video_client.py)
  — `OpenRouterVideoClient`, the HTTP client for `/videos/*` endpoints.
- [`integrations/video_catalog.py`](../open_webui_openrouter_pipe/integrations/video_catalog.py)
  — fetches `/videos/models` and registers them in
  `OpenRouterModelRegistry`. Each read is capped at 15s and the whole
  modality sweep at 45s, so the number of video models never becomes the
  time the picker takes to appear; a model whose read did not finish in
  time, or answered nothing usable, keeps the input kinds it last
  published, so the only model published without any is one nothing has
  ever read. The request path runs no per-model reads at all: a chat turn
  refreshes the video *list* once per TTL window and never the modality
  sweep behind it, and it does not satisfy the freshness check that
  guards that sweep either, so the next picker build performs it — against
  the rows that chat path already registered, without re-fetching the list
  it has just fetched. A request-path refresh carries each model's previous
  input kinds forward onto the freshly fetched rows rather than clearing
  them. The retry clock is stamped once an attempt completes — a failed or
  empty fetch, or a successful registration — but not while the modality
  sweep is still running, so a fetch cancelled mid-sweep neither loses the
  video models nor suppresses the next attempt. Each of those three stamps also writes
  the fingerprint of the account that asked, so the window is a hit only
  for that account: fetch under key A, call under key B inside the window,
  and B is asked anyway rather than answered from A's rows. One fingerprint
  rather than one per outcome, because there is one video clock and the
  image catalogue's two share a stamp for the same reason. The master-off
  arm clears it with the clock, so a valve off/on cycle refetches under the
  key in hand. A **failed** fetch also opens a backoff: the next attempt is
  no sooner than 5 seconds later, then 10, 20, 40, 80 and 160, capped by
  `MODEL_CATALOG_REFRESH_SECONDS` whenever that is set below 160, so the
  first media retry after a blip costs the picker seconds rather than a
  whole interval. The count is kept per OpenRouter account and per media
  catalog, so one key's outage never paces another's video list, and a
  successful registration clears it. An **empty** fetch stamps the clock and
  leaves the count alone -- an empty list is an answer, not a fault, and
  counting it would pace a healthy catalogue behind one that is merely
  quiet. The modality sweep keeps a
  record of its own beside that clock, stamped by a failed fetch, an empty
  fetch, or a completed sweep, and only a caller that swept stamps it. The
  fetch is single-flight: concurrent
  callers on a cold cache queue on one lock, one caller fetches and the
  rest re-check the clock behind it, so a refresh that fails is still
  one refresh. A request that arrives while a sweep is in flight is
  answered from the catalogue the registry already holds and never waits
  -- but the sweep registers its rows only when it finishes, so on a
  registry that holds none yet (the first sweep after a worker start, or
  after the valve is toggled off and on) that answer is an empty list, and
  a request for one of these models would be refused as if the operator
  had configured it away. Those refusals name the cause instead: the video
  catalogue is still loading and the next turn will carry the model. The
  request is still not made to wait.
- [`integrations/media_relay.py`](../open_webui_openrouter_pipe/integrations/media_relay.py)
  — puts an attached clip or sound file behind a public link so it can be
  sent as a reference: which hosts are known, which origins each may
  answer with, how long each keeps a file, and the
  retries. A 200 carrying a link the chosen host does not serve is not an
  answer, and whatever the host did say is quoted inertly rather than
  rendered into the chat as markdown, under a bound of 120 characters so a
  multi-kilobyte bot wall or error page cannot take over the message.
- [`integrations/video_intent.py`](../open_webui_openrouter_pipe/integrations/video_intent.py)
  and [`integrations/video_intent_prompts.py`](../open_webui_openrouter_pipe/integrations/video_intent_prompts.py)
  — work out what the turn is asking for before a job is submitted; see
  [the intent classifier document](openrouter_video_intent_classifier.md).
- [`integrations/video_help.py`](../open_webui_openrouter_pipe/integrations/video_help.py)
  — per-model help blurbs, with the capability lines and the control list
  read from the live catalog row.
- [`integrations/video_types.py`](../open_webui_openrouter_pipe/integrations/video_types.py)
  — `VideoLifecycleResult`, `DownloadedVideo` dataclasses.
- [`integrations/provider_options.py`](../open_webui_openrouter_pipe/integrations/provider_options.py)
  — the per-transport set of provider keys OpenRouter documents. The video
  schema defines `options` and nothing else, so a routing preference that
  belongs to chat completions is dropped here rather than sent where
  nothing would enforce it.
- [`filters/video_filter_renderer.py`](../open_webui_openrouter_pipe/filters/video_filter_renderer.py)
  — generates the per-model OWUI filter source code.
- [`filters/filter_manager.py`](../open_webui_openrouter_pipe/filters/filter_manager.py)
  — installs filter rows in OWUI Functions table.
- [`storage/video_persistence.py`](../open_webui_openrouter_pipe/storage/video_persistence.py)
  — thin resume-path helper that reads the persisted chat message to
  detect prior `videojob` markers; a `channel:` read is authorised
  against the channel first. A saved chat's message is read as its one
  `chat_message` row, through `read_chat_message` in
  [`storage/owui_chats.py`](../open_webui_openrouter_pipe/storage/owui_chats.py),
  and Open WebUI's whole-chat getter, which loads every message of the
  chat, answers instead only when Open WebUI has no such table or method,
  the row is missing or belongs to another chat, or the row read fails.
- [`storage/multimodal.py`](../open_webui_openrouter_pipe/storage/multimodal.py)
  — `_download_remote_url_streaming`: the size- and type-bounded download
  that fetches the finished clip. Video generation is its only caller; the
  non-streaming sibling next to it is what the rest of the pipe uses.
- [`storage/owui_files.py`](../open_webui_openrouter_pipe/storage/owui_files.py)
  — `OwuiFileGateway.upload_to_owui_storage_from_path` and
  `try_link_file_to_chat`, which put the downloaded clip into OWUI storage
  and attach it to the chat.
- [`models/registry.py`](../open_webui_openrouter_pipe/models/registry.py)
  — `register_video_models()` merges video models into the chat catalog. A model
  in both catalogs keeps its chat context length, feature set, pricing, display
  name and capability flags alongside the video controls, the two picture keys
  excepted — but its tool-calling
  parameters are the video row's own, so `TOOL_CALLING_FILTER` does not apply to
  it and such a model is invisible to a tool-calling filter. A hybrid takes the
  video row's description when the chat row publishes none of its own, and is
  never free while merged, because `spec_derived_flags` stamps any spec carrying
  a video contract `free: false`; both are the chat row's own values again once
  it leaves the video catalog. A model only in the
  video catalog registers with the video row's own values. Whether a video model
  takes a picture is read from its `supported_frame_images` list, not from its
  mere presence in `/videos/models`: the `vision` feature and the
  `capabilities.vision` flag Open WebUI draws its checkbox from follow that one
  fact, so a row publishing no frame images is unticked on both surfaces and the
  composer refuses a picture at attach time rather than the pipe dropping it at
  send time. `capabilities.image_generation` follows the row's own output
  modalities the same way, so Open WebUI draws no Image Generation row for a
  model that cannot draw. On a model in both catalogs the two picture keys
  restate that merged feature set rather than keeping the chat row's own answer:
  a dual row whose video leg takes a frame ticks the box, and one whose chat leg
  takes pictures keeps it, so the composer never refuses an attach the row's own
  features accept. The other seven flags keep the chat row's answer, and so do
  the row's chat context length, feature set, pricing, display name and
  capability flags: they stay alongside the video controls, and they stay there
  across a chat refresh too — a `/models` answer that republishes a norm the
  video catalog still publishes is re-merged rather than replaced, because the
  video catalog's claim is what makes the row video-capable and a republish is
  not a withdrawal. A
  sweep that
  completes with none keeps every model the video catalog itself registered
  and logs, once, that the previous set was kept, so a `200` with an empty
  `data` array — which is what a proxy, a CDN or an upstream edge in front of
  OpenRouter answers with — cannot empty the picker. A non-empty sweep that
  stops listing a model does retire it; a model the chat `/models` catalog
  also publishes is spared by that chat provenance, not by being unowned, and
  is retired only when `/models` stops listing it. Republished is not the same
  as withdrawn: while the video catalog still publishes a norm, a chat refresh
  that republishes it re-applies the same merge, so the row keeps its
  `video_model`, its `video_generation` feature and its video-only capability
  flag instead of losing them for the length of a catalog cache window. Only
  the video catalog's own claim decides that, and a norm it claims but has no
  row for is left alone rather than handed a contract with nothing to serve.
  Spared is not the same as
  untouched: a model the
  video catalog stops listing at all -- whether a sweep that publishes fewer
  rows, and whether the rows are gone because the endpoint was retired
  or because `ENABLE_VIDEO_GENERATION` was turned off after a successful fetch
  -- is also returned to the chat catalog's own features, capability flags,
  description, free-model status, architecture and tool-calling parameters,
  and loses the video contract with them. The
  tool-calling parameters matter because they are the video endpoint's
  passthrough set and not the chat model's; a spec still carrying the video
  row's reads as tool-incapable to `TOOL_CALLING_FILTER` and to the request
  build, which then posts no tools at all. A fetch that raised retires
  nothing. The cost of keeping the models is that a genuine *total* withdrawal
  is not honoured until the worker restarts or `ENABLE_VIDEO_GENERATION` is
  toggled off and on, because no non-empty answer will ever arrive to
  reconcile it; Open WebUI keeps its previous base-model list on an empty
  answer for the same reason, and the chat catalog raises and keeps its cache.
  Turning the valve off still clears the catalog outright. What is honoured is
  the model list. The Open WebUI model row of a video model OpenRouter stopped
  listing is a separate matter: the check behind
  `REMOVE_DROPPED_MODELS_AFTER_READS` removes it after that many complete
  checks in a row, and only while `ENABLE_VIDEO_GENERATION` is on, because the
  check reads the video model list only then. With the valve off, or the count
  at `0`, the model editor is where the row is retired.
- [`models/catalog_manager.py`](../open_webui_openrouter_pipe/models/catalog_manager.py)
  — metadata sync that attaches and defaults filters, and remembers which
  models' catalogue descriptions mention references.
- [`core/config.py`](../open_webui_openrouter_pipe/core/config.py)
  — Valve definitions.

---

For the rest of the pipe — repository layout, the normal chat request
lifecycle, background workers — see
[the developer guide](developer_guide_and_architecture.md).
