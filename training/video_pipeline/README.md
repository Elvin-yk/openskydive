# Desktop media → protocol-v2 action datasets

## Desktop media

From the repository root, install the development dependencies with
`python -m pip install -e ".[dev]"`. The local importer uses Pillow, NumPy
and OpenCV. It reads one file or a directory of images and videos. Use
only authorized, redacted media and a new private output directory.

```bash
python -m training.video_pipeline --input media --out draft
python -m training.video_pipeline --input screen.png --instruction "Click Save" --out screenshot
python -m training.video_pipeline --input session.mp4 --events events.jsonl --out labelled
```

Open `draft/review.html` locally. Inspect the proposed point or stroke on the
original observation and compare any verification frames. Fill in the instruction,
change the category, click the original image to correct a point or edit the
norm1000 action. Approve or reject each example individually. Export the decisions
before closing the page. To export just the decided rows, use the original
`review.jsonl` and the downloaded file.

```bash
python -m training.video_pipeline --input draft/review.jsonl --decisions decisions.jsonl --out reviewed
python -m training.v2_data_mixer --video-dataset reviewed --frozen-eval held-out.jsonl --out mix
```

Use a real, independent held-out manifest. If `draft/train.jsonl` also contains
supplied labels, pass `--video-dataset draft` alongside `--video-dataset reviewed`.
The cached export checks row and image fingerprints, avoids repeating recognition
and leaves undecided rows in the original draft. You can also rerun the original
command with `--decisions` and a fresh output directory. Changed evidence or an
unmatched decision prevents publication. The ID binds the evidence to a decision.
It does not authenticate the reviewer.

For resumable batches, send the labelled or reviewed folder to the
[batch coordinator](../dataflow/README.md#desktop-drafts). It preserves the
domain of each action and excludes whole episodes with frozen observations.
Keep the original review directory when upgrading. Recognition changes can
change proposal IDs, so apply saved decisions to their original evidence.

### Input and routing

Supported files include PNG, JPEG, WebP, BMP, MP4, WebM, MOV, MKV, AVI and M4V.
Video codecs and presentation timestamps depend on the OpenCV build. Use a JSONL
manifest directly for labelled batches. Directory input scans media recursively,
ignores JSONL files and skips byte-identical copies.

`--category` accepts `auto` (default) or any category below. A command-line
override wins over a row category and application name. In auto mode, the
router checks window titles, file dialogs, an application named in the task,
toolbar text, file names and layout. A quoted button name alone does not
identify the application. Changes to the video header or task trigger a new
classification. Check `category_source` for `fallback` versus observed cues.

| Scene | Examples | Visual evidence used for proposals |
|---|---|---|
| `os` | File management, settings | Icon selection, menus and controls |
| `browser` | Browsers and web pages | Page highlights, verified viewport displacement |
| `office` | Spreadsheets, documents, slides | Cell outlines, controls and scrolling |
| `drawing` | Painting and pen recordings | Persistent canvas changes, fitted ink paths, moving-border rejection |
| `daily` | Chat, general use, unidentified windows | Control changes and verified scrolling |

One image supports **grounding**. The importer prefers a uniquely identified
text target over the pointer. It can use row labels to disambiguate repeated
buttons and locate a nearby checkbox. It also checks for status messages that
suggest an action has already happened. A light or dark arrow or a hand cursor
can suggest a location. Right click, double click and hover proposals require
explicit wording. With no task,
a uniquely named control can generate a proposed grounding question. Unknown
targets stay editable without an action. A pointer can give away the answer.
Separate `visible_pointer` and `pointer_and_change` using `meta.operator` when
evaluating grounding without cursor cues. A hover, text edit, drag, right click
or double click can resemble a click. Check the action type in review.

Unlabelled video defaults to `--fps 5`. Each window uses an observation,
a change and a persistence check. Static windows, competing changes and
unverified movement are counted separately. A window is not an input event.
The importer makes single-action drafts and never infers typed text or hotkeys
from changed pixels. Use event labels for exact input semantics.

If there is no log, optionally keep a limited number of unresolved changes
per recording for a human to label. The default is zero.

```shell
python -m training.video_pipeline --input session.mp4 --review-missed 12 --out manual
```

This adds up to 12 distinct earlier observations in recording order.
The limit applies only to extra manual labels. Existing proposals keep their
normal review path. A persistent component must meet the same minimum area
and dimensions as a visible control. Drawing windows, motion-only failures
and static windows stay out of this queue. The report counts these extra
windows in `counts.unresolved_windows` and blank actions in
`review_actions.needs_label`. For these records `meta.timestamp_source` is
`visual_window`. The first changed frame marks the end of an observation
interval. It does not establish an exact event time.

Open `manual/review.html`. Choose a point action and click the observation,
enter confirmed text with **Type text**, or enter a single key or chord
with **Key or shortcut**. Check the JSON before choosing **Add label**.
You can reject the example or leave it pending. An empty action
cannot be approved. Export decisions and reuse the original `review.jsonl`
as described above. These manual video labels remain single actions.

### Descriptions and speech

Each stage is optional. Use a new private output directory for each command.
The first command below needs only a video. The second uses timed actions.

```bash
python -m training.video_pipeline --input screen.mp4 --review-missed 12 --describe zh --out visual
python -m training.video_pipeline --input screen.mp4 --events events.jsonl --label-space pixel --describe zh --out labelled
```

`--describe zh` or `--describe en` adds `descriptions.jsonl` alongside
unchanged v2 and review rows. Join by `id`. Each description records its
source, step, observation and event times where available, and the original
image and row digests. Review suggestions also appear in `review.html`.
When exporting decisions, pass `--describe` again to describe the corrected
actions. Never reuse speech for an old proposal without rechecking the text.

- The default rules use the structured verb, direction and key chord.
  For points, use an explicit control role in the supplied label or a
  coarse screen region. Ordinary typed content and single character keys
  are omitted. Use `--include-typed-text` only on redacted inputs.
  This masks the description only. The task, screenshots, action target
  and history can still contain private text.
- For local visual classification, install `python -m pip install -e ".[dev,qwen-stream]"`
  with a compatible PyTorch build. Add `--vlm-model /models/Qwen3-VL-2B-Instruct`
  and optionally `--device cuda:0`. Use a trusted local
  [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) or
  [Qwen2.5-VL](https://huggingface.co/docs/transformers/en/model_doc/qwen2_5_vl)
  Transformers directory with safetensors. There is no automatic download.
  The model sees a marked copy of the current image and selects a control
  role. An unrecognized answer falls back to the screen region and increments
  `target_fallback`. A model load or inference error stops that run.
- For an unresolved review window the model may categorize the change
  using later verification frames. This cannot supply an action, task or
  utterance. An unknown change stays blank. Check any model proposals
  manually, particularly links, small buttons, tabs and dense lists.

#### Plan and render

```bash
python -m training.video_pipeline.speech --input visual --proposals --out listen-plan
python -m training.video_pipeline.speech --input labelled --out narration-plan
python -m training.video_pipeline.speech --input labelled --field instruction --out instruction-plan
```

Without a renderer these commands create a local text plan.
`--proposals` selects only pending suggestions with an action. It writes
`proposal`, never a target or an instruction clip. When no action is
available, label the relevant windows in the private review page first.
For mixed singles and triples, add `--dataset preview-ordered` from the
[batch coordinator](../dataflow/README.md#optional-speech-after-mixing)
to both planning and rendering. Keep the source folder and intermediate
evidence intact. The exporter checks member order, actions, task, history,
timing and images before rendering.

Open the resulting `listen.html` in a browser. Compare the original
observation, step descriptions and any rendered clips. A ring marks the
first target for pointer actions, leaving the source PNG unchanged. In description
mode, edit individual phrases and choose **Export edits**. For a triple,
review the original individual observations before changing the text.
Apply the edits when preparing a new plan and when rendering it.

```bash
python -m training.video_pipeline.speech --input labelled --edits description-edits.jsonl --out corrected-plan
```

Each edit is tied to one original step, image and description. Unknown,
stale or duplicate edits stop the export. Rewording generates a new speech
request ID. It cannot edit an instruction, change an action or approve data.
Keep the original descriptions file intact.

Choose the text according to the experiment.

| Field | Spoken content | File reference in a rendered sample |
| --- | --- | --- |
| `description` (default) | The operation, such as “Click the search box.” | `narration_audio` for checking the target. Keep it out of the policy prompt. |
| `instruction` | The original task, such as “Find my notes.” | `audio` for a spoken-input experiment. Omit task text from the audio prompt. |

Inspect `speech-requests.jsonl` before synthesis. Each distinct text,
language and field combination gets one stable filename. For a file-based
workflow, render each approved line with Sound using an authorized voice
and save the corresponding PCM16 WAV under that filename. Keep different
voices in separate directories. Only send approved text to an external
service. To import the results, repeat the same options with `--wav-dir`.

```bash
python -m training.video_pipeline.speech --input labelled --wav-dir rendered --out narrated
```

For an explicitly selected local speech server, use its model and voice
identifiers instead of a WAV directory.

```bash
python -m training.video_pipeline.speech --input labelled --out narrated-local --tts-url http://127.0.0.1:8809/v1/audio/speech --tts-model MODEL --voice VOICE
```

The optional HTTP client posts only `model`, `voice`, `input` and
`response_format="wav"` to a literal loopback address. It ignores proxies,
rejects redirects and requires a 200 response. Verify the server's own
data handling before use. No service starts automatically. Either method
accepts non-silent mono or stereo PCM16 WAVs, 8–96 kHz, 0.08–60 seconds,
up to 16 MiB. It stores mono 16 kHz PCM16, duration and SHA-256. A missing
clip or failed render leaves no published directory. Listen to the output
to check the spoken words. A matching filename and valid WAV cannot
establish transcript accuracy.

`samples.jsonl` is a **private pending preview**. Each labelled row includes
the original task, decision-time images, v2 target and ordered descriptions.
Synthesis produces independent clips. Clip duration is separate from video
time. These commands do not transcribe the recording, clone voices, change
the trainer or add any new data to the formal release. Omit `--describe`
and skip speech export to keep the existing pipeline.

### Supplying actions

`--events` takes one JSON object per line for a single media file. Video
timestamps are strictly increasing seconds on the decoded video clock.
Supply a task per row or use `--instruction` for the file. A video event uses
the latest strictly earlier frame, at most 500 ms old. Missing observations,
overlapping events without an intervening frame and out-of-range times are
rejected. Native timestamp alignment is independent of `--fps`.

```jsonl
{"timestamp_s":1.25,"application":"Firefox","instruction":"Find a report","coord_space":"pixel","screen_size":[1920,1080],"action":{"type":"click","x":960,"y":540}}
{"timestamp_s":1.65,"application":"Firefox","instruction":"Find a report","action":{"type":"type","text":"report"}}
```

For multiple screenshots, pass `--input labels.jsonl`. Image paths are relative
to the manifest directory. Omit the action for an instruction-only screenshot.
Use `episode_id` or `task_id` plus `step` for ordered observations. Contiguous
steps retain up to eight earlier actions. A task change, terminal action, gap
or exclusion breaks history. Explicit pending, rejected, non-corpus and failed
labels stay excluded.

```jsonl
{"image":"files.png","category":"os","instruction":"Open Downloads","coord_space":"norm1000","action":{"type":"double_click","x":120,"y":340}}
{"image_path":"sheet.png","category":"office","instruction":"Select the total","box_coordinates":[400,180,101,41]}
{"image":"orders.png","task_id":"orders","step":1,"platform":"Firefox","task":"Find an order","target_kind":"single","target":{"action":{"type":"click","x":220,"y":80},"coord_space":"pixel"}}
```

The importer also reads a single action nested under `target.action`.
Supply just one action representation. Encoded targets must round-trip.
For these rows, only the five desktop scenes have category priority.
Other source categories leave routing to the application, platform and
available scene cues. For a manifest with known, uniform units, pass
`--label-space pixel` or `--label-space norm1000`. A conflicting declaration
rejects that row. A positioned action without declared units appears under
`missing_coord_space`. Never infer units from the range of the coordinates.

```shell
python -m training.video_pipeline --input training/data/videocua_sample/train.jsonl --label-space pixel --device cpu --ocr off --out ../videocua-draft
```

The example manifest includes overlapping targets. The importer counts
`target_kind: chunk` rows under `counts.skipped_prebuilt_chunks` and reads
the individual steps once. For ordered labels, the [batch coordinator](../dataflow/README.md#desktop-drafts)
can rebuild non-overlapping triples with `--domain auto --kind auto`.
Use the specialist import for a source consisting only of validated chunks.

Positioned actions require `pixel` or `norm1000` units. Coordinates are relative
to the full image. The box form uses pixel `[left, top, width, height]` and a
click at the center. Point, path and box coordinates outside the image fail.
The [OSWorld action space](https://github.com/xlang-ai/OSWorld/blob/main/desktop_env/actions.py)
also works for self-contained structured events. For an
[OSWorld trajectory](https://github.com/xlang-ai/OSWorld/blob/main/lib_run_single.py),
pass `traj.jsonl` with `initial_state` and `instruction` followed by numbered
steps. Each recorded screenshot belongs to the next observation. Trajectories
always require review. Supported operations include explicit point clicks,
movement, typing, keys, hotkeys and one-axis wheel steps. Positive vertical
wheel steps in [OSWorld](https://github.com/xlang-ai/OSWorld/blob/main/desktop_env/controllers/python.py)
map to negative v3 steps. Implicit cursor positions, stateful drags and code
strings are rejected. No command in a log is executed.

### Hardware and output

- `--device auto` uses PyTorch CUDA when available for video change masks,
  otherwise OpenCV on CPU. Select `--device cpu` or `--device cuda:0` explicitly.
  Decoding, geometry and serialization stay on CPU. Logged actions and stills
  need no change masks. Check `change_device` and `ocr_device` in the report.
  Overlapping video windows reuse decoded frames and GPU transfers. A bounded
  queue writes PNGs and checks for errors before publishing the output folder.
- `--ocr auto` uses the optional `rapidocr-onnxruntime` package when installed.
  `--ocr rapidocr` requires it and `--ocr off` disables OCR. Install the optional
  package in an isolated environment. No inference service or model download
  is used at runtime. This importer requires no standalone FFmpeg binary.
  For GPU OCR, use a compatible `onnxruntime-gpu` environment with a working
  CUDA provider. RapidOCR 1.x targets device zero. Assign one visible GPU per
  worker with `CUDA_VISIBLE_DEVICES` and a separate output directory. Explicit
  `cuda:N` with N above zero uses GPU N for masks and CPU for OCR.
  The importer caches OCR for up to 32 identical screenshot inputs per run.
  Each new instruction still gets its own proposal and review.
- `train.jsonl` and `images/` contain supplied or individually reviewed drafts.
  `eval.jsonl` is empty. Keep the external holdout, source permissions, quality
  review and release checks. This command issues no release manifest, success
  labels or proxy confidence. The mixer can build chunks from adjacent logged
  actions in the same task under its existing temporal checks.
- `review.jsonl`, `review/` and `review.html` contain private pending evidence.
  Only observations enter training. Decisions use `id` and `decision`
  (`approve`, `reject` or `correct`). Corrections require an action with units
  or a pixel box. Every approved sample needs an instruction and an action.
- `rejections.jsonl` records rejected inputs. `skipped.jsonl` gives the timestamps
  and reasons for skipped video windows. `report.json` separates file counts,
  sampled windows, skipped windows, category sources, operators, pending examples
  and exported actions. `review_actions` separates suggested actions from
  `needs_label`. `review_decisions` counts `approve`, `correct`, `added_label`
  and `reject` by operator. `added_label` records a correction to a row that
  had no proposal. A decision can still fail subsequent validation. No proposal
  count measures real desktop success.

The output preserves the existing `actions.v3` schema, `norm1000` point grid,
compact text and action tokens. A 1920×1080 click at (960, 540) becomes
`{"type":"click","x":500,"y":500}` in `target.action`. The scene remains in
`meta.category` across mixing. Existing training domains remain unchanged.

## Specialist video pipeline (v0.3)

Converts **raw screen-recording videos** and **real timestamped input logs** into
a **temporal image + action dataset** whose labels conform to the current
OpenSkydive protocol:

- model output: `openskydive.model_output.v2`
- canonical action schema: `openskydive.actions.v3`
- coordinates: canonical `norm1000` integers `0..1000` inclusive
- text labels: v2 **compact** DSL (`box`, `line`, `circle`, `polyline`, `pen`, `eraser`, `ink_down`, `append`, `ink_up`, …)
- response-level optional `confidence` scalar `0..100` — one per single action or
  per chunk, serialized once as `conf=NN.N` at the end of the final compact line

The pilot implements the **`drawing` adapter** for painting/annotation/vector
screencasts. Two real videos are exercised end-to-end:

1. **Artist painting** — CC-BY-4.0 Krita tutorial (440 s, 1920×1080): VLM second-pass
   cleaning, 1080p observation export, incremental `pen` strokes, direction,
   confidence, 3-action MTP chunks, low-level `ink_down → append → ink_up` chunks.
2. **Vector shapes / screen annotation** — Archive.org Google Drawings tutorial
   (143 s, 854×480): real `box`, `line`, `circle` (filled oval + rectangle outline)
   and `pen` labels verified on the contact sheet.

v0.3 adds quality-first corpus tooling:

- **Generic quality audit + dependency-aware pruning** (`quality.py`):
  burned-in caption/title boxes, corner text overlays, large tutorial graphics
  (e.g. stylus/arrow), canvas zoom/pan via feature-tracked affine motion inside
  the canvas rect, canvas-rect changes, UI-panel changes outside the canvas,
  ambiguous video-heuristic erasers, unobserved stroke/line direction, and low
  confidence. Each single is checked on observation/action/next frames; flagged
  singles, records sharing their observation (image/prev_image), history
  dependants, and every dependent chunk are removed with per-record reasons in
  `quality/removals.jsonl`.
- **Log-driven `--domain game` adapter** (`game.py`): labels come only from real
  timestamped input logs (VideoCUA `action_log.json`, OpenSkydive `cap_events.json`,
  or generic JSONL). It never infers keys from pixels; strict `obs_before_action`
  frame alignment, norm1000 bounds checks, causal 3-action chunks, sliding history
  and single response-level confidence.
- **Corpus finalization / isolation** (`corpus.py`): license whitelist + evidence,
  native-1920×1080 gate, raw/pending_review/qualified layout, split by source/episode
  or contiguous idle gap ≥ 3 s, zero cross-split image/prev hash, task-text and id
  overlap (repeated instructions invalidate the split/holdout; overlapping eval
  rows are dropped with reasons).
- **Google Drawings tutorial is quarantined** (license not declared, 854×480,
  menu/crop UI mislabeled as strokes): local debugging only, never copied into
  the formal corpus.

See [SOURCES.md](SOURCES.md) for the raw source catalog and license evidence.

## Pipeline

```
raw video (+ provenance.json)
   │
   ├─[1] ingest       (CPU)   ffprobe, sha256, gates, provenance; native resolution up to
   │                          --max-width (1080p stays 1920×1080 for exported obs frames)
   ├─[2] classify     (GPU)   CLIP zero-shot frame domain @2 fps (drawing/facecam/slide/
   │                          finished_art/dialog) → analysis/classify.jsonl
   ├─[3] vlm_verify   (GPU)   local Qwen2.5-VL-7B-Instruct (4-bit NF4) @0.5 fps:
   │                          VIEW=<single_canvas|dialog_open|artwork_only|other>; GRID=<yes|no>
   │                          non-usable samples become hard blocks over the CLIP timeline
   │                          → analysis/vlm_frames.jsonl + analysis/timeline.jsonl
   ├─[4] segments     (CPU)   3-sample smoothing, gap merge, min duration; hard blocks are
   │                          never absorbed → analysis/segments.json
   ├─[5] roi          (CPU)   motion-heat canvas bbox + per-frame canvas rectangle
   │                          (modal dark UI-gray → largest compact non-bg component)
   ├─[6] extract      (CPU)   stream @5 fps: frame/motion gates → temporal-persistence mask
   │                          (raw mask keeps 1–2 px lines) → connected components →
   │                          skeleton path oriented by next-frame growth / prev stroke end /
   │                          deterministic start → primitive fit → eraser colour check →
   │                          style + confidence → actions/actions.jsonl + images/*.jpg
   ├─[7] tag          (GPU)   VLM per-segment instruction + tags (CLIP tags fallback)
   │                          → analysis/vlm_instructions.jsonl
   ├─[8] dataset      (CPU)   one primary action per observation frame; sessions/tasks;
   │                          sliding history; causally gated 3-action MTP chunks;
   │                          low-level streaming-ink chunks; response confidence;
   │                          chronological tail eval split → train.jsonl / eval.jsonl / meta.json
   ├─[9] validate     (CPU)   actions.v3 + compact round-trip + confidence + media checks
   ├─[10] quality     (CPU)   generic overlay/global-motion/UI/rect/eraser/direction/
   │                          confidence audit on obs/act/next frames + dependency-aware
   │                          pruning (singles, shared observation, history, chunks;
   │                          per-record reasons → quality/removals.jsonl)
   └─[11] preview     (CPU)   preview/contact.jpg + 1 fps annotated preview/preview.mp4
```

`--domain game` routes to the log-driven adapter (`game.py`) before ingest/classify;
it requires `--game-log` and never guesses input from video pixels. Corpus-level
isolation and the manifest builder live in `corpus.py` and
`_scratch/video_pipeline/build_corpus_v2.py`.

### CPU rules (cleaning & extraction)

| Rule | Why |
| --- | --- |
| decode resample (`fps=5`) + uniform scale, aspect preserved within 1% | protocol frame contract; bounded CPU/GPU cost |
| native 1920×1080 export for 1080p sources | observation images stay 1080p; pixel thresholds scale by `frame_width / 1280` |
| Laplacian variance / luminance std gates | drop blurred, black, fade frames |
| changed-fraction gates (`min_change_frac` / `max_change_frac`) | drop static frames and scene cuts (vector videos can raise `--max-change-frac` for large shape fills) |
| phase-correlation shift gate (`max_shift_px`) | drop canvas pan/zoom frames (global motion, not drawing) |
| **temporal persistence** (`cur≠prev` AND still `≠prev` for next 2 frames) | rejects moving brush cursor, tooltips, transient highlights; keeps painted pixels |
| raw persistence mask (no 3×3 opening) + component area gate | keeps thin 1–2 px annotation lines that an opening would erase |
| tiny-component burst gate (`overlay_max_tiny_components`) | burned-in captions/subtitles create dozens of letter-sized components at once → skip interval |
| minimum colour delta (`min_color_delta`) | rejects codec re-encoding / gradient-banding noise |
| **per-frame canvas rectangle** (`detect_canvas_rect`) | Start with the largest compact component against the dark editor background. Recover clipped edges across continuous muted artwork when a plain gutter and matching perpendicular boundaries support the extension. |
| **stroke and canvas boundary** (quality audit) | quarantine paths predominantly outside the observed document or following a moving edge. Keep borderline endpoints for review. See the [V2 data and release checks](../../docs/OMNI_V2_TRAINING_PLAN.md#22-mtp-target-format-and-chunk-loss). |
| **one primary action per observation frame** (`max_actions_per_frame=1`; dataset layer also dedupes per `obs_frame_index`) | guarantees no 1-to-many same-image single-step label conflicts |
| connected-component area / bbox caps, top-K per interval | suppress specks and noise bursts |
| skeleton → oriented simplified polyline (≤ `max_points`) | start→end direction: endpoint nearer next-interval paint growth is the end; else nearer previous stroke end; else deterministic lexicographic start (never set-iteration order) |
| strict primitive fit | `line` = thin straight open stroke; `box` = thin axis-aligned hollow quad outline; `circle` = thin/thick hollow ring; `ink` `pen` otherwise |
| relaxed filled primitives on an opened mask (vector runs; disabled for painting via `--no-filled-shapes`) | filled rectangles/ovals in vector editors can appear while a colour palette closes or with selection handles attached: after a scale-adaptive opening, a 3-side straight-edge test yields filled `box`, and disk-fill ≈ 1 with bbox-fill ≈ π/4 yields filled `circle` (both carry `fill=#rrggbb`). `--color-core-shapes` first restricts the component to its dominant new colour (drops palette/selection chrome) |
| **eraser heuristic** | early *uniform* blank-canvas palette (k-means; disabled if the first usable canvas is not flat) + changed pixels returning toward that background colour (`d_new ≤ tolerance`, clearly closer than `d_old`, margin ≥ `eraser_min_margin`) → `ink` `eraser` (no colour field per protocol) |

### GPU model stages

- **Stage 1 — CLIP frame-domain pre-filter** (`openai/clip-vit-base-patch16`, prompt
  ensembling per class, batched CUDA): coarse timeline at `--classify-fps` (2 fps).
- **Stage 2 — local VLM verification + instruction generation**:
  `Qwen/Qwen2.5-VL-7B-Instruct` loaded 4-bit NF4 (`bitsandbytes`) on CUDA. At
  `--vlm-fps` (0.5 fps = every 2 s) it answers a deterministic one-line prompt:
  `VIEW=<single_canvas|dialog_open|artwork_only|other>; GRID=<yes|no>`. Non-usable
  samples become **hard blocks** on the nearest CLIP rows (they are never merged
  or absorbed by smoothing) and gate extraction; usable samples can also rescue a
  CLIP non-drawing label. After extraction it writes a per-segment instruction +
  up to 3 tags as JSON, used as the task text.
- `--model none --vlm none` runs the CPU-only rule path (useful for shape videos
  and unit/integration tests).

## Compact labels

Every label is a compact line accepted by the reference v2 parser and
round-trips to canonical `openskydive.actions.v3`:

```text
box 238 228 448 445 fill=#b7e0a9
box 263 246 331 541 color=#fcfcfc width=2
line 489 315 409 315 color=#ecf7f9 width=1
circle 397 518 152 fill=#d0e4f2
circle 412 508 110 color=#fffeff width=16
pen color=#97b3a9 width=5 643,656 629,631 625,626 622,624 618,619 617,612
eraser width=64 167,289 185,283 195,335 218,359 327,422
ink_down 346 241 tool=pen color=#5b708b width=60
append 372,252 394,240 421,243 445,260 470,275
ink_up 629 350
```

- Filled vector primitives use `fill=#rrggbb` (no stroke width); hollow shapes
  and freehand strokes use `color=` + `width=`; `eraser` never carries `color`.
- **Response-level confidence**: a single scalar in `0..100` computed from
  geometric fit (35%), local colour contrast vs previous frame (35%) and frame
  model confidence (30%). A single record appends ` conf=NN.N` to its only line;
  a chunk appends it once to the **final** line only. JSON targets carry the same
  scalar as `target.confidence` (not per action/token).
- **Low-level streaming ink**: a pen stroke with ≥3 points also yields a
  3-action chunk `ink_down p0 tool=pen color=.. width=..` → `append p1..p{n-2}`
  → `ink_up p{n-1}` (validated through `parse_compact_plans_v2`). The atomic
  `pen ...` single record is kept alongside (different representation; both
  describe the same stroke from the same initial observation).

## Dataset record schema

`train.jsonl` / `eval.jsonl`, one JSON object per line:

```json
{
  "id": "krita_workflow-19fd7e07-t005-s0001",
  "task_id": "krita_workflow-19fd7e07-t005",
  "episode_id": "krita_workflow-19fd7e07",
  "split": "train",
  "domain": "drawing",
  "category": "drawing",
  "platform": "Krita",
  "lang": "en",
  "modality": "text",
  "task": "Continue adding details to the landscape.",
  "instruction": "Continue adding details to the landscape.",
  "image": "images/krita_workflow-19fd7e07_obs_000482.jpg",
  "audio": null,
  "history": [
    "pen color=#97b3a9 width=5 643,656 629,631 625,626",
    "pen color=#b6c2be width=6 420,764 422,768 425,768"
  ],
  "target_kind": "single",
  "coord_space": "norm1000",
  "target": {
    "thought": "",
    "message": "",
    "action": {"type": "ink", "tool": "pen", "points": [[552, 643], [554, 640]], "color": "#f7fbfd", "width": 6},
    "compact": "pen color=#f7fbfd width=6 552,643 554,640 conf=83.4",
    "confidence": 83.4,
    "coord_space": "norm1000"
  },
  "target_structured": {"instruction": "...", "action": {"...": "..."}, "compact": "...", "confidence": 83.4, "thought": ""},
  "step": 1,
  "screen_size": [1920, 1080],
  "prev_image": "images/krita_workflow-19fd7e07_obs_000481.jpg",
  "segment_id": "seg001",
  "segment_tags": ["drawing", "landscape", "digital art"],
  "meta": {
    "source_video": "krita_workflow",
    "source_url": "https://archive.org/details/...",
    "license": "CC-BY-4.0",
    "timestamp_s": 96.4,
    "obs_timestamp_s": 96.2,
    "frame_index": 482,
    "obs_frame_index": 481,
    "shape_kind": "stroke",
    "tool": "pen",
    "filled": false,
    "direction_source": "growth",
    "fit_score": 0.74,
    "color_delta": 37.5,
    "confidence": 83.4,
    "pixel": {"kind": "stroke", "area": 1200, "thickness": 6.1, "points": [[706, 463], ...]},
    "clip_label": "drawing",
    "clip_conf": 0.99,
    "compact": "pen color=#f7fbfd width=6 552,643 554,640",
    "segment_id": "seg001"
  }
}
```

Guarantees enforced by `dataset.py` + `validate_dataset()`:

- **Unique observation progression**: one single record per `obs_frame_index`;
  `prev_image` is the previous step's observation image and is **never equal to
  `image`**; `(image, task, history)` is unique among single records.
- **Sliding history**: `history` holds up to `--history-len` (default 3) previous
  executed compact action texts within the same task, oldest → newest.
- **Chunk kinds** (`chunk_len=3`, `target_kind="chunk"`):
  - `chunk_kind="next_actions"` — cross-frame MTP chunks. Adjacent actions must
    satisfy `Δt ≤ chunk_max_dt_s` (0.8 s), observation frame gap
    `≤ chunk_max_frame_gap` (2) and centroid shift `≤ chunk_max_shift_frac`
    (0.45 of frame diagonal); runs break on any violation. `target.actions[3]`,
    `target.compact` = 3 newline-joined compact lines, chunk confidence = min of
    member confidences.
  - `chunk_kind="low_level_ink"` — `ink_down → append → ink_up` from one long pen
    stroke; shares the single record's observation, `history` and confidence
    (`meta.source_single_id` links them).
- `coord_space: "norm1000"` is understood by `training/check_dataset.py`
  (validates via `validate_v3_action`, confidence range 0..100, instead of legacy
  pixel bounds).

## Usage

Environment (training venv used for the pilot):
`torch` (CUDA) + `transformers` + `bitsandbytes` + `opencv-python-headless` +
`scikit-image` + `numpy` + `pillow`, and `ffmpeg`/`ffprobe` on PATH. CLIP and the
VLM are loaded with `local_files_only=True`; pre-cache the models (we used cached
`openai/clip-vit-base-patch16` and `Qwen/Qwen2.5-VL-7B-Instruct`) or pass
`--model none --vlm none` for the CPU-only path.

Artist video (VLM cleaning + instructions, 1080p obs, conf, chunks):

```bash
python -m training.video_pipeline.run \
  --video raw/krita_workflow/krita_workflow.mp4 \
  --provenance raw/krita_workflow/provenance.json \
  --out out/krita_workflow \
  --domain drawing --platform Krita \
  --sample-fps 5 --classify-fps 2 --vlm qwen25vl --vlm-fps 0.5 \
  --no-filled-shapes --no-shape-fit --eval-fraction 0.15
```

Vector-shape video (CPU rules, relaxed filled shapes for large vector fills):

```bash
python -m training.video_pipeline.run \
  --video raw/gdrawings_tutorial/gdrawings_tutorial.mp4 \
  --provenance raw/gdrawings_tutorial/provenance.json \
  --out out/gdrawings_tutorial \
  --domain drawing --platform "Google Drawings" \
  --sample-fps 5 --model none --vlm none \
  --min-shape-size 60 --max-change-frac 0.25 \
  --max-stroke-area-frac 0.25 --max-stroke-bbox-frac 0.75 \
  --color-core-shapes --no-eraser --eval-fraction 0.15 \
  --instruction "Draw and annotate shapes in Google Drawings: rectangle, oval, lines, and freehand scribbles."
```

Validate:

```bash
python training/check_dataset.py out/krita_workflow out/gdrawings_tutorial
python -m pytest tests/test_video_pipeline.py
```

Outputs per dataset dir: `train.jsonl`, `eval.jsonl`, `meta.json`, `images/`,
`actions/` (`actions.jsonl`, `stats.json`), `analysis/` (`classify.jsonl`,
`vlm_frames.jsonl`, `vlm_instructions.jsonl`, `timeline.jsonl`, `segments.json`,
`roi.json`, `roi_preview.jpg`), `preview/` (`contact.jpg`, `preview.mp4`),
`source.json`, `report.json`, `pipeline.log`.

## Pilot results

See the delivery message / each dataset's `report.json` for exact timings and
counters. In summary (2026-12-22, v0.2):

- **Krita (CC-BY-4.0, 440 s, 1920×1080)** — `out/krita_workflow/`:
  - VLM blocked 86/220 samples (intro montage, chapter/file/thumbnail dialogs,
    color popup) → 24 hard-block segments; VLM never rescues non-keep CLIP
    labels, so the first emitted action is at **t=50.4 s** (no intro/dialog
    actions) and **0** actions fall within 0.5 s of a blocked VLM sample.
  - 465 actions: 450 `pen` + 15 `eraser` (uniform blank-canvas palette `[192]`
    captured before motion gates; stricter tolerance 12 / margin 30), 458
    single-step records + 557 chunks = **1,015 records** (866 train / 149 eval,
    12 tasks): 119 `next_actions` (max Δt 0.8 s, max frame gap 2) + 438
    `low_level_ink` (`ink_down → append → ink_up`). All 458 observation images
    are **1920×1080** (105 MB); 458 unique images = 458 unique single inputs;
    `prev_image != image`; history lengths 0–3; confidence 53.9–98.2;
    `validate_dataset` 0 errors; `check_dataset.py` valid.
  - Shape fitting is disabled for this artist run (`--no-shape-fit
    --no-filled-shapes`): thin straight brush strokes otherwise fit `line` and
    thumbnail/frame patches can fit `box`; geometry labels belong to the vector
    dataset below.
- **Google Drawings tutorial (Archive.org, 143 s, 854×480)** — **QUARANTINED
  (v0.3)**: license undeclared, not native 1080p, menus/crop UI labeled as
  strokes; local debugging only, forbidden from corpus_v2. Historical pilot notes:
  `out/gdrawings_tutorial/`:
  - 235 actions: 208 `stroke`/`pen`, **14 `line`**, **12 `box`**, **1 `circle`**;
    **492 records** (405 train / 87 eval, 3 tasks) = 235 singles + 257 chunks
    (53 `next_actions` + 204 `low_level_ink`); confidence 63.0–98.2;
    `validate_dataset` and `check_dataset.py` valid.
  - Visual check (`preview/shape_labels_verified.jpg`, post-event frames):
    `box 238 228 448 445 fill=#b7e0a9` = filled light-green rectangle;
    filled/hollow boxes during rectangle resize/recolor; `line 489 315 409 315`
    = line-tool segment on the small rectangle; `circle 397 516 148 fill=#d0e4f2`
    = filled light-blue oval; `pen` = freehand scribble. (Overlays are a few px
    loose where a color palette overlapped the fill event.)
  - The upload has no explicit license tag — internal pilot only until
    permission is confirmed ([SOURCES.md](SOURCES.md)).
- **Inkscape Logo 01 (CC-BY-SA-4.0, 275 s)**, inspected with the rules path: real
  hand-drawn red circular annotations and the roundel circle are emitted as
  `circle` plus many `pen` strokes (open-licensed vector fallback).

### Known limitations (v0.3)

- **VLM prompt is painting/vector oriented and has false blocks**: it catches the
  Krita intro montage, chapter/file dialogs and color-popup frames, but also
  marks some normal painting frames as `dialog_open` (about 39% of 2 s samples on
  the Krita pilot), reducing recovered actions; PDF-annotator UIs (Okular) and
  Inkscape chrome are over-blocked entirely. A per-domain VLM prompt profile +
  confirmation pass is the next step. VLM never rescues non-keep CLIP labels, so
  finished-artwork intros cannot leak back in.
- **Filled shape rules are vector-specific**: painting runs must pass
  `--no-filled-shapes`; otherwise dark caption bars / rectangular brush patches
  look like filled `box` labels. The relaxed fill fit on Google Drawings is
  visually approximate when a color palette overlaps the shape (bbox/circle may
  be a few pixels off; see `preview/shape_labels_verified.jpg`).
- **Burned-in captions**: the tiny-component and canvas-rect rules plus VLM
  dialog blocks remove most, but large styled tutorial text can still slip
  through in a few frames.
- **Eraser ambiguity**: the colour-return heuristic is disabled unless the first
  usable canvas is flat; visually, painting in the exact background colour or
  vector shape moves returning space to white are indistinguishable from
  erasing without tool-state/model evidence. On painting videos with a painted
  first frame it correctly stays disabled.
- **Undo/erase** other than the heuristic are emitted as `pen`; undoing looks
  like a colour-changing stroke.
- In `report.json`, divide `extract.intervals_with_competing_candidates`
  by `extract.intervals_with_candidates` to measure intervals with multiple
  fitted components before the per-frame action limit. A zero denominator
  means no candidates. For each candidate, `meta.interval_candidates` gives
  the number of fits and `meta.candidate_area_share` gives its fraction of
  their total component area. These metrics cannot establish the number of
  real pen gestures, explain all pixel changes or confer approval.
- For quality retention, compare `quality.prune.kept_singles` with
  `quality.prune.input_singles`. The counts in `removed_singles_by_layer`
  separate direct flags from dependencies and structural issues. Reason
  counts can overlap. Chunks are derived records. A null `quality` means
  the audit was disabled. Compute human rejection rates separately using
  unique reviewed action IDs from the same batch, keeping pending cases
  separate from completed decisions.
- Sampling at 5 fps emits incremental stroke slices; a single drag is several
  consecutive actions rather than one mouse-down→up stroke (except the
  low-level chunk representation).
- The Google Drawings upload lacks a declared license; it stays quarantined and
  is never included in corpus_v2. The CC0 1920×1080 Inkscape candidate is used
  for vector-annotation candidates instead; if clean geometric yield is
  insufficient it stays pending_review and the gap is reported.
- **Game domain**: `--domain game` is implemented and verified on real
  timestamped logs (VideoCUA MIT task logs, local 2048 capture log), but there
  is no local real **game** trajectory with both native 1920×1080 video and a
  timestamped input log; such candidates stay pending_review rather than
  being mislabeled as qualified.
- **Video-only eraser/direction**: heuristic erasers and lexicographic stroke
  directions from video are dropped by default (`drop_ambiguous_eraser`,
  `drop_unobserved_direction`); boxes/circles are coordinate-normalized and not
  dropped for direction.
- **Quality audit is rule-based**: thresholds (`--audit-fps`, `--audit-width`,
  `audit_max_scale_dev`, `audit_max_shift_px`, `audit_max_ui_change_frac`,
  `audit_rect_min_iou`, `audit_min_confidence`) may need calibration per source;
  every removal is logged and contact sheets (`contact.jpg`,
  `contact_removed.jpg`) are written for visual review.

## Code map

| File | Role |
| --- | --- |
| `run.py` | CLI orchestrator, stages, VLM lifecycle, report/log writer |
| `config.py` | `PipelineConfig` and defaults |
| `video_io.py` | ffprobe (webm-safe fps) + streaming ffmpeg frame decode |
| `ingest.py` | raw-video validation, hash, provenance |
| `model_stage.py` | CLIP frame-domain classification, smoothing/segments (hard blocks), CLIP tags |
| `vlm_stage.py` | local Qwen2.5-VL-7B 4-bit verifier, VIEW/GRID + instruction parsing, timeline merge |
| `clean.py` | frame metrics, phase shift, per-frame canvas rect, canvas ROI, background palette, eraser colour heuristic |
| `shapes.py` | oriented skeleton tracing, primitive fitting (strict + relaxed filled), scaling |
| `extract.py` | streaming persistence-mask extraction, direction hints, eraser, confidence |
| `labels.py` | norm1000 conversion, v3 action builder (pen/eraser/filled), compact + conf + chunk round-trip |
| `dataset.py` | per-obs dedupe, history, causal chunks, low-level ink chunks, validation |
| `preview.py` | contact sheet and 1 fps annotated preview video |
| `quality.py` | generic overlay/motion/UI/eraser/direction audit + dependency-aware pruning + pruned writer |
| `game.py` | log-driven `--domain game` adapter (VideoCUA / OpenSkydive cap / JSONL), obs-before-action alignment |
| `corpus.py` | license whitelist, isolated splits, task-text disambiguation, zero-overlap isolation checks, stats |
| `tests/test_video_pipeline.py` | rules, direction, shapes, eraser, VLM parsing/merge, dataset invariants |
| `tests/test_video_pipeline_v3.py` | quality detectors/pruning, game log parsing/alignment/chunks, corpus split/isolation |
