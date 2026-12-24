# Multimodal training data pipeline

Use the repository training environment from the repository root. The coordinator uses Pillow and the repository's v2 protocol, mixer, isolation checker and release verifier. Video workers need FFmpeg and FFprobe on PATH. CUDA workers also need a working PyTorch CUDA runtime. Keep all media, evidence, local paths, reviews, generated plans and archives outside the repository.

## Run a batch

1. Copy [example.json](example.json) to a private data directory. Replace the illustrative values with real observations and the complete frozen evaluation list for the training plan. Paths in the initial config are relative to that file. Declare only hardware that is available.
2. Pin the input file hashes. Compare them against the upstream inventory before using the new manifest. Retain the pinned file for retries. A new pin is a new dataset version.
3. Run the plan. Each item is one supervised response with either one action or three causal actions. Use a common episode ID for all dependent rows and the original task identity for strict holdout filtering. Never put downstream observations or outcome text in the prompt.

```shell
python -m training.dataflow pin data/input.json data/pinned.json
python -m training.dataflow run data/pinned.json work preview
```

The first command does no uploading. The second creates an immutable job list and one ZIP per response, then executes authorized local work. A rerun with the same manifest and work directory verifies completed jobs, skips them and needs a fresh preview destination. A changed worker or changed input requires a new run. Keep adequate disk space for the source copies. Pre-segment long videos at independently verified event boundaries. A source video referenced by multiple items is copied into each shard.

Read `work/review.jsonl`, `work/observations/` and `preview/intake.json` first. The preview is diagnostic. It may contain unverified actions, missing confidence and algorithmically generated preference negatives. Never train from a preview. If no rows survive, only the intake report is produced. A failed or partial directory has no release authority.

## Inputs and operators

- Still images accept PNG, JPEG or WebP, a task, actions and optional `prev_image`, `outcome` and WAV. History is a list of previous action strings. A WAV is checked for readable PCM framing and linked by hash and duration. Provide the reviewed transcript or instruction as `task`. The current export trains on images, text and actions. It does not supervise raw speech or perform ASR.
- Video requires an explicit log format, native dimensions, a zero-origin presentation clock and an event offset in seconds. The effective event time is log time plus offset. Select an observation at least one frame before the first event and an outcome after the last event. The worker checks presentation timestamps, decodes both frames, rejects near-blank observations and measures the fraction of pixels changing by more than 16 RGB levels. A visible change alone cannot prove success. CPU and CUDA produce the same change metric. CPU handles decoding, hashing, protocol conversion and mixing.
- `videocua` accepts the original task instruction and action log for verified left clicks, double-clicks, text entry and key presses. MOVE_TO is cursor positioning for this adapter only. Malformed click counts and unsupported actions go to quarantine. `timeline` takes pre-aligned normalized events in this shape, with pixel or norm1000 coordinates as declared in the item.

```json
{"events":[
  {"t":1.5,"action":{"type":"double_click","x":1772,"y":287}},
  {"t":4.2,"action":{"type":"type","text":"Study"}},
  {"t":6.1,"action":{"type":"key","keys":"Enter"}}
]}
```

- Use the [existing video operators](../video_pipeline/README.md) for drawing, geometric annotations, and raw game keyboard and mouse logs. Keep real relative motion, key-down and key-up semantics. Do not invent missing inputs from video. Preserve the operator's provenance and quality reports as review evidence. Import its validated train split and add its held-out split to the frozen list. Start from a pinned base config with an empty items array, the pools and all external frozen sets. Choose single or chunk for each input to avoid incompatible supervision.

```shell
python -m training.video_pipeline.run --domain game --video match.mp4 --game-log events.jsonl --out game
python -m training.dataflow import-video game data/base.json data/with-game.json --domain game_action --source player-session --kind single
python -m training.dataflow run data/with-game.json work-game preview-game
```

## Desktop drafts

For [desktop media](../video_pipeline/README.md#desktop-media), run recognition
once. Use the resulting folder with supplied labels or individually reviewed
actions. A review-only folder has no importable actions. Keep the original
recording, decisions and verification frames private.

Start with a local `data/base.json`. Replace `held-out.jsonl` with the actual
independent evaluation inventory. The desktop importer deliberately leaves its
own `eval.jsonl` empty. Pin the evaluation inventory before importing drafts.

```json
{"version":1,"items":[],"pools":{"local":{"device":"cpu","slots":2}},"frozen":["held-out.jsonl"]}
```

```shell
python -m training.dataflow pin data/base.json data/base-pinned.json
python -m training.dataflow import-video reviewed data/base-pinned.json data/with-desktop.json --domain auto --source desktop-source --kind single
python -m training.dataflow run data/with-desktop.json work preview
```

`--domain auto` keeps the training domain of each single action, its scene,
task, episode, history, timing and operator. New desktop drafts retain digests
of the original base task IDs so the same task with a different screenshot
and wording still matches a holdout. Re-import older drafts from their source
manifests to recover this check. The coordinator reads `train.jsonl` and
the referenced observations in `images/`. Pending proposals stay out of both
import modes. To add another folder, use `data/with-desktop.json`
as the next base and give the new manifest a fresh name in the same directory.

### Review non-overlapping triples

Choose `--kind single` for independent responses. For ordered desktop drafts,
select `--kind auto` on a fresh pinned base. Avoid importing both modes for
the same source.

```shell
python -m training.dataflow import-video labelled data/base-pinned.json data/ordered.json --domain auto --source session --kind auto
python -m training.dataflow run data/ordered.json work-ordered preview-ordered
```

The coordinator reads the original order. Three linked observations from the
same task and application can form one response. Each later step must have a
distinct image, the previous observation and matching action history. A gap,
terminal action, scene change or broken link ends the run. Unmatched steps
remain singles. Four linked steps yield one triple and one single. The import
reports `actions`, `triples`, `singles` and `imported` response counts.

For video, only supplied action logs qualify. Each new observation must fall
strictly between adjacent events. Native frame indices must increase. The time
and distance limits still apply. The sampled-frame gap limit remains in effect
for the visual extraction operators. A specialist `--kind chunk` import needs
the three original `meta.obs_images` for `next_actions`. A `low_level_ink`
response describes one stroke and uses a single observation.

Inspect `work-ordered/review.jsonl` before signing off. The binding covers the
whole response, member IDs and ordered image digests. The worker receives the
first observation and any earlier context. The coordinator checks both later
observations against the holdouts, even on resume. An overlap blocks the
entire episode. Edited evidence requires a new pinned manifest and fresh review.

For a staged build containing `chunk-evidence/`, explicitly include that
directory alongside `images` in the release spec's `allowed_image_roots`.
Keep it local for the independent verifier. The exported training ZIP has
only the referenced current and previous images. `meta.intermediate_sha256`
retains the two hashes for audit. To repeat the audit or remix a staged build,
use the original coordinator directory with its evidence.

Direct mixing of ordered desktop drafts and remixed staging files also
excludes related responses from the same source episode. See
`eval_filter.by_dimension.related_episode` for rows removed due to a match
elsewhere in the episode. A failed conversion or invalid evidence can leave
the remaining rows under `dropped.incomplete_desktop_episode`.

### Optional speech after mixing

Keep the original desktop draft with `descriptions.jsonl`. After mixing,
use the [speech exporter](../video_pipeline/README.md#descriptions-and-speech)
with that draft and the filtered preview from the same source.

```bash
python -m training.video_pipeline.speech --input labelled --dataset preview-ordered --out voice-plan
```

It follows the surviving response IDs and ordered member IDs. Three
descriptions form one utterance for a triple. Only the current and previous
input images are copied. Use `--field instruction` for spoken task inputs.
Review materials are local and absent from worker payloads and release ZIPs.
The exporter rejects unknown members, so use a dedicated desktop preview
for the given draft. Neither a voice plan nor a rendered clip grants training
permission.

### Local pools and reuse

The default pool is `local`. To use both local CPU and CUDA workers, add
`"local_cuda":{"device":"cuda","slots":1}` to `pools` before pinning and pass
`--local-pool local --local-pool local_cuda` to `import-video`. Choose
`--device` separately for recognition. A worker processing a labelled still
does not repeat OCR or infer its action. The coordinator shares locally
computed image metrics and pixel hashes by content digest within a run.
Each new run verifies the files again. The cache retains no decoded screens.

Check `preview/intake.json` for excluded episodes. Both the mixer and the
independent release check detect identical file bytes or identical dimensions
and RGB pixels after applying image orientation, including previous and
intermediate observations. A JPEG decoded and saved as PNG is still the same
observation. Resizing and lossy modifications can evade exact matching. Keep
related recordings in one split even when file names or resolutions change.

## Heterogeneous processing

Each item defaults to local only. The planner picks the smallest assigned input byte count per slot among the explicitly allowed compatible pools. A CUDA requirement is strict. Local CPU and CUDA pools execute concurrently. A remote pool does not authorize a transfer. The coordinator does not provision instances, spend credits, manage account credentials, send source data, or keep cloud sessions alive.

For an independently approved remote job add the pool (instabox, kaggle or colab) with device and slots, set the item's allow list and add `remote_review[pool]` to the pinned item. The entry must contain `approved: true`, reviewer, a separate evidence object with path and sha256, and a binding computed as `sha(packed([pool, item["spec"], item["files"]]))` using training.dataflow.worker. Authorize only the specific private destination and inputs permitted by the source owner. Evidence checks detect drift and do not replace legal review.

The run returns waiting counts until all assigned shards have arrived. Stage only the authorized `work/jobs/POOL/` folder on that private resource. Never send the coordinator directory, local paths, review records or frozen evaluation data. Each folder contains the standalone worker, batch runner and hashed input ZIPs. Use a trusted copy of the runner. Run one batch per folder in an environment with the listed dependencies. Example paths for already allocated resources follow.

```shell
python /workspace/jobs/instabox/batch.py instabox /workspace/results
python /content/drive/MyDrive/jobs/colab/batch.py colab /content/drive/MyDrive/results
python /kaggle/input/private-jobs/kaggle/batch.py kaggle /kaggle/working/results
```

Keep Kaggle input shards as ZIP files, preserving their file names. Split large runs to fit output and file-count limits. Colab requires a verified persistent Drive mount. Save and verify results before releasing any allocated runtime. Bring back the result ZIPs by the approved private channel. For each destination run the following, changing the pool and directory as appropriate.

```shell
python -m training.dataflow receive work incoming/kaggle --backend kaggle
python -m training.dataflow run data/pinned.json work preview
```

A receipt is bound to the worker digest, destination, inputs, spec and device. Missing, corrupt, conflicting or stale results prevent completion. Keep workers trusted. Hashes identify bytes, not the identity of the machine that computed them.

## Review, mixture and delivery

Review each observation, event time, original action, geometry, whole outcome and the exact rights for private training. Evidence stays local. For accepted responses only, create `reviews/BINDING.json` using the binding from review.jsonl. Required fields are binding, reviewer, boolean steps_verified, outcome_verified, privacy_verified and training_rights_verified, plus license, private_use, outcome and confidence_evidence. Each evidence value is an object with path relative to the review file and sha256. Include a numeric response confidence in 0 through 100 and an allowed label_source such as human_verified or verified_rollout. Never infer a score from an OCR hit, pixel difference, teacher prediction or a yes/no user reply.

```shell
python -m training.dataflow build data/pinned.json work staging --approvals reviews
python -m training.dataflow release staging staging/release_spec.json
python -m training.dataflow export staging verified-training.zip
```

Missing approvals, conflicts and frozen overlaps block dependent episodes. The coordinator collapses identical decoded inputs, checks protocol round trips and applies the [v2 mixer](../v2_data_mixer.py) with upsampling disabled. Default target weights are 25% grounding, 30% multistep GUI, 18% ink, 12% vector and 15% game. Size zero selects available data. Release requires positive target domains to be present, any explicit requested total to be met and counts within one example of the requested weights. Collect more real data if the mixture falls short.

Review the final rows and RLCD pairs, including generated negatives, before approving a package. Use the [release specification](../verify_v2_release.py) with its own signed-off sources, reviewed rows, policy and the same frozen manifests at their original paths. The pending review-template.jsonl contains canonical row hashes and image hashes. Reference a separately reviewed copy in the release spec. The independent verifier recomputes eligibility and writes verification.json. A failed verification cannot produce release.json.

Only export after verification. The archive contains train.jsonl, rlcd_pairs.jsonl, referenced training images and checksums. Audit files and post-action evidence stay with the coordinator. Verify the archive digest after transfer and unpack it into a new private directory for the [trainer](../train_omni_v2.py) data argument. Uploading, allocating GPUs and starting training are separate operations. To roll back, retain the last verified archive and stop submitting new batches. No runtime defaults change.
