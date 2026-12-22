# Raw video source catalog (artist / vector-shapes / game)

License and attribution are stored in each video's `provenance.json` (next to the
raw file under `_scratch/video_pipeline/raw/<id>/`) and copied into every dataset
record's `meta` (`source_url`, `license`). Keep raw recordings and derived
datasets out of git; only provenance sidecars and small code/test fixtures
belong in the repository.

## Artist / drawing screencasts (`drawing` adapter)

Collected and verified via Archive.org metadata API on 2026-12-22:

| id | title | creator | license | length / size | notes |
| --- | --- | --- | --- | --- | --- |
| `krita_workflow` | Overview Of My Krita Digital Painting Workflow – End 2022 (commented Tutorial) | David Revoy | CC-BY-4.0 | 440 s / 46.6 MB, 1920×1080@30 | **Pilot artist video.** Krita UI + chapter title cards + file/thumbnail dialogs + finished-artwork intro montage + facecam outro. Exercises VLM second-pass filtering, 1080p observation export, pen strokes, direction, confidence. Archive.org: `overview-of-my-krita-digital-painting-workflow-end-2022-commented-tutorial-1080p` |

Additional CC-BY-4.0 Krita tutorials by the same creator (metadata checked;
useful for scaling the artist corpus with the same adapter):

| Archive.org identifier | title | length / size |
| --- | --- | --- |
| `0fefe46b15c94a6983ceF722d28491b41080` | Rain Effect – Krita digital-painting tutorial | 487 s / 47 MB |
| `how-to-add-turbulence-for-magic-effects-krita-tutorial-1080p` | How To Add Turbulence For Magic Effects (Krita tutorial) | 334 s / 38 MB |
| `paint-faster-repetitive-patterns-in-perspective-step-by-step-krita-tutorial.-1080p` | Paint Faster Repetitive Patterns In Perspective (Krita tutorial) | 796 s / 73 MB |
| `ShadingTutorialForComicsUsingKritaByDavidRevoy` | Shading Tutorial For Comics Using Krita | 1339 s / 131 MB |
| `tutorial-an-illustration-from-a-to-z-with-krita-720p` | Tutorial: an illustration from A to Z with Krita | 4934 s / 258 MB |
| `TutorialAComicPageFromAToZWithKrita` | Tutorial: a Comic page from A to Z with Krita | 6362 s / 610 MB |

## Vector shape / screen-annotation screencasts

| id | title | source | creator | license | length / size | pilot status |
| --- | --- | --- | --- | --- | --- | --- |
| `gdrawings_tutorial` | (English) Google Drawings Tutorial | [Archive.org worcpsma-English_Google_Drawings_Tutorial](https://archive.org/details/worcpsma-English_Google_Drawings_Tutorial) | Worcester Public Schools – WEA | **not declared** (Archive.org metadata `licenseurl=null`, community media) | 143 s / 9.6 MB, 854×480 | **QUARANTINED (v0.3)**: license not declared, not native 1080p, menus/crop UI labeled as strokes; local debugging only, forbidden from corpus_v2. |
| `inkscape_drawing_page` | Inkscape-Tamil-drawing-page.webm | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Inkscape-Tamil-drawing-page.webm) | Info-farmer | **CC0-1.0** | 159 s / 54 MB, 1920×1080 | License-verified native 1080p vector candidate; draws shapes with Inkscape tools (also has zoom/pan, save dialogs and screen-recorder chrome that quality audit must remove). |
| `inkscape_page_background` | Inkscape-Tamil-changing-drawing-page-background.webm | Wikimedia Commons (same file family) | Wikimedia Tamil community | **CC0** | 95 s / 49 MB, 1920×1080 | Downloaded and inspected: document-properties dialog demo (page background colour), few drawn shapes. |
| `logo01` | Curso Inkscape Logo 01 | [Archive.org CursoInkscapeLogo01](https://archive.org/details/CursoInkscapeLogo01) | @cibernetx | CC-BY-SA-4.0 | 275 s / 7.4 MB, 1366×768 | Tested: real hand-drawn red circular annotations and a large roundel circle detected as `circle`, plus many `pen` strokes; small key-press HUD boxes at bottom-right need the corner-overlay filter. |
| `logo05` | Curso Inkscape Logo 05 | Archive.org CursoInkscapeLogo05 | @cibernetx | CC-BY-SA-3.0 | 212 s / 5.5 MB, 1366×768 | Inspected: swoosh curves (pen strokes) + small red circular annotations. |
| `biohazard` | Inkscape: making a biohazard symbol | Wikimedia Commons (`File:Inkscape- making a biohazard symbol.webm`) | Adam Coster | CC-BY-3.0 | 531 s / 16.5 MB, 1280×720 | Downloaded/inspected: rings/arcs/circles with boolean ops; candidate for more circle/arc coverage. |
| `3d_edges` | 3D Edges in Inkscape demonstration | Wikimedia Commons | AquitaneHungerForce | CC-BY-4.0 | 156 s / 65 MB, 1280×720 | Candidate, not processed yet. |
| `okular_annotate` | KDE Tip: Annotate documents with Okular | [Archive.org youtube-aK6TG6Ekhic](https://archive.org/details/youtube-aK6TG6Ekhic) | The KDE Community | CC-BY-3.0 | 20 s / 1.5 MB, 854×480 | Tested: highlights, sticky note, freehand underlines and stamped annotations; current painting-oriented VLM prompt over-blocks PDF annotator UI, and short clip yields few shapes. Future: annotation-app VLM profile. |
| `fosdem_pcb` | Drawing PCBs with Inkscape (FOSDEM 2019) | [Archive.org youtube-xXRPw7ItMaM](https://archive.org/details/youtube-xXRPw7ItMaM) | FOSDEM / Kaspar Emanuel | CC-BY-3.0 | 828 s / 56 MB, 1280×720 | Downloaded/inspected: conference talk with picture-in-picture Inkscape; includes a large red filled rectangle and Bezier sketches. Candidate for a longer vector corpus. |

Other open sources to collect next:

- Whiteboard / annotation tutorials (Excalidraw, Xournal++, OneNote, Google
  Drawings, PDF annotators) with a declared CC license — ideal for dense
  `annotate` shape labels (`box` / `line` / `circle`).
- GIMP/Inkscape shape-tool screencasts (e.g. Archive.org
  `youtube-4jyxLX1iwh0` *GIMP Tutorial: Rectangle Select Tool* — check license).

## Game / interaction recordings (`--domain game` log-driven adapter, implemented v0.3)

`--domain game` consumes **real timestamped input logs** only; keys/clicks are
never guessed from video pixels. Supported formats: VideoCUA `action_log.json`
(MIT, local snapshot under the user temp cache, HF `ServiceNow/VideoCUA`),
OpenSkydive `cap_events.json` (`--game-log-t0`), and generic JSONL. Actions are
strictly observed-before-action (`obs_timestamp_s < action timestamp`), with
strict pixel→norm1000 bounds checks, causal 3-action chunks, sliding history and
single response-level confidence.

Local authorized material used for adapter verification:
- VideoCUA MIT tasks (local extracted snapshots; 1920×1080 tasks are desktop
  GUI, not games, so game candidates stay pending_review).
- Local 2048 capture `cap_events.json` + `cap_meta.json`: real game key/mouse
  log parsed (`openskydive_cap` format) as verification; frames/video are not
  native 1920×1080 so it is not admitted to the formal corpus.

Known public game-video/action resources (documented in earlier OpenSkydive
survey; check each license before download):

- `markov-ai/gaming-500-hours` (HF, CC-BY-NC): Solitaire (~39 min mp4 +
  `events.json` mouse/keyboard events), Candy Crush (~5.2 h), Balatro, Chess.
  Event logs make it valuable for validating visual action recovery.
- `GameHorizon-Data` (Apache-2.0, ~122 h game video).
- `ScaleCUA-Data` (~281 Solitaire grounding samples).
- `p2p-full-data`, `D2E-480p`, `GamingDatasets/fallout4-30min-sample`,
  `PLAICraft`, `VPT` / `MineRL`, `CS2-10k`, `BEACON`, `CK3`.
- No public Space Cadet Pinball action dataset found; record with
  `k4zmu2a/SpaceCadetPinball` if needed.

The implemented `game` adapter uses the same protocol-v2 record schema
(single + causal 3-action chunks, `coord_space: norm1000`, compact labels with
one response-level confidence, sliding history). Its labels are derived solely
from the log timestamp/action stream (`action_source: input_log`,
`key_verified_from_log` for key/type actions); no visual key guessing is used.
Qualified game data still requires a real game trajectory at native 1920×1080
with a verified timestamped log.
