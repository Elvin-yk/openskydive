# Historical interface assets

`icon.png` is the current application icon. The macOS builder derives its icon set from it.

`demo.gif`, `demo.mp4`, `demo-star.gif`, `demo-star.mp4`, `screenshot-demo.png`, and `screenshot-approval.png` illustrate earlier versions of the interface. They lack a complete record of a real model acting in real applications. Messages, files, and websites on the virtual desktop reflect simulated state.

The [upstream gallery at the reviewed revision](https://github.com/wr-web/openskydive/tree/5820e04e5dce27c7a410a1370e3ed4cff1e3ea77/assets) also includes 2048 clips and a separate architecture illustration. They show an upstream configuration. Consult the [current architecture](../docs/ARCHITECTURE.md) for this client and its execution limits.

Do not cite these assets as evidence of real desktop control, accuracy, or latency. For new recordings, follow the [evaluation protocol](../docs/EVALUATION.md). Identify the environment, task, model, failed attempts, human intervention, approvals, and edits. Obtain authorization and redact sensitive information before publication.

## Spreadsheet formulas

`demo-spreadsheet.gif` and `demo-spreadsheet.mp4` show the 0.1.2 interface. Recorded on 2026-12-26.

- **Evidence level:** a real model edits a sheet on the public [x-spreadsheet](https://myliang.github.io/x-spreadsheet/) demo page in an isolated headless Chrome. The page is not Microsoft Excel, and the recording does not show control of a real desktop.
- **Client:** OpenSkydive 0.1.2 at `d2b6784`.
- **System:** macOS 26.6.2 on Apple M4, Chrome 159.
- **Model:** `deepseek-flash` through the DeepSeek API with `compact` output. The quantization is unknown.
- **Settings:** "Go ahead" permissions, vision only, a limit of 40 steps, a 250 ms step delay, and no custom instructions.
- **Input:** typed, without speech. Before the recording, a script replaced the page's test data with a fictional sales sheet. It then typed the task. The model chose every action and ended the task itself.
- **Result:** read from the sheet after the task ended. D2 to D5 hold `=B2*C2` to `=B5*C5`, and D6 holds `=SUM(D2:D5)`. The values match a separate calculation, and no other cell changed.
- **Corrections in the clip:** on this page, text typed after a single click does not reach the cell. The model noticed and switched to double-clicking. It typed too early in each later row and corrected that as well.
- **Earlier attempts:** three full takes, all with the correct result. They were not used because the recording showed the page one frame late. One of them told the model to double-click.
- **Edits:** the same layout as the 2048 recording below. The MP4 runs in real time. The GIF plays the middle at 3x and labels it.

## 2048 with the floating orb

`demo-orb-2048.gif` and `demo-orb-2048.mp4` show the 0.1.2 interface. Recorded on 2026-12-26.

- **Evidence level:** a real model plays the real play2048.co page in an isolated headless Chrome. The recording does not show control of a real desktop.
- **Client:** OpenSkydive 0.1.2 at `ae53bad`, plus the permission switch below the input box, which was not yet committed.
- **System:** macOS 26.6.2 on Apple M4, Chrome 159.
- **Model:** `deepseek-flash` through the DeepSeek API with `compact` output. The quantization is unknown.
- **Settings:** "Go ahead" permissions, vision only, a limit of 80 steps, and a 250 ms step delay so that tile animations finish before the next screenshot.
- **Input:** typed, without speech. A script closed the site's tutorial prompt before the recording, typed the task, and pressed **Stop** 80 seconds after sending it. The model chose all 54 key presses.
- **Result:** score 396, read from the page after the task ended.
- **Earlier attempts:** one full take ended in an error at step 68 because the model's reply was cut off. Two takes that asked for a 64 tile reached it, kept playing, and stopped at the 80-step limit with scores 552 and 876.
- **Edits:** the live page and the interface share one plain background. The interface is enlarged 1.2 times, the pointer is drawn at the real click positions, and the **View** button of isolated sessions is hidden. The MP4 runs in real time. The GIF plays the middle at 5x and labels it.
