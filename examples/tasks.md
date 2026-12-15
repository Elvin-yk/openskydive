# Example tasks

## Virtual demo desktop (`python -m openskydive demo`)

The scripted demo planner understands these task patterns:

| Task | What happens |
| --- | --- |
| `Write a note: Skydive streams live screen video` | Opens Notes, types the text after the colon, done. |
| `Take a note: Buy milk` / `Save this in Notes: …` | Same as above with alternate phrasing. |
| `在笔记里写下：你好，OpenSkydive` | Chinese instruction, UTF-8 typing in Notes. |
| `Send a message: Launch checklist is ready` | Opens Messages, focuses the input, types, then triggers the **approval modal** on Send. |
| `发消息给 Skydive Team：演示很顺利` | Chinese message variant. |
| `Delete roadmap.md` | Opens Files, selects the row, then triggers the **approval modal** on Delete. |
| `Delete nonexistent.txt` | Reports that the file was not found. |
| `Annotate the photo` / `Circle the sun in the photo` | Opens Photos and draws a labelled circle around the sun. |

Approval behaviour: approve → action executes (message sent / file deleted);
deny → the agent stops gracefully and reports that it did not perform the
action. You can type mid-task guidance in the Activity composer at any time.

## Real desktop (`python -m openskydive serve`)

Model-dependent; examples that work well with vision models:

- “Summarize what's on my screen.”
- “Open the Start menu and search for Notepad.”
- “Write a TODO list in the open notes app.”
- “Point to the settings button and explain what it does.”
- “Read the text in the current dialog and tell me what it asks.”
- “Remember that I always prefer dark mode.” (stores a memory when a task is active)

Safety expectations under the default **balanced** policy:

- Typing/opening/viewing → allowed.
- Clicking Send / Delete / Pay, installing, system changes, or acting in
  password managers/terminals/system settings → approval modal.
- Typing `rm -rf /`, `format c:`, disk formatting or shutdown commands → blocked.
