# Ship the offline voice engine with the client

- **Date:** 2026-12-25
- **Status:** Accepted

## Context and evidence

The setup guide turns on offline voice for new profiles, but nothing installed its engine. A source installation needed the separate `asr` extra. The Windows and macOS apps contain no `pip`, and their locked wheels had no speech engine, so voice could never start there.

Two more faults blocked the model download. The speech worker did not receive the certificate roots that the client selects, so Python from python.org on macOS rejected the download. Older DeepSeek profiles resolve voice to `shared`, although DeepSeek has no transcription service.

## Decision and trade-offs

- Make `sherpa-onnx` and NumPy base dependencies and add them to both locked app runtimes. The wheels add about 23 MB to the macOS app and 32 MB to the Windows app. A platform marker covers the systems with prebuilt wheels. Elsewhere the client still installs, and voice reports a missing component. An unusual system that matches the marker without a wheel, such as Alpine Linux, has to compile the engine.
- Keep the 240 MB model out of the packages. It has its own license. A download starts only when someone turns on Voice in Settings and saves, with the size shown beside the switch, or selects **Download voice pack** in Settings, the setup guide or the HUD, which offers it when someone turns on the microphone without the model. The setup guide turns voice on by default, so there it always waits for the button.
- Download the model with the standard library in place of `huggingface-hub`, which would add about ten packages to each app. Pin the revision, size and SHA-256 of every file, resume interrupted transfers, and expose a file only after it passes the check. The worker receives certificate paths always, and proxy or mirror settings only for a download.
- Let the gateway's `auto` speech backend select SenseVoice only if the model is already on disk. The engine is now always installed, so the old rule would download the model without consent. `--stt-backend sensevoice` still downloads it.
- In the desktop, treat `shared` at the official DeepSeek address as unsupported. The HUD explains this and sends no audio. The Voice switch in Settings shows as off, and turning it on selects offline voice. Saved settings do not change until the user saves.

We rejected installing packages from inside the client. The signed app is read-only, and a source environment belongs to the user.

## Migration and rollback

Saved settings and downloaded models remain valid. An existing source checkout needs `python -m pip install -e .` once. The empty `asr` extra keeps older instructions working. A gateway that relied on `auto` to download the model must name `sensevoice` for its first run. To roll back, revert this change and rebuild the apps. Downloaded models can stay.
