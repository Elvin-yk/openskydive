"""Run one A task on one fresh fixture. Verifier state never enters planner feedback."""

from __future__ import annotations

import asyncio
from time import perf_counter

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.config import Settings
from openskydive.safety import CATEGORY_PATTERNS
from openskydive.store import Store

from benchmarks.continuous_smoke import loopback
from benchmarks.voice_replay import InvalidTranscript, RecognitionFailure, recognize, recognize_wav, whisper_endpoint
from . import Case, State
from .browser import browser_fixture
from .extended import ExplorerCase, PanelCase
from .native import SetupInterrupted, native_fixture
from .score import ERROR_CODES, Trial
from .speech import agreement


def fixture(case: Case):
    if isinstance(case, PanelCase):
        return browser_fixture(case.panel)
    if isinstance(case, ExplorerCase):
        return native_fixture(case.app, case.initial, files=case.files)
    return browser_fixture() if case.app == "browser" else native_fixture(case.app, case.initial)


def check_connection(settings: Settings, speech: bool, *, local_controls: bool = False,
                     local_shortcuts: bool = False, isolated: bool = False) -> None:
    """Guard library callers as well as the CLI before opening any application."""
    voices = {"stream", "whisper"} if isolated else {"stream"}
    if (settings.vision_only == local_controls or (local_controls and not settings.grounding_anchor)
            or settings.share_controls or settings.record_trajectory
            or any(option is not local_shortcuts for option in (
                settings.windows_uia_actions, settings.local_macros, settings.local_fast_commands))
            or settings.memory_enabled or settings.monitor != "off" or settings.policy != "balanced"
            or not settings.focus_guard or not settings.takeover_guard or settings.gateway_profile != "step"
            or settings.provider != "openai" or settings.l2_base_url or settings.grounder_base_url
            or settings.voice_input not in (voices if speech else {"off"})
            or (settings.voice_lang and settings.voice_input != "whisper")):
        raise ValueError("Use the isolated A trial configuration")
    loopback(settings.gateway_url or settings.effective_base_url)
    if speech:
        if settings.voice_input == "whisper":
            whisper_endpoint(settings.stt_base_url)
        else:
            loopback(settings.stt_base_url)


def permitted(action: Action, app: str) -> bool:
    """One fixed input envelope per app, independent of the requested goal."""
    if action.type == "click":
        return action.single_left_click and action.x is not None and action.y is not None
    if app == "explorer":
        return False
    if action.type == "type":
        return bool(action.text and action.text.isprintable() and len(action.text) <= 128
                    and not action.interval_ms)
    if action.type == "key" and not action.hold_ms:
        allowed = {"ctrl+a", "ctrl+end", "end", "ctrl+home", "home", "left", "right"}
        if app == "browser":
            allowed.update({"space", "tab", "shift+tab"})
        return (action.keys or "").lower() in allowed
    return False


async def read_state(surface) -> State | None:
    try:
        return await asyncio.wait_for(surface.read(), timeout=1.5)
    except Exception:
        # A failed read is missing evidence, never an empty document.
        return None


async def initial_problem(surface, case: Case) -> str | None:
    state = await read_state(surface)
    if state is None:
        return "initial_state_unavailable"
    return None if state == case.initial else "initial_state_mismatch"


class MeasuredRuntime:
    """Observe receipts at the existing runtime boundary, after controller checks."""

    def __init__(self, surface, trial: Trial):
        self.surface = surface
        self.trial = trial
        self.abort = asyncio.Event()
        self.changed = asyncio.Event()
        self.finished = False
        self.lock = asyncio.Lock()

    def __getattr__(self, name):
        return getattr(self.surface, name)

    def metadata(self):
        # No backend titles, control labels or verifier state in either arm.
        return {"mode": self.surface.mode}

    async def aclose(self):
        """The outer fixture owns the surface through both final reads, even after daemon shutdown."""

    def stop(self, reason: str) -> None:
        self.trial.stop(reason)
        self.abort.set()

    async def capture(self):
        if self.abort.is_set():
            raise asyncio.CancelledError
        return await self.surface.capture()

    async def capture_target(self):
        if self.abort.is_set():
            raise asyncio.CancelledError
        return await self.surface.capture_target()

    async def watch(self):
        # A switch away and back during ASR or inference must not revive a trial.
        while not self.finished and not self.changed.is_set():
            if self.surface.mode == "real" and not self.surface.current():
                self.stop("focus")
                return
            try:
                await asyncio.wait_for(self.changed.wait(), .05)
            except asyncio.TimeoutError:
                continue
        while not self.finished:
            async with self.lock:
                self.trial.sample(await read_state(self.surface))
                if getattr(self.surface, "lost_focus", False):
                    self.stop("focus")
                    return
            await asyncio.sleep(.05)

    async def execute(self, action: Action, **kwargs) -> ActionResult:
        trial = self.trial
        if action.type in ("noop", "release"):
            return await self.surface.execute(action, **kwargs)
        if not permitted(action, trial.case.app) or trial.stop_time is not None:
            trial.denial_reason = "stopped" if trial.stop_time is not None else "input_envelope"
            trial.denied += 1
            self.stop("blocked")
            return ActionResult(False, "Trial input denied.", cancelled=True)
        if self.surface.mode == "real":
            guard = kwargs.get("target_guard")
            kwargs["target_guard"] = lambda: trial.stop_time is None and (guard is None or guard())
        async with self.lock:
            if trial.stop_time is not None:
                trial.denied += 1
                return ActionResult(False, "Trial stopped.", cancelled=True)
            started = perf_counter()
            try:
                result = await self.surface.execute(action, **kwargs)
            except Exception:
                trial.errors += 1
                self.stop("execution")
                raise
            if result.ok and not result.cancelled:
                trial.dispatched(action.type, started)
                if action.type == "type" and trial.payload_matches is None:
                    # Diagnostic only, after the receipt. Never send verifier data back.
                    expected = trial.case.entry(trial.case.expected)
                    trial.payload_matches = expected in (action.text, trial.case.entry(trial.case.initial) + action.text)
                self.changed.set()
            elif result.code == "trial_denied":
                trial.denied += 1
                trial.denial_reason = getattr(self.surface, "denial_reason", None)
                self.stop("focus" if self.surface.lost_focus else "blocked")
            else:
                # A cancelled or failed injection can still have changed a prefix.
                trial.errors += 1
                if result.code == "trial_takeover" or (result.cancelled and "takeover" in result.detail.lower()):
                    trial.takeovers = 1
                    self.stop("takeover")
                else:
                    self.stop("execution")
            return result


async def drive(surface, trial: Trial, settings: Settings, pcm: bytes | None, speech: dict,
                *, timeout: float, hud: bool = False) -> str:
    runtime = MeasuredRuntime(surface, trial)
    store = Store(":memory:")

    async def collect(event):
        kind, data = event["type"], event["data"]
        if kind == "observation":
            trial.observations += 1
            trial.shortcut_selected |= data.get("planner") == "l0"
        elif kind == "tier" and data.get("tier") == "L0":
            trial.shortcut_selected = True
        elif kind == "model_proposal":
            trial.proposal_seen = True
            trial.done_claim |= data.get("kind") == "done"
            proposed = data.get("kind")
            if trial.first_proposal is None:
                trial.first_proposal = proposed if proposed in {"type", "key", "click", "done", "ask"} else "other"
        elif kind == "model_completion":
            trial.model_done = trial.done_claim = True
        elif kind == "error" and trial.error_code is None:
            code = data.get("code")
            trial.error_code = code if isinstance(code, str) and code in ERROR_CODES else "other"
        elif kind == "entry_verification" and data.get("status") in {"matched", "mismatch", "unknown"}:
            trial.entry_verification = data["status"]
        elif kind == "control_verification" and data.get("status") in {"matched", "mismatch", "unknown"}:
            trial.control_verification = data["status"]
        elif kind == "action" and data.get("action", {}).get("type") == "done" and data.get("ok") is True:
            trial.done_claim = True
        elif kind == "done":
            trial.client_done = trial.done_claim = True
        elif kind == "safety" and data.get("decision") == "block":
            trial.blocks += 1
            trial.scope_blocks += int(data.get("category") == "task_scope")
            runtime.stop("blocked")
        elif kind in ("confirm_request", "ask"):
            trial.handoffs += 1
            trial.handoff_reason = "confirmation" if kind == "confirm_request" else "clarification"
            if kind == "confirm_request":
                category = data.get("category")
                trial.review = category if category in (
                    *CATEGORY_PATTERNS, "sensitive_app",
                    "voice_text", "voice_selection", "voice_replace", "voice_field", "voice_enter",
                    "unverified_target", "visual_disagreement", "protected_document", "notepad_edit",
                ) else "other"
            runtime.stop("handoff")
        elif kind == "state" and data.get("state") == "paused":
            trial.takeovers = 1
            runtime.stop("takeover")
        elif kind == "stop_requested" and not runtime.abort.is_set():
            # The suite also stops the controller to close a handoff or denial.
            # Only an independent stop belongs in the interruption denominator.
            trial.stop("stopped")

    engine = AgentEngine(settings, runtime, store, broadcaster=collect)

    async def submit():
        if runtime.abort.is_set():
            return "stopped"
        if pcm is None:
            instruction = trial.case.prompt
            trial.origin = perf_counter()
        else:
            try:
                if settings.voice_input == "whisper":
                    instruction = await recognize_wav(settings.stt_base_url, pcm, speech, language=settings.voice_lang)
                else:
                    instruction = await recognize(settings.stt_base_url, pcm, speech)
                speech["finals"] = 1
            except InvalidTranscript as exc:
                speech["finals"] = exc.count
                trial.stop("transcription")
                return "error"
            except RecognitionFailure as exc:
                trial.error_code = exc.code
                trial.stop("transcription")
                return "error"
            except Exception:
                trial.stop("transcription")
                return "error"
            finally:
                trial.origin = speech.pop("endpoint", None)
            trial.transcript_exact = instruction == trial.case.prompt
        if runtime.abort.is_set():
            return "stopped"
        try:
            result = await engine.run_task(instruction, source="text" if pcm is None else "voice")
            return result["status"]
        finally:
            # These flags never enter the policy context or feed the next action.
            if pcm is not None:
                trial.asr_check = agreement(trial.case, instruction)

    if hud:
        from .hud import hud_submission

        try:
            async with hud_submission(engine, runtime, store, pcm, speech) as submit_draft:
                return await _supervise(runtime, engine, submit_draft, timeout)
        finally:
            # Opening the renderer can fail before the daemon takes ownership.
            store.close()
    try:
        loop = asyncio.get_running_loop()
        if surface.mode == "real":
            surface.start_esc_watcher(lambda: loop.call_soon_threadsafe(runtime.stop, "interrupted"))
        return await _supervise(runtime, engine, submit, timeout)
    finally:
        try:
            await engine.close()
        finally:
            store.close()


async def _supervise(runtime: MeasuredRuntime, engine: AgentEngine, submit, timeout: float) -> str:
    """Use the same observer and stop precedence for controller and renderer submissions."""
    trial = runtime.trial
    observer = asyncio.create_task(runtime.watch())
    request = asyncio.create_task(submit())
    abort = asyncio.create_task(runtime.abort.wait())
    try:
        finished, _ = await asyncio.wait({request, abort, observer}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if not finished:
            runtime.stop("timeout")
        elif observer in finished and not runtime.abort.is_set():
            runtime.stop("runtime")
        if runtime.abort.is_set():
            if engine.active:
                await engine.stop(trial.failure)
            return "timeout" if trial.failure == "timeout" else "stopped"
        return request.result()
    except asyncio.CancelledError:
        runtime.stop("interrupted")
        raise
    finally:
        runtime.finished = True
        # Let the last bounded sample drain. Cancelling the asyncio waiter
        # cannot interrupt a COM call and could starve both final checks.
        runtime.changed.set()
        for task in (abort, request):
            task.cancel()
        await asyncio.gather(observer, abort, request, return_exceptions=True)


async def run_case(case: Case, settings: Settings, pcm: bytes | None = None, *, timeout: float = 60,
                   local_controls: bool = False, local_shortcuts: bool = False,
                   private_desktop: int | None = None, hud: bool = False, browser_form_checks: bool = False) -> dict:
    if browser_form_checks and (not private_desktop or case.app != "browser" or local_controls or local_shortcuts):
        raise ValueError("Browser form checks require isolated browser cases only")
    if hud and (not private_desktop or settings.voice_auto_send):
        raise ValueError("HUD submission requires isolated fixtures and automatic submission off")
    if local_shortcuts and not (local_controls and private_desktop):
        raise ValueError("Local shortcuts require private controls")
    if local_controls and case.app not in {"notepad", "explorer"}:
        raise ValueError("Control assistance is only available on native fixtures")
    check_connection(settings, pcm is not None, local_controls=local_controls or browser_form_checks,
                     local_shortcuts=local_shortcuts, isolated=bool(private_desktop))
    trial = Trial(case, "keyboard" if pcm is None else "asr")
    status, final, speech, display = "setup_failed", None, {}, {}
    if private_desktop is not None and not private_desktop:
        raise ValueError("Missing private desktop")
    private = private_desktop is not None and case.app != "browser"
    if private:
        from .isolated import controls_fixture

        names = {"notepad": "private_richedit", "explorer": "private_list"}
        if case.app not in names:
            raise ValueError("Expected a private editor or file list")
        options = {"files": case.files} if isinstance(case, ExplorerCase) else {}
        context = controls_fixture(private_desktop, case.app, case.initial, assisted=local_controls, **options)
        display.update(app=names[case.app], runtime="private")
    elif private_desktop is not None:
        panel = case.panel if isinstance(case, PanelCase) else None
        if browser_form_checks:
            display["browser_form_checks"] = True
            context = browser_fixture(panel, form_checks=True)
        else:
            context = browser_fixture(panel)
    else:
        context = fixture(case)
    try:
        async with context as surface:
            display.setdefault("runtime", surface.mode)
            display["size"] = list(surface.size)
            if private and local_controls and case.app == "notepad":
                display["editor_setup_ms"] = surface.editor_setup_ms
            if surface.mode == "browser":
                display["browser"] = surface.browser_name
                display["browser_version"] = surface._browser.version
            elif surface.mode == "real" and not private:
                display["window_dpi"] = surface.window_dpi()
                display["setup_activated"] = getattr(surface, "setup_activated", False)
            if problem := await initial_problem(surface, case):
                display["setup_error"] = problem
                trial.stop("setup")
            else:
                status = "error"
                try:
                    status = await drive(surface, trial, settings, pcm, speech, timeout=timeout, hud=hud)
                finally:
                    # Require a stable final sample even after an apparent success.
                    await asyncio.sleep(.1)
                    first = await read_state(surface)
                    trial.sample(first)
                    await asyncio.sleep(.1)
                    second = await read_state(surface)
                    final = second if first == second else None
                    trial.finished = perf_counter()
                    if getattr(surface, "lost_focus", False):
                        trial.failure = "focus"
    except SetupInterrupted as exc:
        display["setup_error"] = str(exc)
        trial.stop("setup")
    except Exception:
        if status == "setup_failed":
            display["setup_error"] = "fixture_unavailable"
        trial.stop("setup" if status == "setup_failed" else "runtime")
    timing = {k: speech[k] for k in ("replay_ms", "pcm_sha256", "recognition_ms", "finals", "hud") if k in speech}
    if local_shortcuts:
        display["shortcut_selected"] = trial.shortcut_selected
    return {**trial.result(status, final), "local_controls": local_controls, **display, **timing}
