"""Safety layer for proposed desktop actions.

Every action is assessed *before* it reaches the input backend:

* ``block``   — catastrophic commands are refused outright.
* ``confirm`` — sensitive actions pause the agent and wait for a human decision.
* ``allow``   — benign actions execute immediately.

The explicit unsafe ``policy="off"`` opt-in disables this layer completely: all
actions (including catastrophic commands) receive ``allow``. The default policy
is ``balanced``, so legacy or invalid configs remain protected.

The classifier is heuristic and intentionally transparent: it combines the
planner-declared element label, the backend's description of what sits under the
cursor (virtual desktop) and well-known risky verbs in English and Chinese.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

from .actions import Action
from .protocol.actions_v3 import KEY_ALIASES, MODIFIER_ALIASES, MODIFIER_SET

# Categories of risky operations ------------------------------------------------
CATEGORY_PATTERNS: dict[str, re.Pattern[str]] = {
    "destructive": re.compile(
        r"\b(delete|erase|wipe|purge|trash|format|overwrite|uninstall|clear\s+all|destroy|drop\s+table"
        r"|discard|don['’]t\s+save|close\s+without\s+saving)\b"
        r"|删(除|掉|库)|清空|格式化|卸载|丢弃|放弃(?:更改|修改|保存)|不保存",
        re.I,
    ),
    "external": re.compile(
        r"\b(send|submit|publish|share|reply|tweet|invite|forward)\b"
        r"|\b(?:send|reply|forward|post)\s+(?:a\s+|the\s+)?message\b"
        r"|发送|提交|发布|转发|回复|发消息|分享",
        re.I,
    ),
    "financial": re.compile(
        r"\b(pay|payment|purchase|buy|checkout|order|transfer|wire|subscribe|donate|bid)\b"
        r"|支付|付款|购买|下单|转账|充值|订阅",
        re.I,
    ),
    "system": re.compile(
        r"\b(shutdown|shut\s*down|restart|reboot|sleep|log\s*out|lock\s+screen|install|grant\s+access|permissions?|kill\s+process)\b"
        r"|关机|重启|注销|锁屏|安装|授权",
        re.I,
    ),
}

# Commands that are never allowed to be typed, regardless of policy.
BLOCK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+/(\s|\*|$)", re.I), "recursive root deletion"),
    (re.compile(r"\b(mkfs|fdisk|diskpart)\b", re.I), "disk formatting command"),
    (re.compile(r"\bformat\s+[a-z]:", re.I), "drive format command"),
    (re.compile(r"\bdel\s+/(f|s|q)\b.*\\", re.I), "recursive Windows delete"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", re.I), "fork bomb"),
    (re.compile(r"\bshutdown\s+(/s|-h|-P|now)\b", re.I), "system shutdown command"),
    (re.compile(r"\bDROP\s+(DATABASE|TABLE)\b", re.I), "destructive SQL statement"),
]

# Commands that deserve a confirmation even when typed as text.
TYPED_RISKY = re.compile(
    r"\b(rm\s+-rf|rm\s+-fr|del\s+/[fsq]|rd\s+/s|rmdir\s+/s|shutdown|reboot|reg\s+delete|"
    r"git\s+push\s+--force|git\s+reset\s+--hard|chmod\s+777|curl\s+[^|]*\|\s*(ba)?sh)\b"
    r"|关机|重启|强制推送|删除整个",
    re.I,
)

_RM_COMMAND_RE = re.compile(r"\brm\s+([^\n;&|]+)", re.I)


def _rm_commands(text: str) -> list[tuple[bool, bool, list[str]]]:
    """Return (recursive, force, operands) triples for each ``rm`` in *text*."""
    out: list[tuple[bool, bool, list[str]]] = []
    for match in _RM_COMMAND_RE.finditer(text):
        recursive = False
        force = False
        operands: list[str] = []
        for tok in match.group(1).split():
            low = tok.lower()
            if low == "--":
                continue
            if low.startswith("--"):
                name = low[2:]
                if name == "recursive":
                    recursive = True
                elif name == "force":
                    force = True
            elif low.startswith("-") and len(low) > 1:
                letters = low[1:]
                if "r" in letters:
                    recursive = True
                if "f" in letters:
                    force = True
            else:
                operands.append(tok.strip("'\""))
        out.append((recursive, force, operands))
    return out


def shortcut_keys(chord: str | None) -> set[str]:
    """Use the keys a proposal can press, even for legacy unordered or space-separated chords."""
    tokens = re.split(r"[+\s]+", (chord or "").strip().lower())
    return {MODIFIER_ALIASES.get(t, KEY_ALIASES.get(t, t)) for t in tokens if t}


def system_shortcut(keys: set[str]) -> bool:
    if {"alt", "f4"} <= keys or {"ctrl", "alt", "delete"} <= keys:
        return True
    if "meta" not in keys:
        return False
    if sys.platform == "darwin":
        # Command+L and Command+R select the address and reload a page. Command+Q quits an
        # application, locks the screen or logs out. The others force quit or empty the Trash.
        return ("q" in keys or {"alt", "esc"} <= keys
                or ("shift" in keys and not keys.isdisjoint({"delete", "backspace"})))
    return not keys.isdisjoint({"l", "q", "r"})


NEVER_ASK = {
    "move", "scroll", "wait", "annotate", "ink", "ink_move", "ink_down", "ink_up",
    "stroke", "hold", "append", "fill", "canvas", "canvas_list", "clear", "release",
    "inspect", "review", "confirm", "confirm_cancel", "stop", "hangup",
    "task_activate", "task_dismiss", "task_finish", "done", "ask", "noop",
}
POINTER_ACTIONS = {
    "click", "double_click", "right_click", "middle_click", "mouse_down", "drag",
}
_READONLY_NAV_ROLES = frozenset({
    "tabitem", "treeitem", "listitem", "headeritem", "scrollbar", "tab", "tree", "menu", "menubar",
})
_ENTER_CONFIRM_WINDOWS = re.compile(
    r"weixin|wechat|slack|discord|teams|telegram|whatsapp|outlook|thunderbird|mail|gmail|"
    r"feishu|lark|dingtalk|signal|— messages$|"
    r"terminal|powershell|cmd\.exe|command prompt|windows terminal|mobaxterm|putty|iterm|bash|zsh|"
    r"— (?:warp|kitty|ghostty|alacritty|wezterm)$",
    re.I,
)
_TERMINAL_WINDOWS = re.compile(
    r"terminal|powershell|cmd\.exe|command prompt|windows terminal|mobaxterm|iterm|"
    r"— (?:warp|kitty|ghostty|alacritty|wezterm)$",
    re.I,
)
GUIDE_BLOCKED_INPUTS = {
    "click", "double_click", "right_click", "middle_click", "mouse_down", "mouse_up",
    "key_down", "key_up", "move", "drag", "type", "key", "scroll", "open_app",
}


def held_input_conflict(action: Action, held_keys: tuple[str, ...], button_down: bool) -> bool:
    """Only an explicit complete chord can borrow a previously held modifier."""
    if action.type not in GUIDE_BLOCKED_INPUTS or action.type in {"key_up", "mouse_up"}:
        return False
    if button_down:
        return True
    if not held_keys:
        return False
    if action.type not in {"key", "key_down"}:
        return True
    held = shortcut_keys("+".join(held_keys))
    return not (held and held <= MODIFIER_SET and held < shortcut_keys(action.keys))


def downgrade_for_guide(action: Action, *, screen_size: tuple[int, int] = (1280, 800)) -> Action:
    """Force read-only Guide mode: convert any mutating desktop input into an annotation.

    Even if a model ignores prompt instructions, this native code-level guard
    guarantees zero clicks, drags, keystrokes, or app launches in Guide mode.
    """
    t = action.type
    if t not in GUIDE_BLOCKED_INPUTS:
        return action
    w, h = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
    cx, cy = w // 2, int(h * 0.4)
    if t == "drag" and action.x is not None and action.y is not None and action.to_x is not None and action.to_y is not None:
        return Action(
            type="annotate",
            shape="arrow",
            x=action.x,
            y=action.y,
            to_x=action.to_x,
            to_y=action.to_y,
            text=action.label or action.describe(),
        )
    if action.x is not None and action.y is not None and t in {"click", "double_click", "right_click", "middle_click", "mouse_down", "move"}:
        return Action(
            type="annotate",
            shape="circle",
            x=action.x,
            y=action.y,
            text=action.label or action.describe(),
        )
    return Action(
        type="annotate",
        shape="text",
        x=action.x if action.x is not None else cx,
        y=action.y if action.y is not None else cy,
        text=f"Guide: {action.describe()}",
    )

# Apps where automation deserves extra care (password managers, registry, UAC).
SENSITIVE_APP_PATTERN = re.compile(
    r"1password|bitwarden|dashlane|lastpass|nordpass|proton\s*pass|keychain|passwords"
    r"|regedit|\buac\b|credential manager"
    r"|密码管理|密码库|保存的密码|密码设置|登录密码|输入密码|凭据管理|钥匙串|注册表",
    re.I,
)


@dataclass
class Verdict:
    decision: str  # "allow" | "confirm" | "block"
    category: str = "benign"
    reason: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"decision": self.decision, "category": self.category, "reason": self.reason}


_RISKY_OPEN_APP_EXTS = (
    ".exe", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jse", ".wsf", ".hta",
    ".msi", ".scr", ".com", ".pif", ".sh", ".bash", ".zsh", ".command", ".appimage",
)
_RISKY_OPEN_APP_NAMES = {
    "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "pwsh.exe",
    "wt", "wt.exe", "terminal", "bash", "sh", "zsh", "regedit", "regedit.exe",
    "diskpart", "diskpart.exe", "shutdown", "shutdown.exe", "reboot", "format",
    "taskmgr", "taskmgr.exe", "msconfig", "msconfig.exe", "mmc", "mmc.exe",
    "runas", "runas.exe", "sudo", "su", "osascript", "wscript", "cscript",
    "mshta", "rundll32", "certutil",
}
_DRIVE_PREFIX_RE = re.compile(r"^[a-zA-Z]:")


class SafetyPolicy:
    """Risk classifier implementing the confirmation policies."""

    POLICIES = {"strict", "balanced", "permissive", "guide", "off"}

    def __init__(self, policy: str = "balanced", *, vision_only: bool = False) -> None:
        self.vision_only = vision_only
        self.policy = policy if policy in self.POLICIES else "balanced"

    @property
    def disabled(self) -> bool:
        """True only for the explicit unsafe ``policy='off'`` opt-in."""
        return self.policy == "off"

    def _assess_open_app(self, target: str) -> Verdict:
        if self.vision_only:
            return Verdict("block", "vision_only", "Use visible controls and keyboard input to open a target.")
        raw = (target or "").strip()
        low = raw.lower()
        if raw.startswith(("\\\\", "//")):
            return Verdict("block", "catastrophic", "Blocked: opening network share paths via open_app is not allowed.")
        for pattern, why in BLOCK_PATTERNS:
            if pattern.search(raw):
                return Verdict("block", "catastrophic", f"Blocked: open_app target matches a {why}.")
        if self.policy == "strict":
            return Verdict("confirm", "strict", "Confirm opening this app, folder or link.")
        category = self._classify_text(None, raw)
        if category:
            cat, matched = category
            if self.policy == "permissive" and cat in {"external", "system"}:
                return Verdict("allow")
            return Verdict("confirm", cat, f"Opening '{raw[:60]}' looks {cat} ({matched}); confirm before continuing.")
        if self.policy == "permissive":
            return Verdict("allow")
        if SENSITIVE_APP_PATTERN.search(raw):
            return Verdict("confirm", "sensitive_app", f"Opening a sensitive app ({raw[:60]}) needs confirmation.")
        unquoted = raw.strip().strip("\"'")
        low = unquoted.lower()
        is_web_url = False
        if low.startswith(("http://", "https://")):
            from urllib.parse import urlsplit
            parsed = urlsplit(unquoted)
            url_path = (parsed.path or "").lower()
            is_web_url = bool(parsed.netloc) and not url_path.endswith(_RISKY_OPEN_APP_EXTS)
        is_path_or_flag = (
            raw.startswith("-")
            or (not is_web_url and ("/" in raw or "\\" in raw))
            or bool(_DRIVE_PREFIX_RE.match(unquoted))
        )
        base_name = low.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
        if (
            is_path_or_flag
            or (
                not is_web_url
                and (base_name in _RISKY_OPEN_APP_NAMES or base_name.endswith(_RISKY_OPEN_APP_EXTS))
            )
        ):
            return Verdict(
                "confirm",
                "system",
                f"Opening executable, script, path or system tool '{raw[:60]}' needs confirmation.",
            )
        return Verdict("allow")

    def assess(
        self,
        action: Action,
        *,
        point_context: str | None = None,
        screen_size: tuple[int, int] | None = None,
        active_window: str | None = None,
        control_role: str | None = None,
    ) -> Verdict:
        t = action.type
        if self.policy == "guide":
            if t in GUIDE_BLOCKED_INPUTS:
                return Verdict(
                    "block",
                    "guide_readonly",
                    f"Blocked in read-only Guide mode: '{t}' cannot send desktop input.",
                )
            return Verdict("allow")
        if self.policy == "off":
            # Explicitly selected unsafe mode: skip every confirmation and
            # block, including catastrophic commands, sensitive apps and
            # vision-only launch blocks. Guide remains read-only because it is
            # a separate mutually exclusive policy value.
            return Verdict(
                "allow",
                "disabled",
                "Safety guards are disabled by the explicit 'off' policy.",
            )
        if t == "open_app":
            return self._assess_open_app(action.text or "")
        if t in NEVER_ASK:
            return Verdict("allow")

        # 1) Hard blocks on catastrophic commands typed as text. These take
        # precedence over every confirmation rule (including sensitive apps).
        if t == "type" and action.text:
            for pattern, why in BLOCK_PATTERNS:
                if pattern.search(action.text):
                    return Verdict(
                        "block",
                        "catastrophic",
                        f"Blocked: typing a {why} can irreversibly damage the system.",
                    )
            for recursive, _force, operands in _rm_commands(action.text):
                if recursive and any(op in {"/", "/*"} for op in operands):
                    return Verdict(
                        "block",
                        "catastrophic",
                        "Blocked: typing a recursive root deletion can irreversibly damage the system.",
                    )

        if (
            active_window
            and t in {"click", "double_click", "right_click", "middle_click", "mouse_down", "drag", "type", "key", "key_down"}
            and SENSITIVE_APP_PATTERN.search(active_window)
            and self.policy != "permissive"
        ):
            return Verdict(
                "confirm",
                "sensitive_app",
                f"The active window looks like a sensitive app ({active_window[:60]}); confirm before acting.",
            )

        if t == "type" and action.text:
            risky = TYPED_RISKY.search(action.text)
            if risky:
                return Verdict(
                    "confirm",
                    "destructive",
                    f"Typing a risky command ({risky.group(0).strip().lower()}) needs confirmation.",
                )
            if any(recursive and force for recursive, force, _ops in _rm_commands(action.text)):
                return Verdict(
                    "confirm",
                    "destructive",
                    "Typing a recursive forced deletion command needs confirmation.",
                )

        # 2) Pointer actions: what is under the cursor / what does the planner say?
        if t in POINTER_ACTIONS:
            haystack = " ".join(x for x in [point_context or "", action.label or ""] if x)
            category = self._classify_text(None, haystack)
            if category:
                cat, matched = category
                role_norm = (control_role or "").strip().lower()
                if (
                    self.policy == "balanced"
                    and not self.vision_only
                    and cat == "external"
                    and role_norm in _READONLY_NAV_ROLES
                ):
                    return Verdict("allow")
                if self.policy == "permissive" and cat in {"external", "system"}:
                    return Verdict("allow")
                return Verdict(
                    "confirm",
                    cat,
                    f"This {t.replace('_', ' ')} looks {cat} ({matched}); confirm before continuing.",
                )
            if self.policy == "strict":
                return Verdict(
                    "confirm",
                    "strict",
                    "Strict policy: every pointer action needs confirmation.",
                )
            return Verdict("allow")

        # 3) Typing (non-command) and key combos.
        if t == "type":
            if self.policy == "strict":
                return Verdict("confirm", "strict", "Strict policy: every typed action needs confirmation.")
            return Verdict("allow")

        if t in {"key", "key_down"}:
            keys = shortcut_keys(action.keys)
            if system_shortcut(keys):
                if self.policy == "permissive":
                    return Verdict("allow")
                return Verdict("confirm", "system", f"Confirm the system shortcut {action.keys}.")
            if self.policy == "balanced" and not self.vision_only and active_window:
                if keys == {"enter"} and _ENTER_CONFIRM_WINDOWS.search(active_window):
                    return Verdict(
                        "confirm",
                        "external",
                        "Pressing Enter in a messaging, email, or terminal window needs confirmation.",
                    )
                if keys in ({"ctrl", "w"}, {"meta", "w"}) and _TERMINAL_WINDOWS.search(active_window):
                    return Verdict(
                        "confirm",
                        "system",
                        f"Closing a terminal tab with {action.keys} needs confirmation.",
                    )
            if self.policy == "strict":
                return Verdict("confirm", "strict", "Strict policy: every key press needs confirmation.")
            return Verdict("allow")

        return Verdict("allow")

    def _classify_text(self, hint: str | None, text: str) -> tuple[str, str] | None:
        if not text:
            return None
        for cat, pattern in CATEGORY_PATTERNS.items():
            m = pattern.search(text)
            if m:
                return cat, m.group(0).strip().lower()
        return None

    @staticmethod
    def summary(policy: str) -> str:
        return {
            "strict": "Ask before opening an app, clicking, dragging, pressing keys or typing.",
            "balanced": "Ask before sending, deleting, paying and system-changing actions; block catastrophic commands.",
            "permissive": "Ask only before destructive and financial actions; block catastrophic commands.",
            "guide": "Read-only preview mode: show annotations without sending desktop input.",
            "off": "UNSAFE: all safety guards are disabled; actions run without confirmation, blocking or review.",
        }.get(policy, "")
