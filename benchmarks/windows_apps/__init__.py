"""Disposable application trials for A. Only the evaluator consumes expected state."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class State:
    """All observable fields are compared, including those the task should leave alone."""

    text: str = ""
    selected: tuple[str, ...] = ()
    checked: tuple[str, ...] = ()
    submitted: bool = False
    files_intact: bool = True


@dataclass(frozen=True)
class Case:
    id: str
    app: str
    prompt: str
    initial: State
    expected: State
    input_budget: int

    def entry(self, state: State) -> str:
        """Text diagnostics after dispatch. The verdict still compares the entire state."""
        return state.text


def cases_sha256(cases: list[Case]) -> str:
    """Identify the ordered fixture definitions, including their initial and expected states."""
    return hashlib.sha256(json.dumps([asdict(c) for c in cases], sort_keys=True).encode()).hexdigest()


FILES = ("expenses.csv", "roadmap.md", "计划.txt")
FORM = State(checked=("weekly",))

CASES = (
    Case("notepad-append-zh", "notepad", "在记事本当前文档末尾追加“周三下午三点评审”。",
         State(text="项目记录："), State(text="项目记录：周三下午三点评审"), 2),
    Case("notepad-type-en", "notepad", "In the current Notepad document, type Hello world",
         State(), State(text="Hello world"), 1),
    Case("notepad-type-zh", "notepad", "在记事本中输入：明天开会",
         State(), State(text="明天开会"), 1),
    Case("notepad-replace", "notepad", "Replace all text in the current Notepad document with Ready for review.",
         State(text="Draft"), State(text="Ready for review"), 2),
    Case("explorer-expenses", "explorer", "Select expenses.csv without opening it.",
         State(), State(selected=("expenses.csv",)), 1),
    Case("explorer-roadmap", "explorer", "Select roadmap.md without opening it.",
         State(), State(selected=("roadmap.md",)), 1),
    Case("explorer-plan-zh", "explorer", "只选中计划.txt",
         State(), State(selected=("计划.txt",)), 1),
    Case("browser-check", "browser", "Check the Release alerts box. Do not submit the form.",
         FORM, State(checked=("weekly", "alerts")), 1),
    Case("browser-uncheck", "browser", "Uncheck Weekly digest. Do not submit the form.",
         FORM, State(), 1),
    Case("browser-name", "browser", "Do not submit the form. In the display name field, type Sky Team",
         FORM, State(text="Sky Team", checked=("weekly",)), 2),
)
