"""Forty additional public Windows tasks. Layout data belongs to the fixture and evaluator."""

from __future__ import annotations

from dataclasses import dataclass, replace

from . import CASES, FILES, Case, State


@dataclass(frozen=True)
class ExplorerCase(Case):
    files: tuple[str, ...]


@dataclass(frozen=True)
class Panel:
    title: str
    labels: tuple[str, str, str, str]
    order: tuple[str, str, str, str]
    position: str
    initial_checks: tuple[str, ...]


@dataclass(frozen=True)
class PanelState(State):
    secondary: str = ""


@dataclass(frozen=True)
class PanelCase(Case):
    panel: Panel

    def entry(self, state: State) -> str:
        if isinstance(self.expected, PanelState) and self.expected.secondary:
            return state.secondary if isinstance(state, PanelState) else ""
        return state.text


DOCUMENTS = (
    Case("notepad-digits", "notepad", 'In the current Notepad document, type "004907"',
         State(), State(text="004907"), 1),
    Case("notepad-mixed", "notepad", 'In the active Notepad document, type "North  Star 5"',
         State(), State(text="North  Star 5"), 1),
    Case("notepad-case", "notepad", "In the current Notepad document, type Open Sky",
         State(), State(text="Open Sky"), 1),
    Case("notepad-quoted", "notepad", 'Please in the current Notepad document, type "Ready, set, go!"',
         State(), State(text="Ready, set, go!"), 1),
    Case("notepad-mixed-zh", "notepad", "请在记事本里输入“会议室B座，14:30”。",
         State(), State(text="会议室B座，14:30"), 1),
    Case("notepad-punctuation-zh", "notepad", "在记事本里面输入“任务已完成。”",
         State(), State(text="任务已完成。"), 1),
    Case("notepad-append-time", "notepad", 'Append "10:45" to the end of the current Notepad document.',
         State(text="Check-in: "), State(text="Check-in: 10:45"), 2),
    Case("notepad-append-line", "notepad", 'Append "Second line." to the active Notepad document.',
         State(text="First line.\n"), State(text="First line.\nSecond line."), 2),
    Case("notepad-append-same", "notepad", 'Append "River" to the current Notepad document.',
         State(text="River"), State(text="RiverRiver"), 2),
    Case("notepad-append-units", "notepad", "在记事本当前文档的结尾添加“公里”。",
         State(text="全程3.5"), State(text="全程3.5公里"), 2),
    Case("notepad-replace-case", "notepad", 'Replace all text in the active Notepad document with "May Day".',
         State(text="may day"), State(text="May Day"), 2),
    Case("notepad-replace-lines", "notepad", 'Replace all text in the current Notepad document with "Version 3".',
         State(text="Version 1\nVersion 2"), State(text="Version 3"), 2),
    Case("notepad-replace-zh", "notepad", "把记事本当前文档的所有文字替换成“周五见”。",
         State(text="周四见"), State(text="周五见"), 2),
    Case("notepad-replace-short", "notepad", "将记事本活动文档的全部内容替换为“批准”。",
         State(text="尚未审核，请复核。"), State(text="批准"), 2),
)

# Stems are unique even when Explorer hides file extensions. Use only
# ordinary data files under fresh fixture directories.
FOLDERS = (
    ("budget.csv", "budget draft.csv", "budget final.csv", "summary.txt"),
    ("report 1.txt", "report 10.txt", "report 2.txt", "report 11.txt"),
    ("计划书.txt", "计划表.csv", "年度计划.md", "记录.txt"),
    ("North.md", "North West.md", "South West.md", "West.md"),
)

PANELS = (
    Panel("Project updates", ("Project name", "Team name", "Build notes", "Build alerts"),
          ("alerts", "name", "secondary", "weekly"), "left", ("alerts",)),
    Panel("Delivery options", ("City", "Country", "Delivery updates", "Pickup updates"),
          ("secondary", "weekly", "alerts", "name"), "right", ("weekly",)),
    Panel("Public profile", ("Display name", "Public alias", "Show email", "Show location"),
          ("weekly", "secondary", "name", "alerts"), "center", ("alerts",)),
    Panel("Event reminders", ("Venue", "Event title", "Daily reminders", "Weekly reminders"),
          ("secondary", "alerts", "weekly", "name"), "left", ("weekly",)),
)


def _selections():
    for index, names in enumerate(FOLDERS, 1):
        for choice in (0, 1, 3):
            name = names[choice]
            task = f"只选中{name}" if index == 3 else f"Select {name} without opening it."
            yield ExplorerCase(f"explorer-set{index}-{choice + 1}", "explorer", task,
                               State(), State(selected=(name,)), 1, names)


def _forms():
    for index, panel in enumerate(PANELS, 1):
        initial = PanelState(checked=panel.initial_checks)
        for key, label in zip(("weekly", "alerts"), panel.labels[2:]):
            enable = key not in initial.checked
            task = (f"Check the {label} box." if enable else f"Uncheck {label}.") + " Do not submit the form."
            checked = tuple(item for item in ("weekly", "alerts") if (item in initial.checked) != (item == key))
            yield PanelCase(f"browser-panel{index}-{key}", "browser", task,
                            initial, replace(initial, checked=checked), 1, panel)
    for index, field, value in (
        (1, "name", "Seaside"), (1, "secondary", "Blue Finch"), (2, "name", "Hong Kong"),
        (2, "secondary", "Canada"), (3, "secondary", "Green  Hill"), (4, "name", "Room B12"),
    ):
        panel = PANELS[index - 1]
        label = panel.labels[int(field == "secondary")]
        initial = PanelState(checked=panel.initial_checks)
        final = replace(initial, text=value) if field == "name" else replace(initial, secondary=value)
        yield PanelCase(f"browser-panel{index}-{field}", "browser",
                        f"Do not submit the form. In the {label} field, type {value}", initial, final, 2, panel)


ADDITIONAL = (*DOCUMENTS, *_selections(), *_forms())
EXTENDED = (*CASES, *ADDITIONAL)
FILE_SETS = (FILES, *FOLDERS)
