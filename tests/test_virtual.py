import asyncio

from openskydive.actions import Action
from openskydive.backends.virtual import VirtualDesktop, VirtualRuntime


def test_virtual_desktop_actions_and_metadata():
    d = VirtualDesktop()
    targets = d.layout_targets()
    assert d.click(*targets["icon:notes"]).ok
    assert d.active_app == "notes" and d.focus == "notes:editor"
    assert d.type_text("Hello world").ok
    assert d.notes_text == "Hello world"
    assert d.press_key("backspace").ok
    assert d.notes_text == "Hello worl"
    assert d.press_key("enter").ok and d.notes_text.endswith("\n")

    # Messages app: type + send + describe sensitive targets
    assert d.click(*targets["icon:messages"]).ok
    assert d.click(*targets["messages:compose"]).ok
    assert d.describe_point(*targets["messages:send"]) is not None
    assert d.type_text("Hi there").ok and d.draft == "Hi there"
    assert d.click(*targets["messages:send"]).ok
    assert d.messages == ["Hi there"] and d.draft == ""

    # Files: select + delete
    assert d.click(*targets["icon:files"]).ok
    row = targets["files:rows"]["expenses.csv"]
    assert d.click(*row).ok and d.selected_file == "expenses.csv"
    assert "Delete button for expenses.csv" in (d.describe_point(*targets["files:delete"]) or "")
    assert d.click(*targets["files:delete"]).ok
    assert "expenses.csv" not in d.files

    # Photos + annotations + share context
    assert d.click(*targets["icon:photos"]).ok
    assert "Share button" in (d.describe_point(*targets["photos:share"]) or "")
    ann = Action(type="annotate", shape="circle", x=100, y=100, to_x=180, to_y=100, text="sun")
    assert d.add_annotation(ann, 6000, 4000).ok
    assert len(d.annotations) == 1
    img = d.render()
    assert img.size == (1280, 800)
    d.clear_annotations()
    assert d.annotations == []

    # Browser: GitHub repo page with a Star button
    assert d.click(*targets["icon:browser"]).ok and d.active_app == "browser"
    ctx = d.describe_point(*targets["github:star"]) or ""
    assert "Star button for wr-web/openskydive" in ctx
    assert not d.starred and d.stars == 1284
    assert d.click(*targets["github:star"]).ok
    assert d.starred and d.stars == 1285
    assert d.click(*targets["github:star"]).ok  # idempotent: no double count
    assert d.stars == 1285
    assert d.metadata()["starred"] is True and d.metadata()["stars"] == 1285


def test_virtual_runtime_async_execute_and_metadata():
    rt = VirtualRuntime()
    assert rt.size == (1280, 800)

    async def run():
        img = await rt.capture()
        assert img.size == (1280, 800)
        targets = rt.metadata()["targets"]
        res = await rt.execute(Action(type="click", x=targets["icon:files"][0], y=targets["icon:files"][1]))
        assert res.ok
        assert rt.metadata()["active_app"] == "files"
        res = await rt.execute(Action(type="type", text="ignored"))
        assert not res.ok  # nothing focused
        res = await rt.execute(Action(type="annotate", shape="circle", x=50, y=50, text="hi"))
        assert res.ok and len(rt.desktop.annotations) == 1
        res = await rt.execute(Action(type="annotate", shape="arrow", x=50, y=50, to_x=150, to_y=120))
        assert res.ok
        rt.clear_annotations()
        assert rt.desktop.annotations == []

    asyncio.run(run())
