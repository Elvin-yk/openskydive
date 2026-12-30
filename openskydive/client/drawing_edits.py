"""Understand short requests about a finished drawing, such as "bigger", "to the right" or "undo".

The client carries out most of them without a model. This module only reads the user's words.
What it cannot work out is left to the model, which can change nothing but the drawing.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from .scope import _LITERAL, _withdrawal_words, _without_hesitation, names_the_desktop, standalone_withdrawal


@dataclass(frozen=True)
class DrawingEdit:
    op: str  # undo, redo, last_mark, remove, clear, reshape or keep
    target: str = ""
    scale: float = 1.0
    # A share of the screen's width and height.
    right: float = 0.0
    down: float = 0.0
    place: tuple[float | None, float | None] = (None, None)
    times: int = 1


@dataclass(frozen=True)
class DrawingRequest:
    """What the user wants from one finished drawing. Without edits, the model has to work it out."""

    number: int = 0
    edits: tuple[DrawingEdit, ...] = ()


# How far one step goes, as a share of the screen.
_SMALL_STEP, _STEP, _LARGE_STEP = 0.04, 0.1, 0.25
_NUMBERS = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "twice": 2}

# Compare one form of each character, whichever one the speech recognizer wrote.
_SIMPLIFIED = str.maketrans(
    "畫圖塗銷復刪動縮擴點邊變讓個隻張這剛間還對筆後過裡調幫請顏紅黃綠藍換給頭來輕許幾螢擺兩東麼嗎時會說從離貓陽雲",
    "画图涂销复删动缩扩点边变让个只张这刚间还对笔后过里调帮请颜红黄绿蓝换给头来轻许几荧摆两东么吗时会说从离猫阳云",
)

# Homophones that a recognizer writes for these commands. They count only right after a drawing.
_MISHEARD = (
    (re.compile(r"[打达搭](?=[一亿]?点)"), "大"),
    (re.compile(r"[网忘旺望](?=[左右])"), "往"),
    (re.compile(r"往[又佑有]"), "往右"),
    (re.compile(r"往[坐做作座]"), "往左"),
    (re.compile(r"[方房]大"), "放大"),
    (re.compile(r"[说所锁]小"), "缩小"),
    (re.compile(r"[撤彻车][小效削笑校]"), "撤销"),
)
_SEPARATOR = re.compile(
    r"[，,、；;。！!\n]+|\.(?:\s+|$)|然后|接着|并且|同时|\s+(?:and\s+)?then\s+|\s+and\s+(?!to the)", re.I,
)

# -- Chinese ------------------------------------------------------------------
_POLITE = (r"(?:请|麻烦你?|帮我|帮忙|给我|你|能不能|可不可以|可以|能|我想要?|我要|我希望|我觉得|感觉|好像|"
           r"现在|然后|还要|还是|还|先|就是|就|那|再)*")
_ENDING = r"(?:一下|吧|了|呀|啊|呢|哦|哈|嘛|啦|哟|就好|就行|好吗|好不好|可以吗|行吗|谢谢)*"
# A target stops before the words that say what to do with it.
_NAME = (r"(?P<target>(?:(?!一点|一些|往|向(?!日葵)|朝|移|挪|再|变|放(?!大镜)|缩|调|弄|擦|删|撤|"
         r"去掉|拿掉|不要|不够|太[大小高低靠偏]|有点|稍|更|整体|[左右上下](?:边|面|移|角)).){1,12}?)")
_TARGET = rf"(?:(?:把|让|将|给|使)?{_NAME})?"
_MORE = r"(?:再|更|稍微|稍稍|稍|还|可以|能|整体|整个|都|要|给我)*"
_AMOUNT = (r"(?:(?P<little>一?点点儿?|一丢丢|亿点点)|(?P<lot>得?(?:很|好|许|更)?多(?:一?点|一些)?|不少|一大截)"
           r"|(?P<bit>[一亿]?(?:点|些|圈|号|下)儿?)|(?P<ratio>[一两二三四五六七八九十]|\d(?:\.\d)?)倍|(?P<half>一半))")
_SIDE = r"(?P<side>右上|右下|左上|左下|上|下|左|右)"
_SIDES = {"右上": (1, -1), "右下": (1, 1), "左上": (-1, -1), "左下": (-1, 1),
          "上": (0, -1), "下": (0, 1), "左": (-1, 0), "右": (1, 0)}
_ERASE = r"(?:删掉|删除|删了|去掉|去除|拿掉|擦掉|擦除|擦了|抹掉|抹去|清掉|清除)"
_LAST = r"(?:刚才|刚刚|刚)?(?:画)?的?(?:上|最后|前|那)一?(?:笔|划|条线?|根线?)"
_STEP_NAME = r"(?:刚才|刚刚|上一?步|上一?次|最后一步|这一?步|这个|那个|前一步)"
_CHANGED = r"(?:操作|修改|改动|动作|步骤|画的)"
_LIKE_BEFORE = r"(?:原样|原来的?|之前的?|刚才的?)(?:样子|大小|位置)?"
_SHIFT = r"(?:移动|移|挪动|挪挪|挪|动|拉|拖|放|推|走|去|来)"
_PUT = r"(?:移动|移|挪动|挪|放|摆|搬|拖|弄|拿|调|画|靠)"

# -- English ------------------------------------------------------------------
_POLITE_EN = r"(?:(?:please|now|just|then|also|and|ok|okay|can you|could you|let's|i think|i want to|actually|it should be) )*"
_ENDING_EN = r"(?: (?:please|now|thanks|thank you|again))*"
_TARGET_EN = r"(?P<target>(?!make |get |turn )(?:(?!too |a bit|a little|slightly|much |to the|bigger|smaller|larger|over )[a-z' -]){1,40}?)"
_HOW = (r"(?:(?P<little>just a bit|just a little|a tiny bit|a touch|a tad|slightly)|(?P<lot>much|a lot|way|far)"
        r"|(?P<bit>a little bit|a bit more|a little more|a bit|a little|even|still|more|further))")
_WAY = r"(?P<way>up|down|left|right|higher|lower|upwards?|downwards?)"


def _zh(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"{_POLITE}(?:{pattern}){_ENDING}")


def _en(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"{_POLITE_EN}(?:{pattern}){_ENDING_EN}")


def _found(match: re.Match[str], name: str) -> str:
    return match.groupdict().get(name) or ""


def _scale(match: re.Match[str], grow: bool) -> float:
    if ratio := _found(match, "ratio"):
        # Speakers say "twice" and "once more" for the same doubling.
        factor = max(2.0, float(_NUMBERS.get(ratio, ratio)))
    elif _found(match, "half"):
        factor = 1.5 if grow else 2.0
    else:
        factor = 1.12 if _found(match, "little") else 1.6 if _found(match, "lot") else 1.25
    return factor if grow else 1 / factor


def _shift(match: re.Match[str], x: int, y: int) -> dict[str, float]:
    step = _SMALL_STEP if _found(match, "little") else (
        _LARGE_STEP if any(_found(match, key) for key in ("lot", "ratio", "half")) else _STEP)
    return {"right": x * step, "down": y * step}


def _spot(name: str) -> tuple[float | None, float | None]:
    """An edge or corner by name. Without one, the middle of the screen."""
    x = 0.0 if re.search("左|left", name) else 1.0 if re.search("右|right", name) else None
    y = 0.0 if re.search("上|顶|top|upper", name) else 1.0 if re.search("下|底|bottom|lower", name) else None
    return (x, y) if name else (0.5, 0.5)


def _undo(match: re.Match[str]) -> DrawingEdit:
    count = _found(match, "count")
    return DrawingEdit("undo", times=int(_NUMBERS.get(count, count) or 1))


def _resize(match: re.Match[str]) -> DrawingEdit:
    grow = _found(match, "size") in {"大", "放大", "扩大", "bigger", "larger", "enlarge", "scale up"}
    return DrawingEdit("reshape", _found(match, "target"), scale=_scale(match, grow))


def _wrong_size(match: re.Match[str]) -> DrawingEdit:
    grow = _found(match, "size") in {"小", "small", "tiny"} or _found(match, "lacks") in {"大", "big", "large"}
    return DrawingEdit("reshape", _found(match, "target"), scale=_scale(match, grow))


def _move(match: re.Match[str]) -> DrawingEdit:
    if side := _found(match, "side"):
        x, y = _SIDES[side]
    else:
        way = _found(match, "way")
        x = -1 if way == "left" else 1 if way == "right" else 0
        y = -1 if way.startswith(("高", "up", "high")) else 1 if way.startswith(("低", "down", "low")) else 0
    if match.re in _TOO_FAR:
        x, y = -x, -y
    return DrawingEdit("reshape", _found(match, "target"), **_shift(match, x, y))


def _place(match: re.Match[str]) -> DrawingEdit:
    return DrawingEdit("reshape", _found(match, "target"), place=_spot(_found(match, "spot")))


def _simple(op: str) -> Callable[[re.Match[str]], DrawingEdit]:
    return lambda match: DrawingEdit(op, _found(match, "target"))


_TOO_FAR = (
    _zh(rf"{_TARGET}(?:太|有点儿?|有些|过于)+(?:靠|偏)?{_SIDE}(?:边|面)?"),
    _zh(rf"{_TARGET}偏{_SIDE}(?:边|面)?"),
    _zh(rf"{_TARGET}(?:太|有点儿?|有些|偏|过于)+(?P<way>高|低)"),
    _en(rf"(?:{_TARGET_EN} is |it's )?(?:a bit |a little |way |far )?too (?:far )?(?:to the )?(?P<way>left|right|high|low)"),
)

_RULES_ZH: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], DrawingEdit]], ...] = (
    (_zh(rf"(?:撤[销消]|不要|{_ERASE}){_LAST}|把{_LAST}(?:撤[销消]|{_ERASE})"), _simple("last_mark")),
    (_zh(rf"撤[销消回](?:掉)?{_STEP_NAME}?的?{_CHANGED}?(?:(?P<count>[一两二三四五六七八九十]|\d)[步次])?"), _undo),
    (_zh(rf"取消(?:掉)?{_STEP_NAME}的?{_CHANGED}?|不要{_STEP_NAME}的?{_CHANGED}|退回去?|回退|退一步|(?:返回|退回|回到)?上一步"
         rf"|还原|(?:改|变|弄|调)回(?:来|去|{_LIKE_BEFORE})|恢复(?:成|到)?{_LIKE_BEFORE}"), _undo),
    (_zh(r"重做|恢复(?:回来|(?:刚才|刚刚)(?:的|那个)?(?:修改|操作|画)?)?|(?:取消|反|不要?)撤[销消]"), _simple("redo")),
    (_zh(rf"{_TARGET}(?:(?:放|变|调|弄|放大)到?最大|(?:铺|占|撑)满(?:整个)?(?:屏幕|桌面)?)"),
     lambda match: DrawingEdit("reshape", _found(match, "target"), scale=100.0)),
    (_zh(rf"{_TARGET}(?:太|有点儿?|有些|偏|过于)+(?P<size>大|小)"), _wrong_size),
    (_zh(rf"{_TARGET}不够(?P<lacks>大|小)"), _wrong_size),
    (_zh(rf"{_TARGET}(?P<size>大|小)了一?点"), _wrong_size),
    (_zh(rf"{_TARGET}{_MORE}(?P<size>放大|缩小|扩大){_AMOUNT}?"), _resize),
    (_zh(rf"(?P<size>放大|缩小|扩大){_NAME}{_AMOUNT}?"), _resize),
    # "The sun is big" asks for nothing. It takes an amount or a word for the change.
    (_zh(rf"{_TARGET}{_MORE}(?:变|放|调|弄|画|改|搞|整|做|加)(?:得|的|到|成)?{_MORE}(?P<size>大|小){_AMOUNT}?"), _resize),
    (_zh(rf"{_TARGET}{_MORE}(?P<size>大|小){_AMOUNT}"), _resize),
    (re.compile(rf"(?:再|更|要|还要)+(?P<size>大|小){_ENDING}"), _resize),
    *((pattern, _move) for pattern in _TOO_FAR[:3]),
    (_zh(rf"{_TARGET}{_MORE}{_PUT}(?:到|去|在|至)?(?:屏幕|荧幕|桌面|画面)?的?(?:最|正)?"
         r"(?:中间|中央|中心|正中|(?P<spot>[左右][上下](?:角|方|边)|[上下][左右](?:角|方|边)|[左右上下](?:边|面|方|侧|端)"
         r"|[顶底](?:部|端|上|下|边)?))(?:去|来|上|里)?"), _place),
    (_zh(rf"{_TARGET}{_MORE}居中"), _place),
    (_zh(rf"{_TARGET}{_MORE}{_SHIFT}?(?:往|向|朝|靠)正?{_SIDE}(?:边|面|方|侧)?{_MORE}{_SHIFT}?(?:一下)?{_AMOUNT}?(?:的?距离)?"), _move),
    (_zh(rf"{_TARGET}{_MORE}{_SIDE}(?:移动?|挪动?)(?:一下)?{_AMOUNT}?"), _move),
    (_zh(rf"{_TARGET}{_MORE}{_SIDE}(?:边|面|方|来|去)?{_AMOUNT}"), _move),
    (_zh(rf"{_TARGET}{_MORE}(?:放|调|移|弄|挪|摆|抬|升|降)?(?P<way>高|低){_AMOUNT}"), _move),
    (_zh(rf"(?:全部?|都|通通|统统)+{_ERASE}"), _simple("clear")),
    (_zh(rf"{_ERASE}(?P<target>.{{1,12}}?)?"), _simple("remove")),
    (_zh(rf"(?:把|将)(?P<target>.{{1,12}}?)(?:都|全部|给我)*{_ERASE}"), _simple("remove")),
    (re.compile(rf"{_POLITE}不要(?P<target>.{{1,12}}?)?了(?:吧|啊|哦)?"), _simple("remove")),
    (re.compile(rf"(?P<target>.{{1,12}}?)(?:我)?不要了(?:吧|啊|哦)?"), _simple("remove")),
)

_RULES_EN: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], DrawingEdit]], ...] = (
    (_en(r"(?:undo|remove|erase|delete) (?:the |that )?last (?:stroke|line|mark)"), _simple("last_mark")),
    (_en(r"(?:undo|revert)(?: (?:it|that|this|the last (?:change|step|edit|one|thing)))?(?: (?P<count>twice))?"
         r"|take (?:that|it) back|go back(?: (?:one|a) step)?|(?:put|change) it back(?: (?:to )?(?:how|the way) it was)?"), _undo),
    (_en(r"redo(?: (?:it|that|this))?|restore(?: (?:it|that|the drawing))?|bring (?:it|that|the drawing) back"), _simple("redo")),
    (_en(rf"(?:{_TARGET_EN} (?:is|looks) |it's |that's )?(?:a bit |a little |way |far )?too (?P<size>big|large|small|tiny)"), _wrong_size),
    (_en(rf"(?:{_TARGET_EN} is |it's )?not (?P<lacks>big|large|small) enough"), _wrong_size),
    (_en(rf"(?:make )?(?:{_TARGET_EN} )?twice (?:as big|the size)|double (?:the size|its size)"),
     lambda match: DrawingEdit("reshape", _found(match, "target"), scale=2.0)),
    (_en(rf"(?:make )?(?:{_TARGET_EN} )?half (?:as big|the size)"),
     lambda match: DrawingEdit("reshape", _found(match, "target"), scale=0.5)),
    (_en(rf"(?:(?:make|get|turn) )?(?:{_TARGET_EN} )?(?:{_HOW} )?(?P<size>bigger|larger|smaller|tinier)"), _resize),
    (_en(rf"(?:(?:make|get|turn) )?(?:{_TARGET_EN} )?(?P<size>bigger|larger|smaller|tinier) {_HOW}"), _resize),
    (_en(rf"(?P<size>enlarge|shrink|scale up|scale down)(?: {_TARGET_EN})?(?: {_HOW})?"), _resize),
    (_TOO_FAR[3], _move),
    (_en(rf"(?:move|put|bring|place|drag|slide)(?: {_TARGET_EN})?(?: over)? (?:to|in|into|at|on) (?:the )?"
         r"(?:cent(?:er|re)|middle|(?P<spot>(?:top|upper|bottom|lower)[ -](?:left|right)(?: corner)?"
         r"|(?:left|right|top|bottom) (?:side|edge)|top|bottom))(?: of (?:the |my )?(?:screen|desktop))?"), _place),
    (_en(rf"cent(?:er|re) {_TARGET_EN}"), _place),
    (_en(rf"(?:move|shift|nudge|push|slide|drag|bring)(?: {_TARGET_EN})?(?: over)?(?: to the)? {_WAY}(?: {_HOW})?"), _move),
    (_en(rf"(?:move|shift|nudge|push|slide|drag|bring)(?: {_TARGET_EN})? {_HOW}(?: over)?(?: to the)? {_WAY}"), _move),
    (_en(rf"{_HOW} (?:to the )?{_WAY}"), _move),
    (_en(rf"(?:to the )?{_WAY} {_HOW}"), _move),
    (_en(r"to the (?P<way>left|right)"), _move),
    # A bare "right" is more often agreement than a direction.
    (_en(r"(?P<way>higher|lower|up|down|left)"), _move),
    (_en(rf"(?:remove|delete|erase|get rid of|take away|wipe)(?: {_TARGET_EN})?"), _simple("remove")),
)

_KEEP = re.compile(
    r"(?:嗯|哦|好的?|可以|行|对的?|不错|挺好|很好|太好|太棒|真棒|很棒|完美|真?好看|很好看|真?漂亮|很漂亮|就这样|这样就好|这样就行|"
    r"没问题|我?喜欢|谢谢你?|多谢|辛苦)(?:吧|了|呀|啊|的|哦|嘛)*(?:(?:嗯|好的?|可以|不错|很好|就这样|谢谢你?)(?:吧|了|呀|啊|的|哦)*)*"
    r"|(?:(?:ok|okay|yes|yeah|right|all right|alright|sure|good|great|nice|perfect|lovely|beautiful|cool|awesome|wow|thanks|thank you|looks (?:good|great|nice)|"
    r"(?:that's|it's|that is|this is) (?:it|good|great|fine|nice|perfect|lovely)|i (?:like|love) (?:it|that|this))(?: |$))+",
)


# "Bigger, please" and "好的，大一点" ask for one thing.
_ASIDE = re.compile(rf"(?:please|now|can you|could you|{_POLITE}{_ENDING})")
_EVERYTHING = re.compile(r"全部|所有|它们|\b(?:all|everything|them)\b")


def _words(text: str) -> str:
    return _withdrawal_words(text.translate(_SIMPLIFIED)).lower()


def _parse_one(words: str) -> DrawingEdit | None:
    rules = _RULES_ZH if re.search(r"[\u4e00-\u9fff]", words) else _RULES_EN
    for pattern, build in rules:
        if match := pattern.fullmatch(words):
            return build(match)
    return None


def _parse_all(text: str) -> tuple[DrawingEdit, ...]:
    """Read one or several edits. Return nothing unless every part of the request is one."""
    edits: list[DrawingEdit] = []
    for part in filter(None, map(_words, _SEPARATOR.split(_without_hesitation(text)))):
        if _ASIDE.fullmatch(part) or _KEEP.fullmatch(part):
            continue
        found = _parse_one(part)
        pair: tuple[DrawingEdit, ...] = (found,) if found else ()
        if not pair and re.search(r"[\u4e00-\u9fff]", part):
            # Two edits can follow each other without a pause. A cut inside a word leaves a scrap as a name.
            pair = min((
                (first, second) for i in range(2, min(len(part), 24) - 1)
                if (first := _parse_one(part[:i])) and (second := _parse_one(part[i:]))
            ), key=lambda both: len(both[0].target) + len(both[1].target), default=())
        if not pair:
            return ()
        for edit in pair:
            # "Make the sun bigger, then to the right" names it once.
            if not edit.target and edits and edits[-1].target and edit.op in {"reshape", "remove"}:
                edit = replace(edit, target=edits[-1].target)
            if edit.op == "remove" and _EVERYTHING.search(edit.target):
                edit = DrawingEdit("clear")
            edits.append(edit)
    return tuple(edits)


def parse_drawing_edits(text: str) -> tuple[DrawingEdit, ...]:
    return (DrawingEdit("keep"),) if _KEEP.fullmatch(_words(text)) else _parse_all(text)


def _misheard(text: str) -> str:
    text = text.translate(_SIMPLIFIED)
    for pattern, meant in _MISHEARD:
        text = pattern.sub(meant, text)
    return text


# -- which drawing ------------------------------------------------------------
_DRAWING_ITSELF = re.compile(
    r"(?:它们?|他们?|她们?|这|那|整|全|个|幅|张|只|朵|条|些|部|都|所有|的|画|图片|图案|图形|图|画面|东西|刚才|刚刚|刚|我|你|之前|上面|屏幕上|桌面上|好|完)+"
    r"|(?:(?:the|this|that|my|your|whole|entire|all|of|it|them|everything|thing|one|drawing|sketch|picture|image|doodle|size)(?: |$))+",
)
_OWNER = re.compile(r"^(?:(?:我|你)?(?:刚才|刚刚|刚|之前|上次)?(?:画|添)?(?:好|完)?的|(?:这|那)(?:个|只|朵|条|张|幅|棵|颗|些)?|整个|刚才|刚刚)+"
                    r"|^(?:(?:the|this|that|my|your|whole) )+")
_DRAW_VERB = re.compile(r"(?:画|绘制|描绘|涂鸦)(?:上|出|一下)?|\b(?:draw|sketch|doodle|paint)\b(?: me)?", re.I)
_COUNT = re.compile(
    r"^(?:(?:[一两二三四五六七八九十几半]|\d+)(?:个|只|朵|条|张|幅|棵|颗|座|匹|头|辆|架|艘|片|根|把|栋|间|位|名|件|支|枝|束|群|对|双|圈|轮|道|滴)?"
    r"|个|只|朵|条|张|幅|棵|颗|辆)|^(?:(?:a|an|the|some|one|two|three|four|five|\d+|little|small|big|large|simple|cute) )+",
)


def drawing_names(request: str) -> tuple[str, ...]:
    """The things a request asked to draw, such as "sun" and "cloud"."""
    text = request.translate(_SIMPLIFIED).lower()
    verb = _DRAW_VERB.search(text)
    rest = text[verb.end():] if verb else text
    rest = re.split(r"[，,。.！!？?；;\n]|(?<=.)(?:在|放在|位于|并|然后|要|用)|\s(?:in|on|at|with|wearing|using|near|next to|under|over)\s", rest)[0]
    names = []
    for part in re.split(r"和|与|跟|还有|以及|、|\sand\s", rest):
        name = part.strip().rsplit("的", 1)[-1]
        name = _COUNT.sub("", name).strip()
        if name:
            names.append(name)
    return tuple(names)


def find_drawing(target: str, drawings: list[tuple[int, str]]) -> tuple[int, bool] | None:
    """The drawing that a target names, and whether it means all of it rather than a part."""
    target = _OWNER.sub("", target.strip())
    if not target:
        return (drawings[-1][0], True) if drawings else None
    for number, request in reversed(drawings):
        names = drawing_names(request)
        if len(names) == 1 and (names[0].endswith(target) or target.endswith(names[0])):
            return number, True
    for number, request in reversed(drawings):
        if target in request.translate(_SIMPLIFIED).lower() or any(name in target for name in drawing_names(request)):
            return number, False
    return None


# -- what stays with the rest of the application ------------------------------
_COMPUTER = re.compile(
    r"窗口|标签页?|浏览器|网页|网站|音量|声音|亮度|文件|文档|邮件|微信|消息|短信|照片|视频|音乐|歌曲|截图|截屏|录屏|滚动|翻页|翻到|"
    r"搜索|搜一下|查|找一下|播放|暂停|关闭|关掉|退出|最小化|最大化|全屏|保存|发送|发给|回复|复制|粘贴|剪切|全选|下载|上传|安装|设置|日历|"
    r"备忘录|计算|记事本|终端|应用|软件|程序|闹钟|提醒|天气|新闻|地图|蓝牙|无线|登录|提交|按钮|菜单|输入|光标|鼠标|键盘|字体|"
    r"写(?![上字个着在])|翻译|总结|预订|订票|打电话|朗读|读一下|念一下|告诉我|介绍|解释|新建|创建|打印|切换|"
    r"[上下]一(?:页|首|集|个|关)|重启|关机|锁屏|垃圾桶|回收站|"
    r"\b(?:windows?|tabs?|browser|website|web ?page|volume|sound|brightness|files?|folders?|documents?|e?mails?|messages?|photos?|"
    r"videos?|music|songs?|screenshot|scroll|search|play|pause|close|quit|minimi[sz]e|maximi[sz]e|full ?screen|save|send|reply|"
    r"copy|paste|select all|download|upload|install|settings?|calendar|notes?|calculator|terminal|apps?|applications?|reminders?|"
    r"weather|news|maps?|bluetooth|wi-?fi|log ?in|submit|buttons?|menu|cursor|mouse|keyboard|fonts?|type|write|translate|"
    r"summari[sz]e|tell me|explain|calculate|find|look up|print|switch|next(?! to)|previous|restart|lock|trash|recycle bin)\b",
    re.I,
)
# Verbs that open a request to operate the computer. Inside a sentence they can describe the drawing.
_OPERATES = re.compile(
    rf"{_POLITE}(?:点(?:一下|击|开|选|那|这|它|确|取|第|[上下]面)|按(?!比例|照|原)|选(?:中|择|第|这|那|它)|"
    r"(?:往|向)?[上下左右]?滑|拖(?:到|动|拽)|切到|进入|启动|运行|刷新|录(?!上)|打字|接听|开(?:启|始(?!画|加|添|涂)|灯))"
    rf"|{_POLITE_EN}(?:press|tap|click|swipe|select|hit|go to|type|launch|run|refresh|record|start(?! over)|hold|drag)\b",
    re.I,
)
_QUESTION = re.compile(
    r"[?？]\s*$|吗[。.\s]*$|什么|怎么|为什么|几点|多少|谁|哪里|哪儿|在哪|^\s*(?:what|how|why|when|who|where|which|is|are|do|does|did)\b", re.I,
)
_ALTERS = re.compile(
    r"换成|换个|改|变[成得大小]|涂|颜色|擦|去掉|拿掉|删|加上|加[一两几个点]|添|补|画|歪|移|挪|[大小粗细高低]一?点|"
    r"\b(?:make|change|turn|erase|remove|delete|add|recolor|colou?r|paint|move|give|fix|draw|put|bigger|smaller|thicker|thinner)\b", re.I,
)
# Without a named drawing, look for a visual change or a request to edit a detail.
# Generic verbs such as "make", "give" and "change" also begin unrelated tasks.
_VISUAL_EDIT = re.compile(
    r"重画|补画|画[上得成]|描边|上色|涂|擦[掉除]|点上|[加添](?:上|个|点|[一两几][只顶根个朵条])|歪|"
    r"[往向朝][左右上下](?:移|挪|滑)|[换改变调](?:[成为个].{0,5}色|整?颜色)|[变调加][粗细长短]|"
    r"[大小粗细高低圆长短宽窄深浅亮暗红黄绿蓝]一?[点些]|"
    r"\b(?:redraw|recolou?r|paint|erase|rounder|bigger|smaller|thicker|thinner|darker|lighter|brighter|"
    r"(?:give|move) (?:it|them)|(?:remove|delete) its|add (?:an?|one|two|some)|"
    r"(?:make|turn|change) .{1,32} (?:red|orange|yellow|green|blue|purple|pink|black|white|gr[ae]y|smile|round))\b",
)
_ADDS = re.compile(r"加|添|补|多画|再画|\b(?:add|give|draw|put)\b", re.I)


def adds_to_drawing(text: str) -> bool:
    return bool(_ADDS.search(text))


def drawing_request(
    text: str, drawings: list[tuple[int, str]], *, recent: bool, spoken: bool = False,
) -> DrawingRequest | None:
    """Decide what a request means while finished drawings are on the screen.

    ``recent`` is true shortly after a drawing or a change. Then a short request such as "bigger"
    or "undo" means the drawing. Otherwise the request has to name what was drawn, since the
    same words can be meant for the application in front. Return None to leave the request alone.
    """
    if not recent and not drawings:
        return None
    last = drawings[-1][0] if drawings else 0

    def resolve(edit: DrawingEdit) -> tuple[int, bool] | None:
        if edit.op in {"undo", "redo", "keep", "clear"}:
            return (last, True) if recent else None
        if edit.target and not _DRAWING_ITSELF.fullmatch(edit.target):
            return find_drawing(edit.target, drawings)
        return (last, True) if recent else None

    unsure = 0
    for words in dict.fromkeys((text, _misheard(text)) if recent and spoken else (text,)):
        edits = parse_drawing_edits(words)
        if not edits or names_the_desktop(text):
            continue
        targets = [resolve(edit) for edit in edits]
        if all(targets):
            number = targets[0][0]
            if all(target == (number, True) for target in targets):
                return DrawingRequest(number, edits)
            unsure = unsure or number
    if not drawings or names_the_desktop(text) or standalone_withdrawal(text) or _QUESTION.search(text):
        return None
    rest = _LITERAL.sub("\ufffc", text).translate(_SIMPLIFIED).lower()
    named = 0
    for number, request in reversed(drawings):
        for name in drawing_names(request):
            if name in rest:
                named = named or number
                rest = rest.replace(name, "")
    # A keyboard that was drawn is not the one on the desk.
    if _COMPUTER.search(rest) or _OPERATES.match(rest.strip()):
        return None
    if unsure or (named and _ALTERS.search(rest)) or (recent and _VISUAL_EDIT.search(rest)):
        return DrawingRequest(unsure or named or last)
    return None
