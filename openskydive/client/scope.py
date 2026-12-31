"""Client-owned task scope. Only user input can mark a task read-only."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ..actions import Action
from ..drawing import drawing_instructions
from ..safety import downgrade_for_guide

# The stock A abstention carries no question a user can answer in scope.
STEP_ABSTENTION = "Please clarify the next step or identify a visible target."

# Speech often opens with a hesitation. It must not change what the request permits.
# Words that can also start a sentence count only before a pause.
_HESITATION = re.compile(
    r"\s*(?:(?:[嗯呃啊哦唔诶欸]+|(?:um+|uh+|erm*|hmm+)\b|(?:well|okay|ok|so|hey)(?=[\s,，])|(?:那个|就是|好的?)(?=[,，、…]))"
    r"[\s,，、.。…]*)+",
    re.I,
)


def _without_hesitation(text: str) -> str:
    opening = _HESITATION.match(text)
    return text[opening.end():] if opening else text


_END_DRAWING = re.compile(
    r"(?:请|你|先)*(?:(?:退出|离开|结束|关闭|切出)(?:画画|绘画|绘图|画图|涂鸦|标注|桌面标注)模式|"
    r"(?:停止|结束|取消|别再|别|不再|不要再|不要|不用|不)(?:画画?|绘画|绘图|画图|涂鸦))(?:吧|了)?"
    r"|(?:please )?(?:(?:exit|leave|close|end) (?:the )?(?:draw|drawing|sketch|annotation) mode|stop drawing)(?: please)?",
    re.I,
)


_WITHDRAWAL = re.compile(
    r"(?:(?:please|just|now|no|wait) )*(?:(?:stop+|cancel+|halt|pause|freeze|abort|wait)"
    r"(?: it| (?:right )?now| what you(?: are|'re) doing| (?:typing|clicking|moving|working)|"
    r" (?:(?:my|this|the) )?(?:current )?(?:task|operation|action|request))?|no|hold on|never ?mind|"
    r"(?:don't|do not) (?:click|move|continue|type|press)|(?:i'll|i will|let me) take over|"
    r"i(?:'m| am) taking over)(?: please)?|"
    r"(?:[请請]|你|先|快|[赶趕][紧緊]|[马馬]上|等下|等等|不[对對])*(?:停+(?:止|下(?:[来來])?|一下|手)?|[暂暫]停一下|"
    r"(?:停止|[暂暫]停|取消)(?:(?:[这這][个個]|[当當]前的?)?(?:任[务務]|操作|[请請]求|[输輸]入|[点點][击擊]|[执執]行))?|"
    r"算了|到此[为為]止|(?:[别別]|不要)(?:再)?(?:[动動]|[点點]|按|[点點][击擊]|操作|[输輸]入|[继繼][续續])|不要|不用|不[对對]|"
    r"我(?:自己)?[来來](?:接管|操作)?|我接管|[让讓]我[来來]|等一下|等等|等[会會][儿兒]?)(?:吧|了)?",
    re.I,
)


def _withdrawal_words(text: str) -> str:
    text = _without_hesitation(text or "")
    if not text or len(text) > 100:
        return ""
    words = re.sub(r"[\s，,。.！!？?、；;…\ufe50\ufe51\ufe52\ufe54\ufe56\ufe57]+", " ", text.replace("’", "'")).strip()
    if re.search(r"[\u4e00-\u9fff]", words):
        words = words.replace(" ", "")
    return words


def clear_annotations_requested(text: str) -> bool:
    """Accept only an explicit request to clear the local overlay."""
    return bool(re.fullmatch(
        r"(?:请|帮我|先)*(?:清除|清空|清掉|擦掉)(?:屏幕上|桌面上|当前|所有|全部|的)*(?:标注|画迹|笔迹|涂鸦)"
        r"|(?:please )?(?:clear|erase) (?:all |the |my )?(?:annotations|overlay marks|drawings)",
        _withdrawal_words(text), re.I,
    ))


_CLOSE = r"[关關](?:[闭閉]|掉)"
_DISMISS = rf"(?:{_CLOSE}|清除|清掉|清空|[隐隱]藏|移除)"
_ANSWER = (
    r"(?:(?:屏幕|螢幕|桌面)上的?)?(?:(?:所有|全部|[这這那]些|[刚剛]才|上一[条條]|[这這那][个個段条條])的?)?"
    r"(?:(?:回答|回[复覆]|答[复覆]|答案|翻[译譯](?:[结結]果)?|[译譯]文)(?:卡片)?|文字卡片)"
)
# Clearing plain text can refer to a selection in the foreground application.
_TEXT = r"(?:(?:屏幕|螢幕|桌面)上的?|[这這那]段|[刚剛]才的|所有|全部|[这這那]些)?文字"
_DISMISS_ANSWER = re.compile(
    rf"(?:[请請]|[帮幫]我|麻[烦煩]|你|先)*(?:{_DISMISS}(?:一下)?{_ANSWER}|把{_ANSWER}(?:都|全部)?{_DISMISS}"
    rf"|{_CLOSE}{_TEXT}|把{_TEXT}{_CLOSE})(?:吧|了)?"
    r"|(?:please )?(?:close|dismiss|hide|clear|remove) "
    r"(?:(?:the |this |that |your )?(?:last |latest )?(?:(?:answer|reply|translation)(?: card)?|text card)"
    r"|all (?:the |your )?(?:answers|replies|translations|answer cards|text cards))(?: please)?",
    re.I,
)


def answer_dismissal(text: str) -> Literal["last", "all"] | None:
    """Only a standalone request naming an answer can dismiss a desktop card."""
    words = _withdrawal_words(text)
    if not _DISMISS_ANSWER.fullmatch(words):
        return None
    return "all" if re.search(r"\ball\b|清空|所有|全部|都|[这這那]些", words, re.I) else "last"


_DRAWN = r"(?:(?:[画畫]|[图圖][画畫]|涂鸦|塗鴉|标注|標註|[画畫]迹|[笔筆]迹)(?:的(?:东西|東西|[内內]容))?)"
_ON_SCREEN = (r"(?:(?:屏幕|螢幕|桌面)(?:上|里|裡)?面?|[当當]前|所有|全部|[这這那](?:些|[个個]|幅|[张張])?|"
              r"[刚剛](?:才|[刚剛])|之前|[画畫]好|的)*")
_CLEAR = r"(?:清除|清空|清掉|清屏|擦掉|擦除|擦干[净淨])"
_REMOVE = r"(?:去掉|拿掉|[删刪]掉|[删刪]除)"
_EVERY = r"(?:都|全部?|[给給]我)*"
# "Remove" must name the drawing, since on its own it can mean a file or a selection.
_CLEAR_DRAWING = re.compile(
    rf"(?:[请請]|麻[烦煩]|[帮幫]我|你|先|[现現]在)*(?:{_CLEAR}(?:一下)?(?:它[们們]?|{_ON_SCREEN}{_DRAWN}?)"
    rf"|{_REMOVE}{_ON_SCREEN}{_DRAWN}"
    rf"|把(?:它[们們]?|{_ON_SCREEN}{_DRAWN}?){_EVERY}{_CLEAR}|把{_ON_SCREEN}{_DRAWN}{_EVERY}{_REMOVE})(?:吧|了)?"
    r"|(?:(?:please|now|just) )*(?:(?:clear|erase|wipe)(?: (?:it|that|this|them|everything|all))?"
    r"|(?:clear|erase|wipe|remove|delete) (?:(?:all|of|the|my|your|this|that|these|those) )*"
    r"(?:screen|overlay|drawings?|sketch(?:es)?|doodles?|marks|annotations?)"
    r"(?: (?:off|from|on) (?:the |my )?(?:screen|desktop))?)(?: please| now)?",
    re.I,
)


def clear_drawing_requested(text: str) -> bool:
    """Accept a short request to clear. Use it only while a drawing is on the screen,
    because a bare "clear" otherwise belongs to the application in front."""
    return bool(_CLEAR_DRAWING.fullmatch(_withdrawal_words(text)))


def drawing_withdrawal(text: str) -> bool:
    """Match a complete instruction, preserving corrections such as 'don't draw the stem'."""
    return bool(_END_DRAWING.fullmatch(_withdrawal_words(text)))


def standalone_withdrawal(text: str) -> bool:
    """Recognize a complete withdrawal without extracting commands from a label or quoted value."""
    words = _withdrawal_words(text)
    return bool(_WITHDRAWAL.fullmatch(words) or _END_DRAWING.fullmatch(words))


# Paired quotes delimit a literal label or value. Apostrophes in words belong to the word.
_LITERAL = re.compile(
    r'''"(?:[^"\\\r\n]|\\[^\r\n])*"|“[^”\r\n]*”|「[^」\r\n]*」|『[^』\r\n]*』'''
    r"|‘(?:[^’\r\n]|(?<=[a-zA-Z])’(?=[a-zA-Z]))*(?:(?<![a-zA-Z])’|’(?![a-zA-Z]))"
    r"|(?<![a-zA-Z0-9])'(?:[^'\r\n]|(?<=[a-zA-Z])'(?=[a-zA-Z]))*(?:(?<![a-zA-Z])'|'(?![a-zA-Z]))"
)
_MARK = (
    r"定位(?:一下)?(?:$|(?=[\s，。！？\ufffc]|.+(?:图标|按钮|位置)))|"
    r"\blocate\b|"
    r"标记(?![^。！？\n]{0,40}(?:为|成|已读|未读|星标|完成))|标一下|"
    r"\bmark\b(?![^\n]{0,60}\b(?:as|read|unread|complete|done|spam)\b)"
)
_WHERE_ZH = r"(?:在哪(?:里|儿|个位置)?|在什么位置)(?:呢|呀|啊)?[？?。！!\s]*$"
_WHERE_EN = r"where (?:is|are)|where's"
_POINT_EN = r"point (?:out|to|(?:an? )?arrows? (?:at|to))"
_LOCATION_QUESTION = re.compile(rf"{_WHERE_ZH}|\b(?:{_WHERE_EN})\b", re.I)
_TEXT_ONLY = re.compile(r"只(?:用|要|需)?(?:文字|口头|描述|告诉我)|\b(?:text only|verbally|in words)\b", re.I)
_ZH_PROHIBITION = (
    r"(?:[别別]|不要|不[许許]|不必|禁止|[请請]勿)\s*(?:再\s*)?"
    r"(?:(?:去|[帮幫]我|直接|[实實][际際])\s*)?"
)
_READ_ONLY = re.compile(
    rf"^(?:(?:[请請]|你|麻[烦煩]|先)\s*)*{_ZH_PROHIBITION}(?:[点點]|按)"
    rf"|{_ZH_PROHIBITION}(?:[点點][击擊]|[点點]按|操作|[动動]鼠[标標]|[输輸]入|[键鍵]入|修改|[执執]行)"
    r"|^(?:please\s+)?(?:do not|don['’]t|never)\s+(?:actually\s+)?(?:press|hit|tap|enter|input)\b"
    r"|^(?:(?:请|麻烦|帮我|只需|只要|只|你能|能不能|给我|在屏幕上)\s*)*"
    rf"(?:(?:把|将).{{1,100}}?)?(?:{_MARK}|标注|标出|圈出|圈一下|圈起来|圈住|指出|指给我看|指一下|告诉我.{{0,100}}在哪|高亮|只读)"
    rf"|{_WHERE_ZH}"
    r"|^(?:(?:please|just|only|can you|could you)\s+)*"
    rf"(?:{_MARK}|annotate|highlight|{_POINT_EN}|circle|show me where|{_WHERE_EN}|read[ -]only)\b"
    r"|\b(?:do not|don['’]t|never|without)\s+(?:actually\s+)?(?:click|type|move|interact|operate|edit)\w*\b",
    re.IGNORECASE,
)

_REPAIR = re.compile(
    r"(?:等等|等一下|等一等|不[对對]|说错了|改成|改为|换成|更正为|算了|还是"
    r"|\b(?:wait|no|actually|instead|on second thought|i mean|make that|change (?:it|that) to)\b)"
    r"[\s，。！？、；：,.!?:;…—\ufe50\ufe51\ufe52\ufe54\ufe56\ufe57-]*",
    re.I,
)

# Display intent only. This does not grant permission to operate the desktop.
# Match an instruction at the start of a clause so that a button or app named
# "Translate" does not turn an ordinary click into a request for a translation.
_ANSWER_CLAUSE = re.compile(r"[,，。！？!?；;\n]+|\.\s+|[后後]|接着|(?<![要用别別])再|[并並]且?|\b(?:and|then)\b", re.I)
_ANSWER_PREFIX = re.compile(
    r"^(?:(?:[请請]|麻[烦煩]|[帮幫][我忙]|[给給]我|我想让你|你能不能|能不能|可以|你能|你|现在|先|只要|直接|顺便|用[中英]文)\s*|"
    r"(?:please|just|can you|could you|would you|help me)\s+)*", re.I,
)
_ANSWER_WORK = re.compile(
    r"(?:(?:把|[将將]|[这這那][个個段些篇张張份条條页頁]).{1,100}?)?"
    r"(?:翻[译譯](?!软件|工具|按钮)|[译譯](?:成|[为為])|[转轉]成[中英日法德韩]文|[总總][结結]|概括|[归歸][纳納]|"
    r"查看|查一下|查[询詢]|[检檢]查|看一?[看下]|[读讀](?:取|一下|出)|[识識][别別]|提取|摘[录錄]|"
    r"分析|解[释釋]|解[读讀]|比[较較]|[对對]比|[计計]算(?!器)|算一下|[润潤]色|改[写寫]|[简簡]述|描述|"
    r"告[诉訴]我|我想知道|[说說]明|列出|回答|用文字|[写寫](?:一段|一篇|一首|一封))"
    r"|\b(?:translate|summari[sz]e|explain|describe|read|inspect|review|extract|transcribe|compare|"
    r"analy[sz]e|calculate|count|polish|rewrite|list|tell me|give me (?:a |the )?(?:summary|translation)|"
    r"check (?:if|whether|what|how|(?:the |this )?(?:screen|page|document|window|status))|"
    r"what|who|where|which|how|why|when|is|are|does|did)\b", re.I,
)
_ANSWER_QUESTION = re.compile(r"[什怎][么麼]|多少|[几幾][个個点點]|哪[个個里裡儿兒些]|[谁誰]|是否|有[没沒]有|等于几")


def requests_text_answer(text: str) -> bool:
    """Look for a requested written result, including after a navigation step."""
    request = _without_hesitation(_LITERAL.sub("\ufffc", text.strip()))
    for clause in _ANSWER_CLAUSE.split(request):
        clause = clause.strip()
        if repair := _REPAIR.match(clause):
            clause = clause[repair.end():]
        clause = _ANSWER_PREFIX.sub("", clause)
        if _ANSWER_WORK.match(clause) or _TEXT_ONLY.match(clause) or _LOCATION_QUESTION.search(clause):
            return True
        if (_ANSWER_QUESTION.search(clause) and not _DESKTOP_REQUEST.match(clause)
                and not re.search(r"[输輸]入|[键鍵]入|^按", clause)):
            return True
    return False


_LOCATE = re.compile(
    rf"{_MARK}|指出|指给我看|指一下|圈出|圈一下|圈起来|圈住|标出|标注|高亮|\b({_POINT_EN}|annotate|highlight|circle|show me where)\b",
    re.I,
)
_MULTIPLE = re.compile(r"和|[两二三四五六七八九十2-9]个|多个|所有|各个|分别|然后|再|并且|都|、|\b(and|then|both|each|all|every|icons|buttons|items)\b", re.I)
_GROUP_TARGETS = re.compile(
    r"和|[两二三四五六七八九十2-9]个|多个|所有|各个|分别|都|、|\b(?:and|both|each|all|every|icons|buttons|items)\b", re.I,
)
_CANCEL_MARK = re.compile(
    r"(?:跳过|取消|不用|无需|别|不要|停止)(?:再)?(?:定位|标记|标一下|标注|高亮|圈出|标出)"
    r"|\b(?:skip|cancel|stop|no|don't|do not)\s+(?:(?:the|that|any)\s+)?"
    r"(?:annotations?|annotating|annotate|mark|marking|highlights?|highlighting)\b",
    re.I,
)
_DRAW_REQUEST = re.compile(
    r"^(?:(?:呃|嗯|好|现在|请|你|能不能|能|可以|我想(?:让你)?|麻烦|给我|帮我|直接|用画笔|再|开始|"
    r"(?:不够|太)[^，,。！？\s]{1,6}[，,]\s*(?=你?再画)|"
    r"在?(?:这个|当前|我的)?(?:屏幕|桌面|浮层|覆盖层)(?:上|中间|中央|中心|左侧|右侧|[左右][上下]角)?)[\s，,]*)*"
    r"(?:画(?!图(?:软件|应用|程序|工具|板|中|里)|布|面|质)|"
    r"绘画|绘图|绘制|描绘|涂鸦|(?:进入|切换到|开启)(?:画画|绘画|绘图|画图|涂鸦|标注|桌面标注)模式)"
    r"|^(?:(?:please|just|can you|could you|on (?:the |my )?(?:screen|desktop|overlay))[, ]+)*"
    r"(?:(?:enter|start|switch to) (?:the )?(?:draw|drawing|sketch|annotation) mode|"
    r"(?:draw|sketch|doodle|paint)\b(?!\s+(?:attention|up|a conclusion|the line between|settings|preferences)\b))",
    re.I,
)
_DRAW_IN_APP = re.compile(
    r"画图(?:软件|工具|程序|应用)|在(?:这[张个份]|当前的?|打开的)?(?:画图|文件|文档|网页|图片|照片|软件|应用|白板|画布)|"
    r"\b(?:in|using|with|on|inside)\s+(?:(?:an?|the|my|this|current)\s+)*"
    r"(?:mspaint|ms paint|paint|photoshop|illustrator|word|excel|powerpoint|figma|document|file|photo|image|app|"
    r"browser|editor|web ?page|whiteboard|canvas)\b",
    re.I,
)

# Recognize explicit follow-ups without reopening an unrelated or expired overlay.
_RESUME_DRAWING = re.compile(
    r"^(?:(?:请|帮我|给我|麻烦|你|现在)[，, ]*)*(?:继续(?:画|绘制|涂鸦)|"
    r"(?:给|在|把)?(?:刚才|刚刚|之前|上次|上一张).{0,24}?(?:添上|加上?|补画|再画|补上|续画)|"
    r"(?:再|接着)(?:加|添|补画|画上))"
    r"|^(?:please )?(?:continue (?:the |my )?(?:drawing|sketch)|"
    r"add .{1,60} to (?:the |my |our |that )?(?:previous |last |earlier )?(?:drawing|sketch))\b",
    re.I,
)


def drawing_followup(text: str) -> bool:
    request = _without_hesitation(_LITERAL.sub("\ufffc", text.strip()))
    return bool(_RESUME_DRAWING.search(request) and not _DRAW_IN_APP.search(request))


def names_the_desktop(text: str) -> bool:
    """Whether the request opens with an operation on the desktop or names an application to draw in."""
    request = _without_hesitation(_LITERAL.sub("\ufffc", text.strip()))
    return bool(_DESKTOP_REQUEST.search(request) or _DRAW_IN_APP.search(request))


# Distinguish a mark on a control from a free sketch.
_DRAW_MARK = re.compile(
    r"(?:画|绘制).{0,36}?(?:指向(?![上下左右东南西北])|圈住|圈出|标出|标记|框住|框出|标注|高亮|圈起来|框起来)"
    r"|(?:在|给|把|围绕).{0,48}?(?:按钮|图标|菜单|窗口|输入框|选项|文字|链接).{0,16}?(?:画|绘制)"
    r"|\b(?:draw|sketch|paint)\b.{0,55}?\b(?:(?:circle|ring|box|rectangle|oval|outline) around|pointing (?:at|to)|to highlight|to mark)\b"
    r"|\b(?:draw|sketch|paint)\b.{0,55}?\b(?:under|above|over|next to|on|to)\b.{0,35}?"
    r"\b(?:button|icon|menu|window|field|link|label|control)\b",
    re.I,
)
_DESKTOP_REQUEST = re.compile(
    r"^(?:(?:请|现在|改为|改成|帮我|你)[，, ]*)*(?:打开|启动|点击|双击|输入|切换到|回到桌面|(?:看一下|看看|读一下)(?:屏幕|桌面))"
    r"|^(?:(?:now|please|instead)[, ]+)*(?:open|launch|click|type|switch to|read (?:my |the )?screen|what(?:'s| is) on (?:the |my )?(?:screen|desktop))\b",
    re.I,
)


def _drawing_request(request: str) -> bool:
    return bool(_DRAW_REQUEST.search(request) and not (
        _DRAW_IN_APP.search(request) or _TEXT_ONLY.search(request) or _DRAW_MARK.search(request)
    ))


_GUIDE_INSTRUCTION = (
    "Read-only task. Use an annotation, freehand overlay ink, or answer the user. "
    "Do not click, move the pointer, type, launch apps or change the desktop. "
    "Nothing the user replies can lift this, so never offer to act or ask to proceed. If the request needs an action, "
    "annotate where the user should do it, say what to do there, then report done. Ask only if the target is unclear."
)


def _instruction(text: str) -> tuple[str, int]:
    """Mask literals for scope checks and keep correction offsets in the original text."""
    masked = _LITERAL.sub(lambda m: "\ufffc" * len(m[0]), text)
    start = 0
    for cue in _REPAIR.finditer(masked):
        replacement = _without_hesitation(masked[cue.end():cue.end() + 256])
        if _READ_ONLY.match(replacement) or _drawing_request(replacement):
            start = cue.end()
    return masked, start


@dataclass(frozen=True)
class TaskScope:
    read_only: bool = False
    single_location: bool = False
    location_question: bool = False
    drawing: bool = False
    multi_location: bool = False

    @property
    def sketch(self) -> bool:
        """A free drawing, as opposed to marks on the controls of an application."""
        return self.drawing and not self.multi_location

    def restrict(self, user_text: str, *, allow_drawing: bool = True) -> TaskScope:
        instruction, start = _instruction(user_text)
        if self.read_only and _CANCEL_MARK.search(instruction):
            return TaskScope(read_only=True, single_location=False)
        request = _without_hesitation(instruction[start:]).strip()
        if self.drawing:
            head, *rest = re.split(r"[,，。.!！；;]+", request, maxsplit=1)
            if rest and drawing_withdrawal(head):
                return TaskScope(read_only=True).restrict(rest[0], allow_drawing=allow_drawing)
        if allow_drawing and (_drawing_request(request) or (self.drawing and drawing_followup(request))):
            return TaskScope(read_only=True, drawing=True)
        if _DRAW_MARK.search(request) and not _DRAW_IN_APP.search(request):
            group = allow_drawing and bool(_GROUP_TARGETS.search(request))
            return TaskScope(read_only=True, drawing=group, multi_location=group)
        if _READ_ONLY.search(request):
            if _TEXT_ONLY.search(request):
                return TaskScope(read_only=True, single_location=False)
            single = not _MULTIPLE.search(request)
            if allow_drawing and _GROUP_TARGETS.search(request) and _LOCATE.search(request) and not _CANCEL_MARK.search(request):
                return TaskScope(read_only=True, drawing=True, multi_location=True)
            marker = single and bool(_LOCATE.search(request))
            question = single and not marker and bool(_LOCATION_QUESTION.search(request))
            return TaskScope(read_only=True, single_location=marker, location_question=question)
        if (self.single_location or self.location_question) and _MULTIPLE.search(instruction):
            return TaskScope(read_only=True)
        if self.drawing and (drawing_withdrawal(request) or _DESKTOP_REQUEST.search(request)
                             or _DRAW_IN_APP.search(request) or _TEXT_ONLY.search(request)):
            # Switching the view cannot upgrade permissions on a read-only task.
            return TaskScope(read_only=True)
        return self

    def planning_text(self, text: str) -> str:
        """Keep withdrawn actions out of the plan without changing the user-facing task."""
        if self.read_only:
            instruction, start = _instruction(text)
            if start and (self.drawing or _LOCATE.search(instruction, start)):
                return text[start:].strip()
        return text

    def metadata(self) -> dict[str, bool]:
        if self.drawing:
            return {"read_only": True, "drawing": True}
        if self.read_only:
            return {"read_only": True, "requires_annotation": self.single_location}
        return {}

    def instructions(self, custom: str) -> str:
        if self.drawing:
            return drawing_instructions(custom, compact=False)
        if not self.read_only:
            return custom
        if self.single_location:
            return (custom.rstrip() + "\nRead-only task. Annotate the single requested target on screen. "
                    "If it is not identifiable, ask the user. Do not operate the desktop or report done.").strip()
        return (custom.rstrip() + "\n" + _GUIDE_INSTRUCTION).strip()

    def propose(self, action: Action, size: tuple[int, int]) -> Action:
        if self.read_only:
            return downgrade_for_guide(action, screen_size=size)
        return action
