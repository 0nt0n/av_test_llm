"""Additional exact price spans for Russian buyer messages. No normalization of output."""
import re

_SPACE = r"[^\S\r\n]"
_GAP = _SPACE + "*"
_SEP = _SPACE + "+"
_NUMBER = rf"\d+(?:(?:{_SEP}\d{{3}}(?!\d))|(?:[.,]\d+))*"
_MILLION = r"(?:миллион(?:ов|а|у)?|милион(?:ов|а)?|мильон(?:ов|а)?|млн|мил[ьл]?|мл|лям(?:а|ов)?|лимон(?:а|ов)?|кк)"
_THOUSAND = r"(?:т[ыи]с[яа]ч(?:и|а|у|ей)?|тыщ(?:и|а|у)?|тыс|тис|тсч|тр|[тк])"
_SCALE = rf"(?:{_MILLION}|{_THOUSAND})\.?"
_RUBLE = r"(?:рублями|рублях|рублей|рубля|рубли|рубль|рубл?|рэ|р|[₽$€])\.?"
_RATE = rf"(?:{_GAP}/{_GAP}|{_SEP}в{_SEP})(?:месяц|мес|сутки|час|день)\.?"
_NUMERIC = re.compile(
    rf"(?<!\d)(?P<num>{_NUMBER})(?:{_GAP}(?P<scale>{_SCALE})(?![а-яё]))?"
    rf"(?:{_GAP}(?P<currency>{_RUBLE})(?![а-яё]))?(?P<rate>{_RATE}(?!\w))?", re.I)
_MIXED = re.compile(
    rf"(?<!\d){_NUMBER}\.?{_GAP}(?:{_MILLION}|м|л)\.?[.\s…]*{_NUMBER}"
    rf"(?:{_GAP}{_THOUSAND}\.?)?(?:{_GAP}{_RUBLE})?(?!\w)", re.I)
# "6 т.р.", "1150т.р.интереснр", "4 м. р." — the letter after the dot is part of the price.
_DOTTED = re.compile(
    rf"(?<!\d)(?P<num>{_NUMBER})"
    rf"{_GAP}(?P<head>млн|миллион(?:а|ов)?|тысяч(?:и|а|у|ей)?|тыщ(?:и|а)?|тыс|м|т|к)"
    rf"{_GAP}\.{_GAP}(?P<tail>руб(?:лей|ля|ль)?|р(?![а-яёa-z]))\.?", re.I)
_RANGE_TAIL = (
    r"(?:т[ыи]с[яа]ч(?:и|а|у|ей)?|тыщ(?:и|а|у)?|тыс|тр|миллион(?:а|ов)?|млн|"
    r"лям(?:а|ов)?|т\s*\.\s*р\.?|[тк](?![а-яёa-z])|"
    r"руб(?:лей|ля|ль|лях|лями)?\.?|р(?![а-яёa-z])\.?|[₽$])")
_RANGE = re.compile(
    rf"(?<!\d)(?P<a>{_NUMBER}){_GAP}[-–—−]{_GAP}(?P<b>{_NUMBER})"
    rf"(?P<tail>{_GAP}(?:{_RANGE_TAIL}))?", re.I)
_PLUS = re.compile(
    rf"(?<!\d)(?P<a>{_NUMBER}){_GAP}\+{_GAP}(?P<b>{_NUMBER}|ку)(?!\w)", re.I)
_APOS = re.compile(r"(?<!\d)\d+(?:['’ʼ]\d+)+")
_SLANG = re.compile(
    rf"(?<!\d)(?P<num>{_NUMBER}){_GAP}(?P<w>лур|тиш|мр|ҳазор|хазор)(?!\w)", re.I)
_TY = re.compile(r"(?<!\d)\d+ть(?!\w)")
_BARE_M = re.compile(rf"(?<!\d)(?P<num>{_NUMBER}){_SEP}м(?![а-яёa-z0-9²])", re.I)
_MEASURE = re.compile(
    r"высот|длин|ширин|размер|площад|квадрат|диаметр|метраж|метр|квадр", re.I)
_OFFER = re.compile(
    r"(?:за|бюджет|максимум|макс|готов|предлага|куплю|рассмотр|могу|устро)\s*$", re.I)
_INVERTED = re.compile(
    rf"(?<!\w)(?:тысяч(?:и)?|тыщ|тыс|миллион(?:а|ов)?|мил|лям){_SEP}{_NUMBER}(?!\d)", re.I)
_OCR = re.compile(rf"(?<!\d)\d{{1,4}}{_SEP}[оo]{{3}}(?:{_SEP}{_RUBLE})?(?!\w)", re.I)
_WORD = re.compile(
    r"(?<!\w)(?:пол(?:тора|торы|миллиона|тинник)|од(?:ин|на|ну|ной|ного)|дв(?:а|е|ух)|"
    r"три(?:ста|надцать|дцать)?|четыр(?:е|еста|надцать)|пят(?:ь(?:десят|сот)?|надцать)|"
    r"шест(?:ь(?:десят|сот)?|надцать)|сем(?:ь(?:десят|сот)?|надцать)|"
    r"восем(?:ь(?:десят|сот)?|надцать)|девят(?:ь(?:сот)?|надцать)|"
    r"десять|одиннадцать|двенадцать|двадцать|сорок|девяносто|"
    r"сто|сот(?:ню|ни|ен|ку|ка)|двести|тр[её]хсот|четыреста|"
    r"тысяч(?:а|у|и|ей)?|тыщ(?:а|у|и)?|миллион(?:а|ов)?|мильон|милион|лям|лимон|"
    r"пят[её]рку|единичку|пару)(?!\w)", re.I)
_WORD_END = re.compile(rf"{_GAP}(?:{_SCALE}{_GAP})?{_RUBLE}(?!\w)|{_SEP}{_SCALE}(?!\w)", re.I)
_CUE = re.compile(r"(?:\bза|бюджет|максимум|предлагаю|предложить|\bдо|\bдам)\s*$", re.I)
_SCALE_WORD = re.compile(r"мил[льи]|лям|лимон|тыс|тыщ|сотк|сотн|полтинник|пят[её]рку", re.I)


def extra_spans(text):
    """Return additional (start, end) character offsets in one original message."""
    # Keep offsets stable when masking anonymized entities; never bridge over them.
    masked = re.sub(r"<[^>]+>", lambda m: "|" * len(m[0]), text)
    spans = set()

    def add(a, b):
        spans.add((a, b))
        if masked[b-1] == ".":
            spans.add((a, b-1))

    for m in _NUMERIC.finditer(masked):
        for part in ("scale", "currency", "rate"):
            if m[part] is not None:
                add(m.start(), m.end(part))
        currency = m["currency"]
        if currency and currency.lower().startswith("руб") and len(currency) > 3:
            add(m.start(), m.start("currency") + 3)
    for pattern in (_MIXED, _INVERTED, _OCR, _DOTTED, _APOS, _SLANG, _TY):
        for m in pattern.finditer(masked):
            add(*m.span())
    for m in _RANGE.finditer(masked):
        decimal = any(ch in m["a"] for ch in ",.") and any(ch in m["b"] for ch in ",.")
        if m["tail"] or decimal:
            add(*m.span())
            if m["tail"]:
                add(m.start("b"), m.end())
    for m in _PLUS.finditer(masked):
        before = masked[max(0, m.start()-24):m.start()]
        if m["b"].lower() == "ку" or re.search(r"[.,]", m["a"]) or _OFFER.search(before):
            add(*m.span())
    for m in _BARE_M.finditer(masked):
        window = masked[max(0, m.start()-24):m.end()+18]
        if _MEASURE.search(window):
            continue
        before = masked[max(0, m.start()-30):m.start()]
        if _OFFER.search(before) or re.search(r"[.,]", m["num"]) or len(masked.strip()) <= 24:
            add(*m.span())

    words = list(_WORD.finditer(masked))
    for i, first in enumerate(words):
        a,b = first.span()
        cue = _CUE.search(masked[max(0,a-32):a])
        for j in range(i,min(i+7,len(words))):
            word = words[j]
            if j > i and not re.fullmatch(_SEP, masked[b:word.start()]):
                break
            b = word.end()
            if cue or j > i or _SCALE_WORD.match(word[0]) or masked.strip(" .!?\t\n").lower() == word[0].lower():
                add(a,b)
            tail = _WORD_END.match(masked,b)
            if tail:
                add(a,tail.end())
    return spans
