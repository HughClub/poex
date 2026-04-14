import re
import unicodedata
from collections import defaultdict

from tqdm import tqdm

from model import SusPoem, Poem


VOLUME_RE = re.compile(r"^第[一二三四五六七八九十百千万零〇两\d]+卷\s+(.+)$")
CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百千万零〇两\d]+节[：:](.+)$")
END_PUNCTS = set("，。！？；")
WRAPPER_CHARS = set(" \t\r\n　“”‘’\"《》")
POEM_LENGTHS = {5, 7}
POEM_COUNTS = {4, 8}
# A prose line often yields three short clauses; accepting only these
# counts keeps cross-line poem assembly while dropping common false positives.
LINE_UNIT_COUNTS = {1, 2, 4, 8}


def collect_punct(file: str):
    """
    [Puncts]: 23
    [，]: 470034
    [。]: 255406
    [、]: 16042
    […]: 12278
    [！]: 36238
    [：]: 19276
    [“]: 61461
    [”]: 61461
    [《]: 273
    [》]: 273
    [？]: 22233
    [—]: 5398
    [（]: 263
    [）]: 263
    [‘]: 148
    [’]: 147
    [；]: 31
    [～]: 3
    [＋]: 2
    [=]: 2
    [/]: 1
    [×]: 4
    [·]: 5
    """
    with open(file) as fd:
        content = fd.read().replace('\n', '')
    puncts = defaultdict(int)
    for ch in content:
        ctype = unicodedata.category(ch)
        match ctype[0]:
            case 'L'|'C'|'Z'|'N': # letter|control｜zeparator|number
                pass
            case _:
                puncts[ch] += 1
    print(f"[Puncts]: {len(puncts)}")
    for k, v in puncts.items():
        print(f"[{k}]: {v}")

def extract_from_file(file: str) -> list[Poem]:
    with open(file) as f:
        return extract_from_text(f.read())


def _is_text_char(ch: str) -> bool:
    ctype = unicodedata.category(ch)
    return ctype[0] in {"L", "N"}


def _clean_sentence(sentence: str) -> str:
    return "".join(ch for ch in sentence.strip() if ch not in WRAPPER_CHARS)


def _is_poem_sentence(sentence: str) -> bool:
    sentence = _clean_sentence(sentence)
    if len(sentence) not in POEM_LENGTHS:
        return False
    return all(_is_text_char(ch) for ch in sentence)


def _split_sentences(fragment: str) -> list[tuple[str, str]]:
    sentences: list[tuple[str, str]] = []
    buf: list[str] = []
    for ch in fragment:
        if ch in END_PUNCTS:
            sentence = _clean_sentence("".join(buf))
            if sentence:
                sentences.append((sentence, ch))
            buf.clear()
        elif _is_text_char(ch) or ch not in WRAPPER_CHARS:
            buf.append(ch)

    sentence = _clean_sentence("".join(buf))
    if sentence:
        sentences.append((sentence, ""))
    return sentences


def _poem_units(fragment: str) -> list[tuple[str, str]]:
    units = _split_sentences(fragment)
    if not units:
        return []
    if not all(_is_poem_sentence(sentence) for sentence, _ in units):
        return []
    lengths = {len(sentence) for sentence, _ in units}
    if len(lengths) != 1:
        return []
    return units


def _quoted_fragments(line: str) -> list[str]:
    return re.findall(r"[“\"]([^”\"]+)[”\"]", line)


def _line_poem_units(line: str) -> list[tuple[str, str]]:
    # Quoted poems can be embedded in narrative text, so inspect quotes first.
    quoted = [units for fragment in _quoted_fragments(line) if (units := _poem_units(fragment))]
    if quoted:
        return [unit for units in quoted for unit in units]

    stripped = line.strip()
    if not stripped:
        return []
    return _poem_units(stripped)


def _is_complete_poem(units: list[tuple[str, str]]) -> bool:
    if len(units) not in POEM_COUNTS:
        return False
    lengths = {len(sentence) for sentence, _ in units}
    return len(lengths) == 1 and next(iter(lengths)) in POEM_LENGTHS


def extract_from_text(text: str) -> list[Poem]:
    sus_poems: list[SusPoem] = []
    volume = ""
    chapter = ""
    current: list[tuple[str, str]] = []

    def flush_current():
        nonlocal current
        # Only complete 4/8-line candidates are sent to the LLM validator.
        if _is_complete_poem(current):
            sus_poems.append(SusPoem(Poem(volume=volume, chapter=chapter, content=current)))
        current = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_current()
            continue

        if volume_match := VOLUME_RE.match(line):
            flush_current()
            volume = volume_match.group(1).strip()
            continue

        if chapter_match := CHAPTER_RE.match(line):
            flush_current()
            chapter = chapter_match.group(1).strip()
            continue

        units = _line_poem_units(line)
        if not units or len(units) not in LINE_UNIT_COUNTS:
            flush_current()
            continue

        if current and _is_complete_poem(current) and _is_complete_poem(units):
            flush_current()

        if current and len(current[0][0]) != len(units[0][0]):
            flush_current()

        if current and len(current) + len(units) > max(POEM_COUNTS):
            flush_current()

        current.extend(units)
        if len(current) > max(POEM_COUNTS):
            flush_current()

    flush_current()

    poems: list[Poem] = []
    seen: set[str] = set()
    for poem in tqdm(sus_poems, "validating"):
        key = poem.poem.compose(0)
        if key in seen:
            continue
        if not poem.validate():
            continue
        seen.add(key)
        poems.append(poem.poem)
    return poems

if __name__ == "__main__":
    collect_punct("novel.txt")
