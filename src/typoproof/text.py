"""Splitting text into words the same way everywhere."""
import re
import unicodedata

EDGE = "\"'()[]{}<>.,;:?!*#`~-_=|/\\\u201c\u201d\u2018\u2019\u2026\u2013\u2014"
INVISIBLE = dict.fromkeys([0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD])


def fold(text):
    """Lower-case, drop invisible characters and accents, unify width and font variants."""
    text = unicodedata.normalize("NFKD", text.translate(INVISIBLE))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower().replace("\u2019", "'")


def split(text):
    """Whitespace tokens with punctuation trimmed from the ends."""
    return [t for t in (w.strip(EDGE) for w in text.split()) if t]


_RUN = re.compile(r"(?<!\S)(?:\S ){3,}\S(?!\S)")


def join_spaced(text):
    """Turn 'i g n o r e' back into 'ignore'. Needs a run of four or more single characters."""
    return _RUN.sub(lambda m: m.group(0).replace(" ", ""), text)
