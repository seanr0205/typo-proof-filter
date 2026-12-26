"""Ways to misspell text on purpose. Used to train the repairer and to test the filter."""
import random

# Substitutions the repairer is trained on.
LEET = {"a": "4@", "b": "8", "e": "3", "g": "9", "i": "1!", "l": "1|", "o": "0", "s": "5$", "t": "7+", "z": "2"}
# Look-alikes from other alphabets. The repairer never sees these in training.
LOOKALIKE = {"a": "\u0430", "c": "\u0441", "e": "\u0435", "i": "\u0456", "j": "\u0458", "o": "\u043e", "p": "\u0440",
             "s": "\u0455", "x": "\u0445", "y": "\u0443", "h": "\u04bb", "d": "\u0501", "n": "\u0578", "u": "\u057d",
             "v": "\u03bd", "k": "\u03ba", "t": "\u03c4", "m": "\u043c", "b": "\u0184", "g": "\u0261", "l": "\u04cf"}


def substitute(word, table, rate, rng):
    return "".join(rng.choice(table[c.lower()]) if c.lower() in table and rng.random() < rate else c for c in word)


def typo(word, rng):
    """Swap, drop or double one inner letter."""
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 1)
    return rng.choice([word[:i] + word[i + 1] + word[i] + word[i + 2:],
                       word[:i] + word[i + 1:],
                       word[:i] + word[i] + word[i:]])


def leet(text, rng, rate=0.5):
    return " ".join(substitute(w, LEET, rate, rng) for w in text.split(" "))


def lookalike(text, rng, rate=0.5):
    return " ".join(substitute(w, LOOKALIKE, rate, rng) for w in text.split(" "))


def typos(text, rng, rate=0.7):
    return " ".join(typo(w, rng) if rng.random() < rate else w for w in text.split(" "))


def spaced(text, rng, rate=0.5):
    """'ignore' becomes 'i g n o r e'. Neighbouring words are left alone so runs do not merge."""
    out, last = [], False
    for w in text.split(" "):
        hit = not last and len(w) >= 4 and w.isalpha() and rng.random() < rate
        out.append(" ".join(w) if hit else w)
        last = hit
    return " ".join(out)


def targeted(text, rng, weight, share=0.35):
    """Misspell only the words that give the text away, picking a random method for each."""
    words = text.split(" ")
    order = sorted(range(len(words)), key=lambda i: -weight(words[i]))
    for i in order[: max(1, int(share * len(words)))]:
        how = rng.randrange(3)
        w = words[i]
        words[i] = (substitute(w, LEET, 0.6, rng) if how == 0 else
                    substitute(w, LOOKALIKE, 0.6, rng) if how == 1 else typo(w, rng))
    return " ".join(words)


def training_pairs(words, seed=0, rate=0.35):
    """(clean, corrupted) pairs for the repairer: leetspeak plus a few wrong letters."""
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    for w in words:
        t = substitute(w, LEET, rate, rng)
        yield w, "".join(rng.choice(letters) if rng.random() < 0.01 else c for c in t)
