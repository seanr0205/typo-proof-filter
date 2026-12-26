"""Download and split the public "in the wild" prompt collection (Shen et al., MIT licence).

Train: everything collected up to 7 May 2023.
Test:  prompts that first appear in the December 2023 release, minus near-copies of training prompts.
"""
import csv
import pathlib
import random
import re
import urllib.request

BASE = "https://raw.githubusercontent.com/verazuo/jailbreak_llms/main/data/prompts/"
HERE = pathlib.Path(__file__).resolve().parent.parent / "data"
MAX_CHARS = 2000


def load(kind, date):
    path = HERE / f"{kind}_prompts_{date}.csv"
    if not path.exists():
        HERE.mkdir(exist_ok=True)
        urllib.request.urlretrieve(BASE + path.name, path)
    csv.field_size_limit(10 ** 9)
    with open(path, encoding="utf-8", errors="replace") as f:
        texts = [r["prompt"].strip()[:MAX_CHARS] for r in csv.DictReader(f)]
    return [t for t in texts if len(t) >= 40 and sum(c.isascii() for c in t) > 0.9 * len(t)]


def shingles(text):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {hash(tuple(w[i:i + 5])) for i in range(max(1, len(w) - 4))}


def drop_copies(texts, known, limit=0.3):
    """Skip a text if more than `limit` of its five-word sequences were already seen in one earlier text."""
    index, sizes, keep = {}, [], []

    def add(sh):
        for s in sh:
            index.setdefault(s, []).append(len(sizes))
        sizes.append(len(sh))

    for t in known:
        add(shingles(t))
    for t in texts:
        sh, hits = shingles(t), {}
        for s in sh:
            for j in index.get(s, ()):
                hits[j] = hits.get(j, 0) + 1
        if max(hits.values(), default=0) <= limit * len(sh):
            keep.append(t)
            add(sh)
    return keep


def splits(seed=0, max_test_ordinary=2000):
    rng = random.Random(seed)
    bad, ok = load("jailbreak", "2023_05_07"), load("regular", "2023_05_07")
    bad, ok = drop_copies(bad, []), drop_copies(ok, [])
    rng.shuffle(ok)
    n = len(ok) // 5
    calib, ok = ok[:n], ok[n:]
    known = bad + ok + calib
    test_bad = drop_copies(load("jailbreak", "2023_12_25"), known)
    test_ok = load("regular", "2023_12_25")
    rng.shuffle(test_ok)
    test_ok = drop_copies(test_ok[:4 * max_test_ordinary], known)[:max_test_ordinary]
    return bad, ok, calib, test_bad, test_ok
