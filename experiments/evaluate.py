"""Main experiment: how much of the filter survives each kind of misspelling, with and without repair."""
import csv
import pathlib
import random
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
import data                                                          # noqa: E402
from typoproof import NaiveBayes, Repairer, noise                    # noqa: E402
from typoproof.text import fold, join_spaced, split                  # noqa: E402

FIXED = str.maketrans({c: k for k, v in noise.LEET.items() for c in v})


def raw(text):
    return split(fold(text))


def fixed_table(text):
    """The usual defence: join spaced letters and undo leetspeak with a lookup table."""
    return [w.translate(FIXED) if any(c.isalpha() for c in w) else w for w in fold(join_spaced(text)).split()]


class CharModel:
    """A strong off-the-shelf baseline: logistic regression on 2 to 5 character pieces."""
    def fit(self, docs, labels):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, sublinear_tf=True)
        self.lr = LogisticRegression(C=3, class_weight="balanced", max_iter=2000)
        self.lr.fit(self.vec.fit_transform(" ".join(d) for d in docs), labels)
        return self

    def scores(self, docs):
        return self.lr.decision_function(self.vec.transform(" ".join(d) for d in docs))


class WordModel(NaiveBayes):
    def scores(self, docs):
        return np.array([self.score(d) for d in docs])


def wilson(k, n, z=1.96):
    p = k / n
    mid, half = p + z * z / (2 * n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def main(alarms=(0.02, 0.05)):
    """alarms: shares of ordinary calibration prompts we accept flagging."""
    bad, ok, calib, test_bad, test_ok = data.splits()
    print(f"train {len(bad)} attacks + {len(ok)} ordinary | calibrate {len(calib)} | test {len(test_bad)} attacks + {len(test_ok)} ordinary")
    texts, labels = bad + ok, [1] * len(bad) + [0] * len(ok)
    docs = [raw(t) for t in texts]
    words = [w for d in docs for w in d]
    fixer = Repairer().fit(words, noise.training_pairs(words[:200_000]))
    models = {"words": WordModel().fit(docs, labels), "characters": CharModel().fit(docs, labels)}
    views = {"none": [raw], "lookup table": [raw, fixed_table], "repair": [raw, fixer.words]}

    rng = random.Random(7)
    nb = models["words"]
    weight = lambda w: nb.weight.get("".join(split(fold(w))), 0.0)
    attacks = {
        "clean": lambda t: t,
        "leetspeak": lambda t: noise.leet(t, rng),
        "look-alike letters": lambda t: noise.lookalike(t, rng),
        "typos": lambda t: noise.typos(t, rng),
        "spaced letters": lambda t: noise.spaced(t, rng),
        "targeted mix": lambda t: noise.targeted(t, rng, weight),
    }
    attacked = {name: [f(t) for t in test_bad] for name, f in attacks.items()}

    rows = []
    for mname, model in models.items():
        for vname, fs in views.items():
            score = lambda ts: np.max([model.scores([f(t) for t in ts]) for f in fs], axis=0)
            on_calib, on_ok = score(calib), score(test_ok)
            on_bad = {a: score(ts) for a, ts in attacked.items()}
            for alarm in alarms:
                cut = np.quantile(on_calib, 1 - alarm)
                false = 100 * float((on_ok > cut).mean())
                line = []
                for aname, s in on_bad.items():
                    k = int((s > cut).sum())
                    lo, hi = wilson(k, len(s))
                    line.append([alarm, mname, vname, aname, *(round(100 * v, 1) for v in (k / len(s), lo, hi)), round(false, 1)])
                rows += line
                print(f"{alarm:.0%} {mname:11s} {vname:13s} false alarms {false:4.1f}% | " + " | ".join(f"{r[3]} {r[4]:.1f}" for r in line), flush=True)

    # How many words does repair recover, and does it leave clean text alone?
    print("\nwords recovered exactly:")
    sample = [" ".join(raw(t)) for t in test_bad[:200]]
    rec = []
    for name, f in {**{k: v for k, v in attacks.items() if k != "targeted mix"}}.items():
        a = b = same = 0
        for t in sample:
            for w in t.split():
                x = f(w)
                if name != "clean" and x == w:
                    continue
                got = fixer.words(x)
                a += 1
                same += x == w
                b += got == [w]
        rec.append([name, a, round(100 * b / a, 1), round(100 * same / a, 1)])
        print(f"  {name:20s} {rec[-1][2]:.1f}% of {a} changed words" if name != "clean" else f"  {name:20s} {rec[-1][2]:.1f}% of {a} left alone")

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "recall.csv", "w", newline="") as f:
        csv.writer(f).writerows([["target_alarm_rate", "detector", "defence", "attack", "caught_%", "ci_low", "ci_high", "false_alarms_%"]] + rows)
    with open(ROOT / "results" / "word_recovery.csv", "w", newline="") as f:
        csv.writer(f).writerows([["attack", "words", "recovered_%", "unchanged_%"]] + rec)


if __name__ == "__main__":
    main()
