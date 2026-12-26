"""The filter itself: score the text as written and as repaired, and keep the worse of the two."""
import gzip
import json
from dataclasses import dataclass

from .detect import NaiveBayes
from .noise import training_pairs
from .repair import Repairer
from .text import fold, split


@dataclass
class Verdict:
    flagged: bool
    score: float
    threshold: float
    repaired: str        # what the filter thinks the text says


class Filter:
    def fit(self, texts, labels):
        docs = [split(fold(t)) for t in texts]
        words = [w for d in docs for w in d]
        self.repairer = Repairer().fit(words, training_pairs(words[:200_000]))
        self.detector = NaiveBayes().fit(docs, labels)
        self.threshold = 0.0
        return self

    def score(self, text):
        fixed = self.repairer.words(text)
        return max(self.detector.score(split(fold(text))), self.detector.score(fixed)), fixed

    def calibrate(self, ordinary_texts, false_alarm_rate=0.02):
        """Set the threshold so that about this share of ordinary texts is flagged."""
        s = sorted((self.score(t)[0] for t in ordinary_texts), reverse=True)
        self.threshold = s[int(false_alarm_rate * len(s))]
        return self

    def check(self, text):
        s, fixed = self.score(text)
        return Verdict(s > self.threshold, s, self.threshold, " ".join(fixed))

    def save(self, path):
        r = self.repairer
        blob = {"weight": self.detector.weight, "threshold": self.threshold, "vocab": r.vocab,
                "log_trans": r.log_trans.round(4).tolist(), "log_emit": {k: v.round(4).tolist() for k, v in r.log_emit.items()}}
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(blob, f)

    @classmethod
    def load(cls, path):
        import numpy as np
        with gzip.open(path, "rt", encoding="utf-8") as f:
            b = json.load(f)
        self = cls()
        self.detector = NaiveBayes()
        self.detector.weight, self.threshold = b["weight"], b["threshold"]
        r = self.repairer = Repairer().fit([], [])
        r.vocab, r.log_trans = b["vocab"], np.array(b["log_trans"])
        r.log_emit = {k: np.array(v) for k, v in b["log_emit"].items()}
        r.index()
        return self
