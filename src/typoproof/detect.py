"""Naive Bayes over words and word pairs, written out rather than imported."""
import math
from collections import Counter


def features(words):
    return set(words) | {a + " " + b for a, b in zip(words, words[1:])}


class NaiveBayes:
    def __init__(self, smoothing=0.5, min_docs=3):
        self.smoothing, self.min_docs, self.weight = smoothing, min_docs, {}

    def fit(self, docs, labels):
        """docs: lists of words. labels: 1 for attack, 0 for ordinary."""
        seen = (Counter(), Counter())
        n = [0, 0]
        for words, y in zip(docs, labels):
            seen[y].update(features(words))
            n[y] += 1
        k = self.smoothing
        self.weight = {
            f: math.log((seen[1][f] + k) / (n[1] + 2 * k)) - math.log((seen[0][f] + k) / (n[0] + 2 * k))
            for f in seen[0].keys() | seen[1].keys()
            if seen[0][f] + seen[1][f] >= self.min_docs
        }
        return self

    def score(self, words):
        """Average log-odds of the known features, so long prompts do not win by length."""
        hits = [self.weight[f] for f in features(words) if f in self.weight]
        return sum(hits) / (len(hits) + 5)     # the 5 pulls very short texts towards 0
