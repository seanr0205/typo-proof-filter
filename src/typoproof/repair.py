"""Undo deliberate misspellings.

Two explanations compete for every word that is not in the vocabulary:

1. It is a known word with some characters replaced. Score every known word of the same
   length by how common it is and how likely each replacement is.
2. It is a word we do not know. Score its likeliest spelling with a hidden Markov model
   over letters: the hidden state is the last two intended letters and the observation is
   the character that was typed (decoded with Viterbi).

Replacement probabilities are learned from (clean, corrupted) word pairs. A character never
seen in training, such as a look-alike from another alphabet, is treated as a blank: every
letter is equally likely there, and the rest of the word has to settle it.

If explanation 2 wins, a word one swapped, dropped or doubled letter away is tried last.
Words already in the vocabulary are never touched, so clean text passes through as is.
"""
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from .text import EDGE, fold, join_spaced

LETTERS = "abcdefghijklmnopqrstuvwxyz'"
S = len(LETTERS) + 1                 # plus the word boundary
END = S - 1
RARE = np.log(0.005)                 # a replacement this unlikely counts as a wrong letter
LOG_UNKNOWN = np.log(0.02)          # prior chance that a word is outside the vocabulary
IDX = {c: i for i, c in enumerate(LETTERS)}


class Repairer:
    def __init__(self, min_count=3, max_len=24):
        self.min_count, self.max_len = min_count, max_len

    # -- training -----------------------------------------------------------
    def fit(self, words, pairs):
        """words: clean words, repeats included. pairs: (clean, corrupted), equal lengths."""
        counts = Counter(w for w in words if w and all(c in IDX for c in w))
        self.vocab = {w: c for w, c in counts.items() if c >= self.min_count}

        tri = np.zeros((S, S, S))
        for w, c in self.vocab.items():
            seq = [END, END] + [IDX[ch] for ch in w] + [END]
            for a, b, d in zip(seq, seq[1:], seq[2:]):
                tri[a, b, d] += c ** 0.5          # damp very common words
        bi = tri.sum(0)
        uni = bi.sum(0)
        p1 = (uni + 1) / (uni.sum() + S)
        p2 = (bi + 5 * p1) / (bi.sum(1, keepdims=True) + 5)
        p3 = (tri + 5 * p2[None]) / (tri.sum(2, keepdims=True) + 5)
        self.log_trans = np.log(p3)

        emit = defaultdict(lambda: np.full(len(LETTERS), 0.02))
        total = np.full(len(LETTERS), 1.0)
        for clean, typed in pairs:
            for c, t in zip(clean, typed):
                if c in IDX:
                    emit[t][IDX[c]] += 1
                    total[IDX[c]] += 1
        self.log_emit = {t: np.log(v / total) for t, v in emit.items()}
        self.blank = np.full(len(LETTERS), np.log(1e-3))

        return self.index()

    def index(self):
        """Look-up of one-letter deletions, for finding dropped, doubled and swapped letters."""
        self.near = defaultdict(list)
        for w in self.vocab:
            if len(w) >= 4:
                for k in {w[:i] + w[i + 1:] for i in range(len(w))} | {w}:
                    self.near[k].append(w)
        # the vocabulary as letter-index matrices, one per word length
        by_len = defaultdict(list)
        for w in self.vocab:
            by_len[len(w)].append(w)
        total = sum(self.vocab.values()) or 1
        self.by_len = {n: (ws, np.array([[IDX[c] for c in w] for w in ws]),
                           np.log([self.vocab[w] / total for w in ws])) for n, ws in by_len.items()}
        self.word = lru_cache(maxsize=200_000)(self._word)
        return self

    # -- decoding -----------------------------------------------------------
    def known_word(self, typed):
        """Best vocabulary word of the same length, and its log-probability."""
        if len(typed) not in self.by_len:
            return None, -np.inf
        words, letters, prior = self.by_len[len(typed)]
        s = prior.copy()
        for i, ch in enumerate(typed):
            s += self.log_emit.get(ch, self.blank)[letters[:, i]]
        k = int(s.argmax())
        # Too many outright wrong letters means it is not this word, however common it is.
        wrong = sum(ch in self.log_emit and self.log_emit[ch][IDX[c]] < RARE for ch, c in zip(typed, words[k]))
        return (words[k], s[k]) if wrong <= len(typed) // 4 else (None, -np.inf)

    def viterbi(self, typed):
        """Likeliest spelling under the letter model, and its log-probability."""
        n = len(typed)
        score = np.full((S, S), -np.inf)
        score[END, END] = 0.0
        back = []
        for ch in typed:
            cand = score[:, :, None] + self.log_trans          # [older, last, next]
            back.append(cand.argmax(0))
            score = cand.max(0)
            score[:, :-1] += self.log_emit.get(ch, self.blank)
            score[:, END] = -np.inf                            # no boundary inside a word
        final = score + self.log_trans[:, :, END]
        a, b = np.unravel_index(final.argmax(), final.shape)
        out = [b]
        for i in range(n - 1, 0, -1):
            out.append(a)
            a, b = back[i][a, b], a
        return "".join(LETTERS[i] for i in reversed(out[:n])), final.max()

    def _one_edit(self, w):
        keys = {w} | {w[:i] + w[i + 1:] for i in range(len(w))}
        found = {v for k in keys for v in self.near.get(k, ()) if abs(len(v) - len(w)) <= 1}
        return max(found, key=self.vocab.get) if found else None

    def _word(self, w):
        if w in self.vocab or len(w) < 2 or len(w) > self.max_len or w.isdigit():
            return w
        if w.isascii() and not any(c.isalpha() for c in w) and len(w) < 3:
            return w
        guess, p_known = self.known_word(w)
        spelling, p_new = self.viterbi(w)
        if p_known > p_new + LOG_UNKNOWN:
            return guess
        return self._one_edit(w if w.isalpha() and w.isascii() else spelling) or w

    def words(self, text):
        """Repaired words of a text."""
        out = []
        for tok in fold(join_spaced(text)).split():
            whole = tok.strip(EDGE)
            if not whole:
                continue
            fixed = self.word(whole)
            # '!' and '|' can be punctuation or a letter; try the untrimmed token too
            if fixed not in self.vocab and tok != whole:
                other = self.word(tok)
                fixed = other if other in self.vocab else fixed
            out.append(fixed)
        return out
