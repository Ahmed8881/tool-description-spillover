"""BM25 scores and gold-tool ranks in a catalogue where only some tools are improved."""
import re

import numpy as np
from bm25s.stopwords import STOPWORDS_EN
from scipy import sparse

K1, B = 1.5, 0.75
MAX_RANK = 10  # ranks beyond this are stored as MAX_RANK + 1


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS_EN]


def count_matrix(texts, vocab, grow):
    """Sparse text-by-word count matrix. With grow=True new words are added to vocab."""
    indptr, indices = [0], []
    for text in texts:
        for word in tokenize(text):
            j = vocab.setdefault(word, len(vocab)) if grow else vocab.get(word)
            if j is not None:
                indices.append(j)
        indptr.append(len(indices))
    m = sparse.csr_matrix((np.ones(len(indices), np.float32), np.array(indices, np.int32), indptr),
                          shape=(len(texts), len(vocab)))
    m.sum_duplicates()
    return m


class BM25:
    """BM25 for two versions of each tool, scored under the word statistics of the mixed catalogue."""

    def __init__(self, original, improved, queries):
        vocab = {}
        texts = count_matrix([*original, *improved], vocab, grow=True)
        n = len(original)
        self.versions = texts[:n], texts[n:]
        self.lengths = [np.asarray(v.sum(1)).ravel() for v in self.versions]
        self.queries = count_matrix(queries, vocab, grow=False)

    def set_catalogue(self, share_improved):
        """share_improved: probability that each tool is improved, a number or one value per tool.

        With a number, word counts and mean length are the expected ones at that adoption level.
        """
        p = np.broadcast_to(np.asarray(share_improved, np.float64), self.lengths[0].shape)
        weights = 1 - p, p
        df = sum((v > 0).T @ w for v, w in zip(self.versions, weights))
        mean_len = sum(l @ w for l, w in zip(self.lengths, weights)) / len(p)
        idf = np.log1p((len(p) - df + 0.5) / (df + 0.5))
        self.weighted = []
        for v, l in zip(self.versions, self.lengths):
            norm = K1 * (1 - B + B * l / mean_len)
            m = v.copy()
            m.data = (v.data / (v.data + np.repeat(norm, np.diff(v.indptr))) * idf[v.indices]).astype(np.float32)
            self.weighted.append(m.T.tocsr())

    def scores(self, rows):
        return [(self.queries[rows] @ m).toarray() for m in self.weighted]


def gold_ranks(gold, target, s_original, s_improved, draws, level):
    """Rank of one correct tool in every mixed catalogue at one adoption level.

    draws is tools x repeats, uniform in [0, 1): tool j is improved in repeat r when draws[j, r] < level.
    target is the score of the correct tool in the version being tested, so the same catalogue
    is ranked once with this tool improved and once with it left alone.
    Ties go to the tool listed first.
    """
    above = []
    for s in (s_original, s_improved):
        a = s > target
        a[:gold] |= s[:gold] == target
        a[gold] = False
        above.append(a)
    if np.count_nonzero(above[0] & above[1]) >= MAX_RANK:  # beaten whatever the others do
        return np.full(draws.shape[1], MAX_RANK + 1, np.uint8)
    beaten = (draws[above[0]] >= level).sum(0) + (draws[above[1]] < level).sum(0)
    return np.minimum(beaten + 1, MAX_RANK + 1).astype(np.uint8)


def group_normalise(s_original, s_improved):
    """The simple fix: for each query, put both groups of tools on one scale (mean 0, sd 1).

    shortcut: uses every tool in each version, which a real mixed catalogue would estimate from
    the tools it has. Fine under random adoption, not when improved tools cover other topics.
    """
    out = []
    for s in (s_original, s_improved):
        sd = s.std(1, keepdims=True)
        sd[sd == 0] = 1  # a query sharing no word with any tool scores 0 everywhere
        out.append((s - s.mean(1, keepdims=True)) / sd)
    return out
