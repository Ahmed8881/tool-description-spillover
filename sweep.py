"""Rank every correct tool in mixed catalogues, for each retriever and each kind of added text."""
import time
from pathlib import Path

import numpy as np

from data import DATA, SAMPLE, load_queries, load_tools
from embed import EMB, MODELS
from ranking import BM25, gold_ranks, group_normalise

RESULTS = Path(__file__).parent / "results"
RANKS = DATA / "ranks"
LEVELS = (0, 0.05, 0.10, 0.25, 0.50, 0.75, 1)
REPEATS = 20
BATCH = 200


class Dense:
    def __init__(self, model, improved_text):
        self.docs = [np.load(EMB / f"{model}-{t}.npy").astype(np.float32) for t in ("original", improved_text)]
        self.queries = np.load(EMB / f"{model}-queries.npy").astype(np.float32)

    def set_catalogue(self, share_improved):
        pass  # a dense score depends only on the query and the tool, not on the rest of the catalogue

    def scores(self, rows):
        return [self.queries[rows] @ d.T for d in self.docs]


def sweep(retriever, gold_rows, n_pairs, draws, normalise):
    """gold_rows[q] lists (pair index, tool row). Returns ranks[level, left alone / improved, repeat, pair]."""
    ranks = np.zeros((len(LEVELS), 2, draws.shape[1], n_pairs), np.uint8)
    for l, level in enumerate(LEVELS):
        retriever.set_catalogue(level)
        for start in range(0, len(gold_rows), BATCH):
            rows = np.arange(start, min(start + BATCH, len(gold_rows)))
            scores = retriever.scores(rows)
            if normalise:
                scores = group_normalise(*scores)
            for k, q in enumerate(rows):
                so, si = scores[0][k], scores[1][k]
                for pair, tool in gold_rows[q]:
                    for version, s in enumerate((so, si)):
                        ranks[l, version, :, pair] = gold_ranks(tool, s[tool], so, si, draws, level)
    return ranks


def run(name, added, size, variants=(False,)):
    """Rank for one retriever and one added text, with (True) and without (False) the simple fix."""
    files = {n: RANKS / f"{name}-{added}{'-normalised' * n}.npz" for n in variants}
    files = {n: f for n, f in files.items() if not f.exists()}
    if not files:
        return
    ids, texts = load_tools(size)
    row = {t: i for i, t in enumerate(ids)}
    queries = load_queries()
    gold_rows, pair = [], 0
    for *_, gold in queries:
        gold_rows.append([(pair + j, row[g]) for j, g in enumerate(gold)])
        pair += len(gold)
    # The same draws are used at every level, so tools improved at 5% stay improved at 10%.
    draws = np.random.default_rng(0).random((len(ids), REPEATS), np.float32)
    retriever = (Dense(name, added) if name in MODELS
                 else BM25(texts["original"], texts[added], [q for _, q, _ in queries]))
    del texts
    for normalise, file in files.items():
        start = time.time()
        ranks = sweep(retriever, gold_rows, pair, draws, normalise)
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, ranks=ranks)
        print(f"{file.name}: {time.time() - start:.0f} s", flush=True)


def check_bm25():
    """The BM25 sweep uses expected word statistics at each level. Compare with exact ones for one catalogue."""
    ids, texts = load_tools(SAMPLE)
    row = {t: i for i, t in enumerate(ids)}
    queries = load_queries()
    draws = np.random.default_rng(0).random((len(ids), REPEATS), np.float32)[:, :1]
    retriever = BM25(texts["original"], texts["expanded"], [q for _, q, _ in queries])
    lines = ["adoption,version,recall@5_expected_statistics,recall@5_exact_statistics"]
    for level in (0.05, 0.50):
        hits = np.zeros((2, 2))  # [expected / exact, left alone / improved]
        for e, share in enumerate((level, draws[:, 0] < level)):
            retriever.set_catalogue(share)
            for start in range(0, len(queries), BATCH):
                rows = np.arange(start, min(start + BATCH, len(queries)))
                so, si = retriever.scores(rows)
                for k, q in enumerate(rows):
                    for tool in (row[g] for g in queries[q][2]):
                        for version, s in enumerate((so[k], si[k])):
                            rank = gold_ranks(tool, s[tool], so[k], si[k], draws, level)[0]
                            hits[e, version] += (rank <= 5) / len(queries[q][2]) / len(queries)
        for version, label in enumerate(("left alone", "improved")):
            lines.append(f"{level},{label},{hits[0, version]:.5f},{hits[1, version]:.5f}")
    (RESULTS / "bm25_check.csv").write_text("\n".join(lines) + "\n")


def main():
    for name in ("bm25", *MODELS):
        run(name, "expanded", SAMPLE, (False, True))
        run(name, "filler", SAMPLE)
        if name != "minilm":
            run(name, "swapped", SAMPLE)
    run("bm25_full", "expanded", None)  # does the sampled catalogue change the answer?
    check_bm25()


if __name__ == "__main__":
    main()
