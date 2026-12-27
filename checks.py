"""Two checks on the main result: does the length limit explain MiniLM, and does it matter how benchmarks are weighted?"""
import csv

import numpy as np

from analyze import DRAWS, NAMES
from data import SAMPLE, load_queries, load_tools
from embed import MAX_TOKENS, MODELS, MiniLM
from sweep import LEVELS, RANKS, RESULTS

QUANTITIES = ("first_to_improve", "everyone_improves", "left_alone_50", "improved_50")


def changes(name):
    """Change in recall@5 hits, one row per quantity and one column per (query, correct tool) pair."""
    hits = (np.load(RANKS / f"{name}-expanded.npz")["ranks"] <= 5).mean(2)
    half, start = LEVELS.index(0.5), hits[0, 0]
    return np.stack([hits[0, 1], hits[-1, 1], hits[half, 0], hits[half, 1]]) - start


def profile_fit(tools, texts):
    """For each tool, how much of its added profile MiniLM can read."""
    tokenizer = MiniLM().tokenizer

    def tokens(kind):
        docs = [texts[kind][t] for t in tools]
        return [e.ids[:sum(e.attention_mask)] for i in range(0, len(docs), 500)
                for e in tokenizer.encode_batch(docs[i:i + 500])]

    return np.array(["none" if o == e else "part" if len(e) == MAX_TOKENS else "all"
                     for o, e in zip(tokens("original"), tokens("expanded"))])


def main():
    queries = load_queries()
    n_gold = np.array([len(g) for *_, g in queries])
    query = np.repeat(np.arange(len(queries)), n_gold)
    text = np.unique([q for _, q, _ in queries], return_inverse=True)[1][query]
    source = np.unique([s for s, *_ in queries], return_inverse=True)[1][query]
    per_source = np.bincount(source, 1 / n_gold[query])
    weight = 1 / n_gold[query]
    ids, texts = load_tools(SAMPLE)
    row = {t: i for i, t in enumerate(ids)}
    tools, tool = np.unique([row[g] for *_, gold in queries for g in gold], return_inverse=True)
    fit = profile_fit(tools, texts)[tool]

    groups = [("minilm", f"MiniLM reads {f} of the profile", weight * (fit == f)) for f in ("none", "part", "all")]
    groups += [(m, "every benchmark counts the same", weight / per_source[source]) for m in ("bm25", *MODELS)]
    with open(RESULTS / "checks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("retriever group share_of_weight quantity estimate low95 high95".split())
        for name, label, wt in groups:
            rng = np.random.default_rng(1)
            top = np.stack([np.bincount(text, wt * c) for c in changes(name)])
            bottom = np.bincount(text, wt)
            n = len(bottom)
            boot = np.array([(top @ k) / (bottom @ k) for k in
                             (np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(DRAWS))])
            low, high = np.percentile(boot, [2.5, 97.5], axis=0)
            for q, *values in zip(QUANTITIES, top.sum(1) / bottom.sum(), low, high):
                w.writerow([NAMES[name], label, f"{weight[wt > 0].sum() / weight.sum():.4f}", q,
                            *(f"{v:.5f}" for v in values)])


if __name__ == "__main__":
    main()
