"""Turn ranks into the main table, the full result file and the figure."""
import csv

import matplotlib
import numpy as np

from data import load_queries
from sweep import LEVELS, RANKS, RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DRAWS = 2000
NAMES = {"bm25": "BM25", "minilm": "MiniLM", "potion": "Potion", "bm25_full": "BM25, all 44,453 tools"}
TEXTS = {"expanded": "real profile", "expanded-normalised": "real profile, with the fix", "filler": "filler",
         "swapped": "another tool's profile"}


def pair_values(ranks, query):
    """Per (query, correct tool) share of each metric. Summing over pairs and dividing by the
    number of queries gives the usual recall@k and nDCG@10."""
    n_gold = np.bincount(query)[query]
    discount = 1 / np.log2(np.arange(1, 11) + 1)
    ideal = np.cumsum(discount)[np.minimum(n_gold, 10) - 1]
    gain = np.append(np.insert(discount, 0, 0), 0).astype(np.float32)  # indexed by rank, 11 = missed
    return {"recall@1": (ranks <= 1) / n_gold,
            "recall@5": (ranks <= 5) / n_gold,
            "ndcg@10": gain[ranks] / ideal}


def summarise(m, p):
    """m[..., level, version] is a mean metric, version 0 = left alone, 1 = improved.

    p holds the levels, the first being 0.
    """
    alone, improved = m[..., 0], m[..., 1]
    start = alone[..., :1]
    spillover, adopter_gain = alone - start, improved - start
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = -(1 - p) * spillover / (p * adopter_gain)
    return {"left_alone": alone, "improved": improved, "spillover": spillover, "adopter_gain": adopter_gain,
            "advantage": improved - alone,
            "catalogue_gain": p * adopter_gain + (1 - p) * spillover, "offset_share": offset}


def bootstrap(values, cluster, query, rng):
    """Resample query groups and random assignments together.

    values[level, version, repeat, pair]. Returns the point mean and draws of it.
    """
    n_groups = cluster.max() + 1
    size = np.bincount(cluster[np.unique(query, return_index=True)[1]], minlength=n_groups)
    flat = values.reshape(-1, values.shape[-1])
    summed = np.stack([np.bincount(cluster, v, n_groups) for v in flat])  # rows: level x version x repeat
    shape = values.shape[:3]
    point = (summed.sum(1) / size.sum()).reshape(shape).mean(-1)
    out = np.empty((DRAWS, *shape[:2]))
    for d in range(DRAWS):
        w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        mean = (summed @ w / (size @ w)).reshape(shape)
        out[d] = mean[..., rng.integers(0, shape[2], shape[2])].mean(-1)
    return point, out


def main():
    queries = load_queries()
    query = np.repeat(np.arange(len(queries)), [len(g) for *_, g in queries])
    # The same sentence can appear as several queries, so resample by sentence.
    by_text = np.unique([q for _, q, _ in queries], return_inverse=True)[1][query]
    by_source = np.unique([s for s, *_ in queries], return_inverse=True)[1][query]
    p = np.array(LEVELS)
    rows, curves, notes = [], {}, []
    files = [(n, a, RANKS / f"{n}-{a}.npz") for n in NAMES for a in TEXTS]
    for name, added, file in files:
        if not file.exists():  # the full catalogue is run with the real profile only
            continue
        ranks = np.load(file)["ranks"]
        for metric, values in pair_values(ranks, query).items():
            point, draws = bootstrap(values, by_text, query, np.random.default_rng(1))
            est, dist = summarise(point, p), summarise(draws, p)
            source_dist = summarise(bootstrap(values, by_source, query, np.random.default_rng(1))[1], p)
            for quantity in est:
                lo, hi = np.percentile(dist[quantity], [2.5, 97.5], axis=0)
                slo, shi = np.percentile(source_dist[quantity], [2.5, 97.5], axis=0)
                for l, level in enumerate(LEVELS):
                    rows.append([name, added, metric, quantity, level,
                                 *(f"{x[l]:.5f}" for x in (est[quantity], lo, hi, slo, shi))])
                if metric == "recall@5":
                    curves[name, added, quantity] = est[quantity], lo, hi
            if metric == "recall@5":
                per_source = np.array([values[-1, 0][:, by_source == s].sum() - values[0, 0][:, by_source == s].sum()
                                       for s in range(by_source.max() + 1)])
                loss = -(1 - p) * est["spillover"]
                notes.append([name, added, int((per_source < -1e-3).sum()), int((per_source > 1e-3).sum()),
                              len(per_source), LEVELS[int(np.argmax(loss))]])
    with open(RESULTS / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("retriever added_text metric quantity adoption estimate low95 high95 low95_by_source high95_by_source".split())
        w.writerows(rows)
    write_table(curves, notes)
    draw(curves, 100 * p)


def cell(curves, key, level, scale=100, digits=1):
    est, lo, hi = (x[LEVELS.index(level)] * scale for x in curves[key])
    return f"{est:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def write_table(curves, notes):
    lines = ["Recall@5, in points (0 to 100). Brackets are 95% intervals.", "",
             "| Retriever | Added text | Nobody improved | All improved minus nobody | First tool to improve gains | "
             "Unimproved tool loses, 50% adoption | Unimproved tool loses, last one left | Share of gain offset, 50% |",
             "|---|---|---|---|---|---|---|---|"]
    for name, added in dict.fromkeys(k[:2] for k in curves):
        c = (name, added)
        # An offset share means nothing when the improved tools did not clearly gain.
        gains = curves[*c, "adopter_gain"][1][LEVELS.index(0.5)] > 0
        lines.append(f"| {NAMES[name]} | {TEXTS[added]} | {100 * curves[*c, 'left_alone'][0][0]:.1f} | "
                     f"{cell(curves, (*c, 'adopter_gain'), 1)} | {cell(curves, (*c, 'adopter_gain'), 0)} | "
                     f"{cell(curves, (*c, 'spillover'), 0.5)} | {cell(curves, (*c, 'spillover'), 1)} | "
                     f"{cell(curves, (*c, 'offset_share'), 0.5, 100, 0) + ' (%)' if gains else 'no clear gain'} |")
    lines += ["", "| Retriever | Added text | Benchmarks where the last unimproved tool loses | gains | of | "
              "Adoption with largest total loss |", "|---|---|---|---|---|---|"]
    lines += [f"| {NAMES[n]} | {TEXTS[a]} | {down} | {up} | {of} | {100 * peak:.0f}% |" for n, a, down, up, of, peak in notes]
    text = "\n".join(lines) + "\n"
    (RESULTS / "table.md").write_text(text, encoding="utf-8")
    print(text)


def draw(curves, x):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    series = (("improved", "expanded", "Improved tool", "#1f6fb2", "-"),
              ("left_alone", "expanded", "Tool left alone", "#c8501e", "-"),
              ("left_alone", "filler", "Tool left alone, others add filler", "#777777", "--"))
    for ax, name in zip(axes, ("bm25", "minilm", "potion")):
        for quantity, added, label, colour, style in series:
            est, lo, hi = (100 * v for v in curves[name, added, quantity])
            ax.plot(x, est, style, color=colour, marker="o", ms=4, label=label)
            ax.fill_between(x, lo, hi, color=colour, alpha=0.15, lw=0)
        ax.set_title(NAMES[name])
        ax.set_xlabel("Other tools with improved descriptions (%)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Recall@5 (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS / "figure.png", dpi=160)


if __name__ == "__main__":
    main()
