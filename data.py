"""Download the three public datasets (pinned revisions) and read them."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

DATA = Path(__file__).parent / "data"
SPLITS = ("code", "customized", "web")
SOURCES = {
    "original": ("mangopy/ToolRet-Tools", "e06c38c75612b6536bd959e08cdd345894aba6a7"),
    "expanded": ("Lux1997/Tool-REX-Tools", "89a6d1eb463976a12febbbda0c4df6377d1bc067"),
    "queries": ("Lux1997/Tool-REX-Queries", "199fc50f6423ce24958a34e78a90ae5f9e80ccdf"),
}
SAMPLE = 20_000  # catalogue size used for the main runs
FILLER = "As noted above, nothing further is added in this section."


def download():
    for name, (repo, revision) in SOURCES.items():
        snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=DATA / name)


def make_texts(original, expanded):
    """Return the original, expanded and filler text of one tool.

    All three share the same JSON formatting, so they differ only in the added field.
    The filler field has as many words as the real profile but says nothing.
    """
    tool = json.loads(original)
    text = json.dumps(tool, ensure_ascii=False)
    parsed = json.loads(expanded)
    if isinstance(parsed, str):  # 11 entries are JSON strings holding broken JSON: keep that text
        expanded_text, profile_text = parsed, parsed[len(text) - 1:]
    else:
        expanded_text = json.dumps(parsed, ensure_ascii=False)
        profile_text = json.dumps(parsed.get("tool_profile", ""), ensure_ascii=False)
    words = (FILLER + " ").split()
    n = len(profile_text.split())
    filler = " ".join(words[i % len(words)] for i in range(n))
    return text, expanded_text, json.dumps({**tool, "tool_profile": filler}, ensure_ascii=False)


def load_tools(size=None):
    """Return tool ids and a dict of four aligned text lists: original, expanded, filler, swapped.

    Swapped gives each tool the real profile of a random other tool.
    With a size, keep every tool that is a correct answer and fill up with random others.
    """
    def rows(name):
        return {r["id"]: r["documentation"] for split in SPLITS
                for r in pq.read_table(next((DATA / name / split).glob("*.parquet"))).to_pylist()}

    original, expanded = rows("original"), rows("expanded")
    assert original.keys() == expanded.keys()
    ids = list(original)
    if size:
        gold = {g for *_, tools in load_queries() for g in tools}
        others = [i for i in ids if i not in gold]
        picked = np.random.default_rng(0).choice(len(others), size - len(gold), replace=False)
        keep = gold | {others[i] for i in picked}
        ids = [i for i in ids if i in keep]
    texts = [make_texts(original[i], expanded[i]) for i in ids]
    texts = dict(zip(("original", "expanded", "filler"), zip(*texts)))
    assert all(e.startswith(o[:-1]) for o, e in zip(texts["original"], texts["expanded"]))
    donors = np.random.default_rng(1).permutation(len(ids))
    texts["swapped"] = swap_profiles(texts["original"], texts["expanded"], donors)
    return ids, texts


def swap_profiles(original, expanded, donors):
    """Append the profile of tool donors[i] to the original text of tool i."""
    return [o[:-1] + expanded[j][len(original[j]) - 1:] for o, j in zip(original, donors)]


def load_queries():
    """Return a list of (source benchmark, query text, [correct tool ids])."""
    out = []
    for path in sorted((DATA / "queries").glob("*/*.parquet")):
        for r in pq.read_table(path, columns=["query", "labels"]).to_pylist():
            gold = list(dict.fromkeys(label["id"] for label in json.loads(r["labels"])))
            out.append((path.parent.name, r["query"], gold))
    return out
