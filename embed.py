"""Embed the sampled tools and all queries on the CPU with two dense models, one at a time.

MiniLM is a transformer that reads at most 256 word pieces. Potion is a table of word-piece vectors that are
averaged, so it is much weaker in principle but fast, and it reads every document in full.
"""
import csv
import time

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download, snapshot_download
from model2vec import StaticModel
from tokenizers import Tokenizer

from data import DATA, SAMPLE, load_queries, load_tools

EMB = DATA / "embeddings"
MAX_TOKENS = 256
BATCH = 16
THREADS = 5
MODELS = ("minilm", "potion")


def fetch(repo, revision, *files):
    return [hf_hub_download(repo, f, revision=revision, cache_dir=DATA / "models") for f in files]


class MiniLM:
    dim = 384

    def __init__(self):
        model, vocab = fetch("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9",
                             "onnx/model_quantized.onnx", "tokenizer.json")  # 8-bit export
        self.tokenizer = Tokenizer.from_file(vocab)
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def encode(self, texts):
        batch = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in batch], np.int64)
        mask = np.array([e.attention_mask for e in batch], np.int64)
        out = self.session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": ids * 0})[0]
        v = (out * mask[..., None]).sum(1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Potion:
    dim = 512

    def __init__(self):
        folder = snapshot_download("minishlab/potion-retrieval-32M", cache_dir=DATA / "models",
                                   revision="6fc8051fab2a1e0ee76689cf08c853792ac285e7",
                                   allow_patterns=["*.json", "*.safetensors", "README.md"])
        self.model = StaticModel.from_pretrained(folder)

    def encode(self, texts):
        v = self.model.encode(texts, max_length=None)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def embed_file(encoder, texts, path):
    """Write float16 vectors to disk as they are made. A half-written file keeps the .part name."""
    if path.exists():
        return
    start, part = time.time(), path.with_suffix(".part")
    out = np.lib.format.open_memmap(part, mode="w+", dtype=np.float16, shape=(len(texts), encoder.dim))
    order = np.argsort([len(t) for t in texts], kind="stable")  # similar lengths together: less padding
    for i in range(0, len(order), BATCH):
        rows = order[i:i + BATCH]
        out[rows] = encoder.encode([texts[r] for r in rows])
        if i % (BATCH * 200) == 0:
            print(f"{path.stem}: {i}/{len(texts)} after {time.time() - start:.0f} s", flush=True)
    out.flush()
    del out
    part.rename(path)
    print(f"{path.stem}: done, {time.time() - start:.0f} s", flush=True)


def report_truncation(tokenizer, texts, path):
    """How many tools MiniLM cannot read in full, and how many lose the whole added field."""
    def tokens(name):
        return [[e.ids[:sum(e.attention_mask)] for e in tokenizer.encode_batch(texts[name][i:i + 500])]
                for i in range(0, len(texts[name]), 500)]

    tokens = {name: [t for chunk in tokens(name) for t in chunk] for name in texts}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "share_truncated", "share_added_field_fully_cut"])
        for name, docs in tokens.items():
            cut = np.mean([len(t) == MAX_TOKENS for t in docs])
            same = 0 if name == "original" else np.mean([a == b for a, b in zip(docs, tokens["original"])])
            w.writerow([name, f"{cut:.4f}", f"{same:.4f}"])


def main():
    EMB.mkdir(parents=True, exist_ok=True)
    _, texts = load_tools(SAMPLE)
    queries = [q for _, q, _ in load_queries()]
    for name, model in zip(MODELS, (MiniLM, Potion)):
        encoder = model()
        embed_file(encoder, queries, EMB / f"{name}-queries.npy")
        for kind in texts:
            if (name, kind) == ("minilm", "swapped"):
                continue  # about half an hour more; this control is run for BM25 and Potion only
            embed_file(encoder, texts[kind], EMB / f"{name}-{kind}.npy")
        if name == "minilm":
            report_truncation(encoder.tokenizer, texts, DATA.parent / "results" / "truncation.csv")
        del encoder


if __name__ == "__main__":
    main()
