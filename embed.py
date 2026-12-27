"""Embed the sampled tools and all queries with two small encoders, one at a time, on the CPU."""
import csv
import time

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from data import DATA, SAMPLE, load_queries, load_tools

EMB = DATA / "embeddings"
MAX_TOKENS = 256
BATCH = 16
THREADS = 5
MODELS = {  # 8-bit ONNX exports: repo, revision, pooling, text put before each query
    "minilm": ("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9", "mean", ""),
    "bge": ("Xenova/bge-small-en-v1.5", "ea104dacec62c0de699686887e3f920caeb4f3e3", "first",
            "Represent this sentence for searching relevant passages: "),
}


class Encoder:
    def __init__(self, name):
        repo, revision, self.pooling, self.query_prefix = MODELS[name]
        model, vocab = (hf_hub_download(repo, f, revision=revision, cache_dir=DATA / "models")
                        for f in ("onnx/model_quantized.onnx", "tokenizer.json"))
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
        v = out[:, 0] if self.pooling == "first" else (out * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed_file(encoder, texts, path):
    """Write float16 vectors to disk as they are made. A half-written file keeps the .part name."""
    if path.exists():
        return
    start, part = time.time(), path.with_suffix(".part")
    out = np.lib.format.open_memmap(part, mode="w+", dtype=np.float16, shape=(len(texts), 384))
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
    """How many tools the encoders cannot read in full, and how many lose the whole added field."""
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
    for name in MODELS:
        encoder = Encoder(name)
        embed_file(encoder, [encoder.query_prefix + q for q in queries], EMB / f"{name}-queries.npy")
        for kind in texts:
            embed_file(encoder, texts[kind], EMB / f"{name}-{kind}.npy")
        if name == "minilm":  # both encoders use the same word pieces
            report_truncation(encoder.tokenizer, texts, DATA.parent / "results" / "truncation.csv")
        del encoder


if __name__ == "__main__":
    main()
