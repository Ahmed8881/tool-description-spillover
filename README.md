# Do better tool descriptions help every tool, or push the unimproved ones down?

AI agents with many tools use a search step to pick a few candidates for each request. Longer, clearer tool descriptions are known to help that search when every tool gets one. In practice only some tool authors will improve theirs. This project asks what happens in between: when a share of the catalogue is improved, how much of the gain is cancelled because correct tools that were not improved get pushed down?

## Answer

It depends on the search method. In two of the three tested here, the gains of early improvers are cancelled, fully or mostly, by losses on other queries. The two are not a direct swap: an improved tool moves up on the queries it answers, and it also gets in the way on queries where another tool is the right answer.

- **BM25 (word matching).** The first tool to improve gains 8.1 points of recall@5 [7.6, 8.7]. If everyone improves, the gain is only 2.3 points [1.8, 2.8]. A tool left alone loses 3.3 points [3.0, 3.6] when half the others improve, and 5.4 [4.9, 5.9] when all the others do.
- **At 10% adoption the catalogue as a whole does not measurably improve.** The change is -0.1 points [-0.2, +0.1]. At 50% adoption, 73% [62%, 86%] of what improved tools gain is cancelled by what the others lose.
- **Potion (averaged word vectors)** shows the same pattern, more strongly.
- **MiniLM (a small transformer) goes the other way.** Improved tools do slightly worse than before until most tools are improved, and tools left alone gain a little. So the push-down effect is not a general law of tool search. The 256-token limit does not explain the penalty: tools whose whole profile MiniLM can read lose the most, -4.4 points [-5.2, -3.6] for the first to improve, and those whose profile is cut off entirely do not change (+0.1 [-0.5, +0.6]).
- **Length does not cause the push-down, and for BM25 relevant content is only part of it.** Adding the same number of filler words hurts the tool that adds them and helps the others, with all three methods. Giving each tool the real profile of a random other tool still costs BM25 tools left alone 1.6 points [1.3, 1.9] at 50% adoption, about half of the 3.3. So profile wording pushes others down even when it is wrong for the tool. With Potion a wrong profile does not do this: tools left alone gain 1.3 [1.0, 1.6]. This control was not run for MiniLM.
- **A simple fix protects tools left alone, but mostly moves gains around.** Rescaling scores within the improved and the unimproved group, for each query, cuts the BM25 loss at 50% adoption from 3.3 to 0.6 points and the Potion loss from 5.0 to 1.7. The result at full adoption is unchanged. The cost falls on early improvers: the first one gains 1.9 points instead of 8.1 with BM25. Over the whole catalogue at 50% adoption, the gain only goes from 0.6 to 0.8 points for BM25 and from 1.1 to 1.6 for Potion.

![Recall@5 of an improved tool and a tool left alone, against the share of other tools improved](results/figure.png)

Recall@5 is the share of correct tools found in the top five, averaged over queries. Numbers are in points out of 100, with 95% intervals.

| Method | Nobody improved | First to improve gains | Everyone improves, gain | Left alone at 50% | Last one left alone | Left alone at 50%, with the fix |
|---|---|---|---|---|---|---|
| BM25 | 38.2 | +8.1 [+7.6, +8.7] | +2.3 [+1.8, +2.8] | -3.3 [-3.6, -3.0] | -5.4 [-5.9, -4.9] | -0.6 [-0.8, -0.3] |
| MiniLM | 29.6 | -2.0 [-2.5, -1.4] | +0.5 [+0.0, +1.0] | +0.9 [+0.6, +1.1] | +2.4 [+2.0, +2.8] | -0.1 [-0.3, +0.2] |
| Potion | 28.6 | +13.1 [+12.4, +13.8] | +3.8 [+3.2, +4.4] | -5.0 [-5.4, -4.6] | -7.7 [-8.3, -7.2] | -1.7 [-2.0, -1.4] |

The loss to each tool left alone keeps growing up to full adoption. The total loss, which also counts how many tools are still left alone, is largest at 50% among the levels tested. [results/table.md](results/table.md) has the filler and wrong-profile rows and [results/results.csv](results/results.csv) has every level, recall@1 and nDCG@10.

## Run it

Python 3.12, no GPU.

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # .venv/bin/pip on Linux or macOS
.venv/Scripts/python run.py
.venv/Scripts/python -m pytest
```

`run.py` downloads the data and models (about 0.3 GB), then writes everything in `results/`. On a laptop with a 13th-generation Intel i7, 7.5 GB of RAM and other work running, the MiniLM embeddings took 59 minutes and everything after them a little over 30 minutes. Those parts were timed separately, not in one pass. A rerun can change the last digit of the MiniLM and Potion numbers, because tools with identical text tie and rounding decides which comes first. Finished steps are kept in `data/`, so delete that folder to start clean.

## How it works

1. `data.py` loads the ToolRet tools, the expanded version of each from Tool-DE (a language model added a short profile: function, tags, when to use), and 7,961 queries from 35 benchmarks with 14,106 query and correct-tool pairs. The original text is identical in both versions, so only the profile differs. The filler version adds the same number of words of an empty sentence. The wrong-profile version adds the profile of a random other tool.
2. `embed.py` turns tools and queries into vectors with MiniLM and Potion.
3. `sweep.py` and `ranking.py` draw 20 random orders in which tools get improved and test 0, 5, 10, 25, 50, 75 and 100% adoption. In each mixed catalogue every correct tool is ranked twice, once left alone and once improved, with all other tools fixed. The gap is then due to that tool's own text.
4. `analyze.py` computes the metrics. Intervals come from resampling queries and random orders 2,000 times.
5. `checks.py` splits the MiniLM result by how much of the profile it can read, and repeats the main numbers with every benchmark counting the same. These intervals resample queries only.

BM25 uses the word statistics expected at each adoption level. Recomputing them exactly for one random catalogue changed recall@5 by less than 0.05 points ([results/bm25_check.csv](results/bm25_check.csv)).

**Scale.** The main runs use a sample of 20,000 of the 44,453 tools: all 7,652 that are a correct answer to some query, plus random others. A timed pilot showed that embedding everything would take well over 90 minutes on this laptop. BM25 was also run on the full catalogue, with close to the same effects (left alone at 50%: -3.2 [-3.6, -2.9]). For the same reason a larger transformer, BGE-small, was replaced by Potion.

## What this does not show

- It measures search only, not whether an agent finishes its task.
- ToolRet collects older API datasets. It is not a set of live MCP servers.
- Only one transformer was tested, at 8-bit precision. It reads 256 word pieces, and for 25% of the sampled tools the added profile falls entirely past that point. Tools it reads in full differ from the others in more than length, so that split is not a controlled test. Larger encoders may behave differently.
- Adoption is random here. Real authors improve whole servers at once, and the fix assumes both groups cover similar topics.
- Some queries have valid tools that are not labelled as correct, so part of a "loss" may be one good tool replacing another.
- The intervals treat the 35 benchmarks as given. Resampling whole benchmarks gives wider ones, also in `results.csv`. For BM25 the loss at 50% becomes [2.2, 4.1] and the share cancelled [46%, 135%]. For MiniLM the penalty for improving first, [-4.4, +0.2], is then no longer clear.
- Queries are averaged directly, so large benchmarks count more. If every benchmark counts the same ([results/checks.csv](results/checks.csv)), the directions stay but the sizes move. At 50% adoption BM25 tools left alone lose 2.4 while improved ones gain 4.0. For Potion the loss, 4.0, is almost as large as the gain, 4.2.

## Related work

- Lu et al., [Tools are under-documented: Simple Document Expansion Boosts Tool Retrieval](https://arxiv.org/abs/2510.22670) (2025), the source of the expanded tools. It compares no expansion with full expansion.
- Shi et al., [Retrieval Models Aren't Tool-Savvy: Benchmarking Tool Retrieval for Large Language Models](https://arxiv.org/abs/2503.01763) (2025), the source of the original tools.
- Hasan et al., [Model Context Protocol (MCP) Tool Descriptions Are Smelly! Towards Improving AI Agent Efficiency with Augmented MCP Tool Descriptions](https://arxiv.org/abs/2602.14878) (2026) measures how augmented descriptions change agent success.
- Agyemang et al., [Cartograph: Federated Tool Discovery with Operator-Attested Retrieval for AI Agents](https://arxiv.org/abs/2609.30293) (2026) reports one partly improved catalogue of 374 tools, where recall@1 rose 4.1 points and recall@5 fell 4.0.
- Faghih et al., [Tool Preferences in Agentic LLMs are Unreliable](https://arxiv.org/abs/2505.18135) (2025) and Wang et al., [From Docs to Descriptions: Smell-Aware Evaluation of MCP Server Descriptions](https://arxiv.org/abs/2602.18914) (2026) study how edited descriptions change which tool a language model picks.
- Puerto et al., [C-SEO Bench: Does Conversational SEO Work?](https://arxiv.org/abs/2506.11097) (2025) varies the adoption rate of content optimisation for web documents and finds that gains shrink as more adopt it.

I searched arXiv and the web for partial adoption, mixed catalogues and document expansion in tool retrieval. I found no sweep over adoption levels for tool descriptions, but the search was short and may have missed one.

## Next question

Does the effect survive a second stage? If a reranker or the agent's own model chooses from the top 50, do the tools pushed out of the top five come back?

## Licence

The code is under the MIT licence. The datasets and models are downloaded at run time from their own pages and are not included. The tool dataset cards state no licence.
