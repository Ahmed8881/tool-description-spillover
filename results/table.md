Recall@5, in points (0 to 100). Brackets are 95% intervals.

| Retriever | Added text | Nobody improved | All improved minus nobody | First tool to improve gains | Unimproved tool loses, 50% adoption | Unimproved tool loses, last one left | Share of gain offset, 50% |
|---|---|---|---|---|---|---|---|
| BM25 | real profile | 38.2 | +2.3 [+1.8, +2.8] | +8.1 [+7.6, +8.7] | -3.3 [-3.6, -3.0] | -5.4 [-5.9, -4.9] | +73 [+62, +86] (%) |
| BM25 | real profile, with the fix | 38.2 | +2.3 [+1.8, +2.8] | +1.9 [+1.4, +2.5] | -0.6 [-0.8, -0.3] | -1.1 [-1.5, -0.7] | +26 [+14, +43] (%) |
| BM25 | filler | 38.2 | -0.9 [-1.2, -0.6] | -4.2 [-4.7, -3.8] | +1.3 [+1.1, +1.5] | +2.7 [+2.4, +3.0] | no clear gain |
| BM25 | another tool's profile | 38.2 | -6.8 [-7.3, -6.3] | -4.9 [-5.4, -4.4] | -1.6 [-1.9, -1.3] | -2.6 [-3.0, -2.2] | no clear gain |
| MiniLM | real profile | 29.6 | +0.5 [+0.0, +1.0] | -2.0 [-2.5, -1.4] | +0.9 [+0.6, +1.1] | +2.4 [+2.0, +2.8] | no clear gain |
| MiniLM | real profile, with the fix | 29.6 | +0.5 [+0.0, +1.0] | +0.1 [-0.4, +0.7] | -0.1 [-0.3, +0.2] | +0.2 [-0.2, +0.6] | no clear gain |
| MiniLM | filler | 29.6 | -0.9 [-1.3, -0.4] | -2.4 [-2.8, -1.8] | +0.4 [+0.1, +0.6] | +1.4 [+1.0, +1.8] | no clear gain |
| Potion | real profile | 28.6 | +3.8 [+3.2, +4.4] | +13.1 [+12.4, +13.8] | -5.0 [-5.4, -4.6] | -7.7 [-8.3, -7.2] | +69 [+61, +79] (%) |
| Potion | real profile, with the fix | 28.6 | +3.8 [+3.2, +4.4] | +6.9 [+6.3, +7.6] | -1.7 [-2.0, -1.4] | -2.7 [-3.1, -2.3] | +34 [+27, +42] (%) |
| Potion | filler | 28.6 | -1.5 [-1.9, -1.1] | -7.7 [-8.3, -7.1] | +2.5 [+2.3, +2.8] | +6.5 [+6.0, +7.0] | no clear gain |
| Potion | another tool's profile | 28.6 | -9.3 [-10.0, -8.7] | -11.6 [-12.3, -11.0] | +1.3 [+1.0, +1.6] | +3.4 [+2.9, +3.8] | no clear gain |
| BM25, all 44,453 tools | real profile | 32.6 | +1.9 [+1.4, +2.4] | +8.4 [+7.8, +8.9] | -3.2 [-3.6, -2.9] | -5.2 [-5.7, -4.7] | +74 [+62, +89] (%) |

| Retriever | Added text | Benchmarks where the last unimproved tool loses | gains | of | Adoption with largest total loss |
|---|---|---|---|---|---|
| BM25 | real profile | 29 | 2 | 35 | 50% |
| BM25 | real profile, with the fix | 18 | 12 | 35 | 50% |
| BM25 | filler | 1 | 30 | 35 | 0% |
| BM25 | another tool's profile | 23 | 8 | 35 | 50% |
| MiniLM | real profile | 4 | 26 | 35 | 0% |
| MiniLM | real profile, with the fix | 13 | 12 | 35 | 25% |
| MiniLM | filler | 8 | 25 | 35 | 10% |
| Potion | real profile | 32 | 0 | 35 | 50% |
| Potion | real profile, with the fix | 23 | 5 | 35 | 50% |
| Potion | filler | 2 | 31 | 35 | 0% |
| Potion | another tool's profile | 5 | 28 | 35 | 0% |
| BM25, all 44,453 tools | real profile | 27 | 3 | 35 | 50% |
