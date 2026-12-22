# Evaluation

All tests here are small and internal. They guided design choices and are not contest
scores or estimates of accuracy on the whole corpus.

## Labels

Twenty Vietnamese queries were written from sampled keyframes in 20 video groups. The
source frame and matching neighbours, 28 positives in total, were fixed before any search.
Labelling was AI-assisted and had no independent annotator. Other correct frames may be
unlabelled, so a miss does not prove that a returned frame is wrong.

## SigLIP and SigLIP2 (19 November 2026)

Seventeen of the 20 queries, with saved planner output and the reranker off. The other
three had no planner output because of DNS errors.

| Configuration | Corpus | Hit@1 | Hit@5 | Hit@20 | Hit@100 | MRR@100 |
|---|---|---:|---:|---:|---:|---:|
| SigLIP, fusion | L01–L21 | 2 | 4 | 8 | 12 | 0.199 |
| SigLIP, image only | L01–L21 | 2 | 4 | 5 | 8 | 0.176 |
| **SigLIP2, fusion** | L01–L24 | 4 | 8 | 11 | 14 | 0.329 |
| SigLIP2, image only | L01–L24 | 4 | 9 | 12 | 13 | 0.350 |

- SigLIP2 did better although it searched a larger corpus.
- With SigLIP2, image-only search was about as good as fusion on this set. Fusion found one
  more target in the top 100. One query of difference can be noise.

## Qwen2.5-VL reranking (18 November 2026)

All 20 queries on the older SigLIP index, with the three failed queries counted as misses.

| Metric | Before | After |
|---|---:|---:|
| Hit@1 | 2/20 | 4/20 |
| Hit@5 | 4/20 | 6/20 |
| Hit@20 | 8/20 | 8/20 |
| Hit@100 | 12/20 | 12/20 |
| MRR@100 | 0.170 | 0.256 |

Reranking reorders the top 20, so it cannot recover a target that retrieval missed.
Median time for a completed query was 29.9 seconds.

## Tried and left off

| Experiment | Outcome |
|---|---|
| Caption rule that blocks contradicting attributes | No change in any main metric on 26 event queries |
| Cross-encoder caption reranking | Small gains on some queries, losses on others |

On a separate 10-sequence test, the correct video ranked first for 6 sequences, but a fully
labelled path appeared in the top 20 for only 2. Finding every frame of a sequence remains
the weakest part of the system.

## Reproducing

The raw runs use AIC frames and stay out of the repository. The latency benchmark has a
mode that needs no dataset:

```powershell
python tools/benchmark_search_latency.py --synthetic --n 100000
```
