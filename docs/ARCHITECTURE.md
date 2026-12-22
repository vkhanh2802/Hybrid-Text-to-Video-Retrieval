# Architecture

## Offline indexing

Each keyframe is identified by `(video_id, frame_id)`. The source CSV maps the image
number to the original frame index and timestamp, and every index is joined through it.

| Step | Model or engine | Output |
|---|---|---|
| Image embedding | `timm/ViT-B-16-SigLIP2-384` | 768-d vectors in Milvus |
| Captioning | InternVL3.5-1B or BLIP | One caption per keyframe |
| Caption embedding | `all-MiniLM-L6-v2` | 384-d vectors in FAISS |
| Text extraction (optional) | PaddleOCR | SQLite FTS5 index |

Model revisions are pinned in [`config/models.json`](../config/models.json). Caption
manifests carry checksums, so an index that does not match its source is rejected.

## Online search

1. **Plan** ([`structure_query.py`](../kis/structure_query.py),
   [`llm.py`](../kis/llm.py)). The LLM returns schema-checked JSON with per-channel
   queries, entities, and ordered events. [`planner_fallback.py`](../kis/planner_fallback.py)
   can switch to a second provider on failure.
2. **Retrieve** ([`visual.py`](../kis/visual.py), [`text.py`](../kis/text.py)). SigLIP2,
   BM25, and MiniLM each return their own ranking. Queries are encoded in batches and cached.
3. **Fuse** ([`ranking.py`](../kis/ranking.py)). Weighted reciprocal rank fusion:

   $$\text{score}(d) = \sum_c w_c \, \frac{k + 1}{k + \text{rank}_c(d)}, \quad k = 60$$

   The weights are 0.5 for images, 0.2 for BM25, and 0.3 for semantic captions.
4. **Add object evidence** ([`objects.py`](../kis/objects.py)). Detected objects that match
   the query raise a score; missing detections never lower it.
5. **Rerank** ([`vlm_reranker.py`](../kis/vlm_reranker.py)). Qwen2.5-VL-3B scores the top 20
   images against the query. A failed score leaves the retrieval score unchanged.
6. **Return** 200 distinct frames ([`result_pool.py`](../kis/result_pool.py)).

## Event sequences

When the planner finds ordered events, [`event_retrieval.py`](../kis/event_retrieval.py)
picks up to 12 candidate videos and scores their frames against every event.
[`temporal.py`](../kis/temporal.py) then finds the best ordered path in
$O(\text{events} \times \text{frames})$ time. It maximises the number of supported events
first, then the score minus a gap penalty. Consecutive events may be at most 60 seconds
apart, and an event without enough evidence is reported as missing.

A sequence is a suggestion based on similarity. The system does not verify the action.

## DRES integration

[`dres.py`](../kis/dres.py) and [`dres_api.py`](../kis/dres_api.py) handle login, task
polling, media, and submission. A submission needs a one-use preview token, and results
are dropped if the active task changed during the search. Session data stays in memory.

## Deployment

- **Local:** web app, Milvus, and models on one machine.
- **Remote worker:** [`school_worker.py`](../kis/school_worker.py) serves retrieval from a
  CPU server, using exact cosine search instead of Milvus.
  [`remote_worker.py`](../kis/remote_worker.py) calls it through an SSH tunnel with a
  token, and refuses to run if the two sides have different model settings.
