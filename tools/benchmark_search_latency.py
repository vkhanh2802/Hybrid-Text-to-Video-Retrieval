"""Synthetic and live HTTP search latency benchmark for KIS Framefinder.

Usage:
  Synthetic (no dataset, models, or network required):
    python tools/benchmark_search_latency.py --synthetic --n 100000

  Live server (--url):
    python tools/benchmark_search_latency.py --url http://127.0.0.1:8000 --repeats 3
"""

import argparse
import gzip
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_QUERIES = (
    "A person cooking food in a kitchen.",
    "A person wearing a helmet riding a motorcycle on a street.",
    "A city skyline at sunset with buildings and water.",
    "Two people sitting on a boat on a river.",
    "A woman in a red shirt speaking into a microphone.",
    "A football match with players running on a green field.",
    "A farmer harvesting vegetables in a field.",
    "A crowded market with people buying fruit.",
    "A train arriving at a railway station.",
    "A person using a computer in an office.",
)

_SYNTHETIC_SCENES = (
    "A presenter wearing a dark blazer stands beside an interactive digital screen in a bright conference hall, gesturing toward analytical charts while attendees take notes in rows of chairs.",
    "A street vendor prepares steaming noodles over a portable gas stove beneath colorful market awnings as pedestrians walk past parked scooters and wooden crates of fresh produce.",
    "Two cyclists wearing reflective vests and helmets ride along a riverside asphalt path lined with green trees, street lamps, and distant apartment towers under a partly cloudy sky.",
    "A technician in blue coveralls inspects an industrial control panel inside a clean workshop, holding a digital multimeter while monitoring status indicators on a wall display.",
    "Volunteers wearing bright orange jackets distribute bottled water and boxed supplies from the back of a white cargo van parked beside a community center entrance.",
)


def summary(values):
    values = sorted(float(v) for v in values)
    if not values:
        raise ValueError("Cannot summarize empty values")
    position = (len(values) - 1) * .95
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return {
        "count": len(values),
        "median": statistics.median(values),
        "p95": values[lower] + (values[upper] - values[lower]) * (position - lower),
        "min": values[0],
        "max": values[-1],
        "mean": statistics.mean(values),
    }


def _normalized_matrix(rng, rows, dim):
    import numpy as np

    matrix = rng.standard_normal((rows, dim), dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, np.float32(1.0))
    return (matrix / norms).astype(np.float32, copy=False)


def _exact_visual_parity(loop_results, batch_results, tol=1e-5):
    if len(loop_results) != len(batch_results):
        return False
    for rows_a, rows_b in zip(loop_results, batch_results):
        if len(rows_a) != len(rows_b):
            return False
        for a, b in zip(rows_a, rows_b):
            if (a["video_id"], a["frame_id"], a["keyframe_n"]) != (b["video_id"], b["frame_id"], b["keyframe_n"]):
                return False
            if abs(float(a["score"]) - float(b["score"])) > tol:
                return False
    return True


def _benchmark_exact_visual(rng, n, repeats, top_k):
    from kis.school_worker import ExactVisualIndex

    matrix = _normalized_matrix(rng, n, 768)
    index = ExactVisualIndex.__new__(ExactVisualIndex)
    index.matrix = matrix
    index.rows = [
        {"video_id": f"L01_V{i // 1000:03d}", "frame_id": i % 1000, "keyframe_n": (i % 1000) + 1}
        for i in range(n)
    ]
    index.image_numbers = {}
    index.row_of = {}

    effective_top_k = min(int(top_k), max(1, n))
    # Warmup BLAS / NumPy paths before timing.
    warm_q = _normalized_matrix(rng, 2, 768)
    index.search(warm_q[0], top_k=effective_top_k)
    index.search_many(warm_q, top_k=effective_top_k)

    results = {}
    for k in (4, 10):
        queries = _normalized_matrix(rng, k, 768)
        loop_ref = [index.search(q, top_k=effective_top_k) for q in queries]
        batch_ref = index.search_many(queries, top_k=effective_top_k)
        parity_ok = _exact_visual_parity(loop_ref, batch_ref)

        loop_times = []
        batch_times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            [index.search(q, top_k=effective_top_k) for q in queries]
            loop_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            index.search_many(queries, top_k=effective_top_k)
            batch_times.append(time.perf_counter() - t0)

        loop_summary = summary(loop_times)
        batch_summary = summary(batch_times)
        speedup = (
            loop_summary["median"] / batch_summary["median"]
            if batch_summary["median"] > 0
            else None
        )
        results[f"k={k}"] = {
            "k": k,
            "top_k": effective_top_k,
            "parity_ok": parity_ok,
            "loop": loop_summary,
            "search_many": batch_summary,
            "speedup": speedup,
        }
    return results


def _benchmark_faiss(rng, n, repeats, top_k):
    import numpy as np

    try:
        import faiss
    except ImportError:
        return {"skipped": True, "reason": "faiss not installed"}

    matrix = _normalized_matrix(rng, n, 384)
    index = faiss.IndexFlatIP(384)
    index.add(matrix)

    effective_top_k = min(int(top_k), max(1, n))
    warm_q = _normalized_matrix(rng, 2, 384)
    index.search(warm_q[:1], effective_top_k)
    index.search(warm_q, effective_top_k)

    by_k = {}
    for k in (4, 10):
        queries = _normalized_matrix(rng, k, 384)
        loop_pairs = [index.search(q[np.newaxis, :], effective_top_k) for q in queries]
        loop_scores = np.vstack([pair[0] for pair in loop_pairs])
        loop_ids = np.vstack([pair[1] for pair in loop_pairs])
        batch_scores, batch_ids = index.search(queries, effective_top_k)
        parity_ok = bool(
            np.array_equal(loop_ids, batch_ids)
            and np.allclose(loop_scores, batch_scores, atol=1e-5)
        )

        loop_times = []
        batch_times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            [index.search(q[np.newaxis, :], effective_top_k) for q in queries]
            loop_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            index.search(queries, effective_top_k)
            batch_times.append(time.perf_counter() - t0)

        loop_summary = summary(loop_times)
        batch_summary = summary(batch_times)
        speedup = (
            loop_summary["median"] / batch_summary["median"]
            if batch_summary["median"] > 0
            else None
        )
        by_k[f"k={k}"] = {
            "k": k,
            "top_k": effective_top_k,
            "parity_ok": parity_ok,
            "loop": loop_summary,
            "search_many": batch_summary,
            "speedup": speedup,
        }
    return {"skipped": False, "dim": 384, "results": by_k}


def _build_synthetic_caption(idx, target_bytes=1536):
    base = _SYNTHETIC_SCENES[idx % len(_SYNTHETIC_SCENES)]
    parts = [
        f"Segment {idx:04d} in video L{(idx % 20) + 1:02d}_V{(idx % 30) + 1:03d} at frame {(idx * 17) % 9000}. {base}",
        f"Visible text includes SIGN_{(idx % 50) + 1:02d}, banner code KIS-{(idx % 900) + 100}, and timestamp 00:{(idx % 50) + 10:02d}:{(idx * 7) % 60:02d}.",
        "Additional background objects include chairs, tables, monitors, signs, bags, lighting fixtures, and seated participants facing forward.",
    ]
    text = " ".join(parts)
    while len(text) < target_bytes:
        text = f"{text} {_SYNTHETIC_SCENES[(idx + len(text)) % len(_SYNTHETIC_SCENES)]}"
    return text[:target_bytes]


def _benchmark_payload_gzip(repeats):
    from kis.school_worker import _compact_temporal_diagnostics

    candidate_count = 200
    candidates = []
    for i in range(candidate_count):
        caption = _build_synthetic_caption(i, target_bytes=1536)
        candidates.append(
            {
                "video_id": f"L{(i % 20) + 1:02d}_V{(i % 30) + 1:03d}",
                "frame_id": (i * 13) % 5000,
                "keyframe_n": (i % 400) + 1,
                "score": round(0.95 - i * 0.002, 6),
                "fusion_score": round(0.88 - i * 0.0015, 6),
                "visual_score": round(0.42 - i * 0.001, 6),
                "bm25_score": round(12.5 - i * 0.03, 6),
                "semantic_score": round(0.71 - i * 0.001, 6),
                "object_score": round(0.25, 6),
                "caption": caption,
                "retrieval_text": caption,
                "evidence": {"matched_queries": [0, 1], "objects": ["person", "screen", "chair"]},
            }
        )

    events = []
    for event_idx in range(3):
        streams = {}
        for stream_name in ("visual", "bm25", "semantic"):
            hits = []
            for hit_idx in range(100):
                vid = f"L{((event_idx * 100 + hit_idx) % 20) + 1:02d}_V{(hit_idx % 25) + 1:03d}"
                frame_id = (hit_idx * 29 + event_idx * 7) % 4000
                keyframe_n = (hit_idx % 300) + 1
                snippet = _build_synthetic_caption(event_idx * 100 + hit_idx, target_bytes=320)
                hits.append(
                    {
                        "video_id": vid,
                        "frame_id": frame_id,
                        "keyframe_n": keyframe_n,
                        "score": round(0.85 - hit_idx * 0.005, 6),
                        "retrieval_text": snippet,
                        "caption": snippet,
                        "image_path": f"data/{vid[:3]}/{vid}/{keyframe_n:03d}.jpg",
                    }
                )
            streams[stream_name] = hits
        events.append(
            {
                "event_index": event_idx,
                "action": f"action_{event_idx}",
                "role": "anchor" if event_idx == 0 else "follow_up",
                "streams": streams,
            }
        )

    temporal_raw = {
        "status": "applied",
        "events_count": len(events),
        "events": events,
    }
    temporal_compacted = _compact_temporal_diagnostics(temporal_raw)

    stage_seconds = {"visual": 0.045, "bm25": 0.012, "semantic": 0.031, "temporal": 0.028}
    raw_payload = {
        "candidates": candidates,
        "diagnostics": {"temporal": temporal_raw, "stage_seconds": stage_seconds},
    }
    compacted_payload = {
        "candidates": candidates,
        "diagnostics": {"temporal": temporal_compacted, "stage_seconds": stage_seconds},
    }

    temporal_raw_bytes = len(json.dumps(temporal_raw, allow_nan=False).encode("utf-8"))
    temporal_compacted_bytes = len(json.dumps(temporal_compacted, allow_nan=False).encode("utf-8"))
    raw_bytes = json.dumps(raw_payload, allow_nan=False).encode("utf-8")
    compacted_bytes = json.dumps(compacted_payload, allow_nan=False).encode("utf-8")

    # Warmup compression
    gzipped = gzip.compress(compacted_bytes, compresslevel=1)
    compress_iters = max(int(repeats), 5)
    compress_times = []
    for _ in range(compress_iters):
        t0 = time.perf_counter()
        gzipped = gzip.compress(compacted_bytes, compresslevel=1)
        compress_times.append(time.perf_counter() - t0)

    gzip_bytes = len(gzipped)
    return {
        "candidate_count": candidate_count,
        "avg_caption_bytes": round(sum(len(c["caption"].encode("utf-8")) for c in candidates) / candidate_count, 2),
        "raw_payload_bytes": len(raw_bytes),
        "compacted_payload_bytes": len(compacted_bytes),
        "temporal_raw_bytes": temporal_raw_bytes,
        "temporal_compacted_bytes": temporal_compacted_bytes,
        "temporal_compaction_ratio": temporal_raw_bytes / temporal_compacted_bytes if temporal_compacted_bytes else None,
        "gzip_bytes": gzip_bytes,
        "gzip_ratio": len(compacted_bytes) / gzip_bytes if gzip_bytes else None,
        "raw_to_gzip_ratio": len(raw_bytes) / gzip_bytes if gzip_bytes else None,
        "compresslevel": 1,
        "compress_seconds": summary(compress_times),
    }


def run_synthetic_benchmark(*, n=100000, repeats=5, seed=42, top_k=100):
    if n < 1:
        raise ValueError("--n must be >= 1")
    if repeats < 1:
        raise ValueError("--repeats must be >= 1")
    if top_k < 1 or top_k > 6400:
        raise ValueError("--top-k must be between 1 and 6400")

    import numpy as np

    started = time.perf_counter()
    rng = np.random.default_rng(seed)

    exact_visual = _benchmark_exact_visual(rng, n, repeats, top_k)
    faiss_bench = _benchmark_faiss(rng, n, repeats, top_k)
    gzip_bench = _benchmark_payload_gzip(repeats)

    return {
        "mode": "synthetic",
        "n": int(n),
        "repeats": int(repeats),
        "seed": int(seed),
        "top_k": int(top_k),
        "total_seconds": time.perf_counter() - started,
        "exact_visual_index": exact_visual,
        "faiss_index_flat_ip": faiss_bench,
        "payload_gzip": gzip_bench,
    }


def post_search(url, query, timeout=120.0):
    endpoint = url.rstrip("/") + "/api/search"
    body = json.dumps({"query": query}).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {endpoint} failed with HTTP {exc.code}: {detail}") from exc


def run_url_benchmark(url, queries=None, *, repeats=3, timeout=120.0, requester=None):
    if not url or not str(url).strip():
        raise ValueError("--url must be non-empty")
    if repeats < 1:
        raise ValueError("--repeats must be >= 1")
    active_queries = list(queries) if queries else list(DEFAULT_QUERIES)
    send = requester or (lambda target_url, q: post_search(target_url, q, timeout=timeout))

    runs = []
    stage_values = {}
    for rep in range(repeats):
        for query_index, query in enumerate(active_queries):
            t0 = time.perf_counter()
            payload = send(url, query)
            wall_seconds = time.perf_counter() - t0
            if not isinstance(payload, dict):
                raise ValueError("Expected JSON object from /api/search")
            elapsed = payload.get("elapsed_seconds", wall_seconds)
            stages = payload.get("stage_seconds") or {}
            numeric_stages = {}
            if isinstance(stages, dict):
                for key, value in stages.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        numeric_stages[key] = float(value)
                        stage_values.setdefault(key, []).append(float(value))
            runs.append(
                {
                    "query": query,
                    "query_index": query_index,
                    "repetition": rep + 1,
                    "elapsed_seconds": float(elapsed),
                    "client_wall_seconds": wall_seconds,
                    "stage_seconds": numeric_stages,
                }
            )

    return {
        "mode": "url",
        "url": url,
        "queries": active_queries,
        "repeats": int(repeats),
        "elapsed_seconds": summary([r["elapsed_seconds"] for r in runs]),
        "client_wall_seconds": summary([r["client_wall_seconds"] for r in runs]),
        "stage_seconds": {key: summary(vals) for key, vals in stage_values.items()},
        "runs": runs,
    }


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="Run synthetic offline microbenchmarks (no dataset/network)")
    mode.add_argument("--url", help="Target base URL of running web_app server (e.g. http://127.0.0.1:8000)")

    parser.add_argument("--n", type=int, default=100000, help="Number of vectors in synthetic mode (default: 100000)")
    parser.add_argument("--repeats", type=int, default=5, help="Number of timed repetitions (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic mode (default: 42)")
    parser.add_argument("--top-k", type=int, default=100, help="Top-k retrieval depth (default: 100)")

    parser.add_argument("--queries", nargs="+", default=None, help="One or more query strings for --url mode")
    parser.add_argument("--query", action="append", dest="query_list", default=None, help="Single query string (repeatable) for --url mode")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds for --url mode")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path to write JSON report")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if args.synthetic:
        report = run_synthetic_benchmark(
            n=args.n,
            repeats=args.repeats,
            seed=args.seed,
            top_k=args.top_k,
        )
    else:
        queries = []
        if args.queries:
            queries.extend(args.queries)
        if args.query_list:
            queries.extend(args.query_list)
        report = run_url_benchmark(
            args.url,
            queries=queries or None,
            repeats=args.repeats,
            timeout=args.timeout,
        )

    encoded = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
