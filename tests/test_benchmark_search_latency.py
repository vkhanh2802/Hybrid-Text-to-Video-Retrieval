import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from tools import benchmark_search_latency as bench


class BenchmarkSearchLatencyTest(unittest.TestCase):
    def test_summary_percentiles(self):
        stats = bench.summary([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(stats["count"], 5)
        self.assertEqual(stats["median"], 30.0)
        self.assertAlmostEqual(stats["p95"], 48.0, places=6)
        self.assertEqual(stats["min"], 10.0)
        self.assertEqual(stats["max"], 50.0)
        self.assertAlmostEqual(stats["mean"], 30.0, places=6)

    def test_synthetic_mode_small_n_and_out_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "report.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = bench.main(
                    ["--synthetic", "--n", "500", "--repeats", "2", "--seed", "7", "--out", str(out_path)]
                )
            self.assertEqual(exit_code, 0)
            parsed = json.loads(stdout.getvalue())
            self.assertTrue(out_path.is_file())
            self.assertEqual(parsed, json.loads(out_path.read_text(encoding="utf-8")))

        self.assertEqual(parsed["mode"], "synthetic")
        self.assertEqual(parsed["n"], 500)
        self.assertEqual(parsed["repeats"], 2)
        self.assertEqual(parsed["seed"], 7)
        self.assertGreater(parsed["total_seconds"], 0.0)

        exact = parsed["exact_visual_index"]
        for key in ("k=4", "k=10"):
            self.assertIn(key, exact)
            entry = exact[key]
            self.assertTrue(entry["parity_ok"])
            self.assertGreater(entry["speedup"], 0.0)
            for timing_key in ("loop", "search_many"):
                self.assertEqual(entry[timing_key]["count"], 2)
                self.assertIn("median", entry[timing_key])
                self.assertIn("p95", entry[timing_key])

        faiss_section = parsed["faiss_index_flat_ip"]
        self.assertIn("skipped", faiss_section)
        if faiss_section["skipped"]:
            self.assertEqual(faiss_section["reason"], "faiss not installed")
        else:
            for key in ("k=4", "k=10"):
                self.assertTrue(faiss_section["results"][key]["parity_ok"])

        gzip_section = parsed["payload_gzip"]
        self.assertEqual(gzip_section["candidate_count"], 200)
        self.assertGreaterEqual(gzip_section["avg_caption_bytes"], 1500.0)
        self.assertLess(gzip_section["temporal_compacted_bytes"], gzip_section["temporal_raw_bytes"])
        self.assertLess(gzip_section["compacted_payload_bytes"], gzip_section["raw_payload_bytes"])
        self.assertLess(gzip_section["gzip_bytes"], gzip_section["compacted_payload_bytes"])
        self.assertGreaterEqual(gzip_section["gzip_ratio"], 3.0)
        self.assertIn("median", gzip_section["compress_seconds"])
        self.assertIn("p95", gzip_section["compress_seconds"])

    def test_url_mode_aggregation_with_mock_requester(self):
        calls = []
        responses = [
            {"elapsed_seconds": 0.40, "stage_seconds": {"query_planning": 0.10, "visual": 0.20, "ocr": 0.05}},
            {"elapsed_seconds": 0.60, "stage_seconds": {"query_planning": 0.20, "visual": 0.30, "ocr": 0.10}},
            {"elapsed_seconds": 0.50, "stage_seconds": {"query_planning": 0.15, "visual": 0.25, "ocr": 0.08}},
            {"elapsed_seconds": 0.80, "stage_seconds": {"query_planning": 0.30, "visual": 0.40, "ocr": 0.12}},
        ]

        def fake_requester(url, query):
            idx = len(calls)
            calls.append((url, query))
            return responses[idx]

        report = bench.run_url_benchmark(
            "http://127.0.0.1:8000",
            queries=["first query", "second query"],
            repeats=2,
            requester=fake_requester,
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[0], ("http://127.0.0.1:8000", "first query"))
        self.assertEqual(calls[1], ("http://127.0.0.1:8000", "second query"))
        self.assertEqual(report["mode"], "url")
        self.assertEqual(report["repeats"], 2)
        self.assertEqual(report["elapsed_seconds"]["count"], 4)
        self.assertAlmostEqual(report["elapsed_seconds"]["median"], 0.55, places=6)
        self.assertAlmostEqual(report["elapsed_seconds"]["p95"], 0.77, places=6)
        self.assertAlmostEqual(report["stage_seconds"]["query_planning"]["median"], 0.175, places=6)
        self.assertAlmostEqual(report["stage_seconds"]["visual"]["median"], 0.275, places=6)
        self.assertAlmostEqual(report["stage_seconds"]["ocr"]["median"], 0.09, places=6)

    def test_url_mode_cli_with_patched_post_search(self):
        seen = []

        def fake_post(url, query, timeout=120.0):
            seen.append((url, query, timeout))
            return {"elapsed_seconds": 0.25, "stage_seconds": {"query_planning": 0.05, "retrieval": 0.15}}

        stdout = io.StringIO()
        with patch.object(bench, "post_search", side_effect=fake_post):
            with contextlib.redirect_stdout(stdout):
                exit_code = bench.main(
                    ["--url", "http://127.0.0.1:8000/", "--query", "q1", "--queries", "q2", "q3", "--repeats", "2"]
                )
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(seen), 6)
        self.assertEqual([q for _, q, _ in seen], ["q2", "q3", "q1", "q2", "q3", "q1"])
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["mode"], "url")
        self.assertEqual(report["elapsed_seconds"]["count"], 6)
        self.assertAlmostEqual(report["elapsed_seconds"]["median"], 0.25, places=6)
        self.assertAlmostEqual(report["stage_seconds"]["query_planning"]["median"], 0.05, places=6)

    def test_synthetic_faiss_branch_with_fake_faiss(self):
        class FakeIndexFlatIP:
            def __init__(self, dim):
                self.dim = dim
                self.matrix = None

            def add(self, matrix):
                self.matrix = matrix

            def search(self, queries, top_k):
                scores = queries @ self.matrix.T
                order = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
                top_scores = np.take_along_axis(scores, order, axis=1)
                return top_scores.astype(np.float32), order.astype(np.int64)

        fake_faiss = types.SimpleNamespace(IndexFlatIP=FakeIndexFlatIP)
        with patch.dict(sys.modules, {"faiss": fake_faiss}):
            report = bench.run_synthetic_benchmark(n=200, repeats=2, seed=11, top_k=20)
        faiss_section = report["faiss_index_flat_ip"]
        self.assertFalse(faiss_section["skipped"])
        self.assertEqual(faiss_section["dim"], 384)
        for key in ("k=4", "k=10"):
            entry = faiss_section["results"][key]
            self.assertTrue(entry["parity_ok"])
            self.assertEqual(entry["loop"]["count"], 2)
            self.assertEqual(entry["search_many"]["count"], 2)


if __name__ == "__main__":
    unittest.main()
