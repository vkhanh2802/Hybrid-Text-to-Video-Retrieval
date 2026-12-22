from dataclasses import replace
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import urlopen

from kis.remote_worker import RemoteWorker, runtime_signature, worker_settings
from kis.school_worker import handler, WorkerRuntime
import kis.text  # noqa: F401  load torch before other test modules stub it


TOKEN = "test-worker-token-" * 4


def rows(count=240):
    return [{"video_id": "L01_V001", "frame_id": i, "keyframe_n": i + 1,
             "score": .9, "retrieval_text": "original caption"} for i in range(count)]


class RemoteWorkerTest(unittest.TestCase):
    def test_video_fused_candidates_get_ocr_before_single_qwen_pass(self):
        from kis import web_app
        from kis.ocr import OCRConfig
        from kis.video_query import DecodedVideoQuery
        service = web_app.SearchService()
        service._load = Mock()
        service.runtime_config = replace(service.runtime_config, ocr_format="school_snapshot", ocr=OCRConfig(mode="retrieve"))
        service.remote_worker = Mock(transport_failed=False)
        service.image_source = SimpleNamespace(reference=lambda *_: Path("001.jpg"))
        service.vlm_enabled = True
        service.vlm_reranker = Mock()
        order = []
        video = rows(200)
        text = [dict(rows(1)[0], frame_id=200, keyframe_n=201)]
        def retrieve(*a, **kw):
            order.append("text")
            self.assertEqual(kw["rerank_top_k"], 0)
            return text, {"query_variants": ["full DRES text"]}, {}, SimpleNamespace(provider="groq", protocol="openai", model="test")
        service._retrieve_text = retrieve
        def attach(values):
            order.append("ocr")
            self.assertEqual(len(values), 20)
            self.assertTrue(any(r["frame_id"] != 200 for r in values))
            for r in values:
                r["ocr"] = {"status": "ok", "text": "separate", "verified": False}
            return {"status": "attached"}
        service.remote_worker.attach_ocr.side_effect = attach
        def rerank(values, *a, **kw):
            order.append("qwen")
            self.assertEqual(kw["top_k"], 20)
            self.assertTrue(all("ocr" in r for r in values[:20]))
            return values
        @contextmanager
        def decode(*a, **kw):
            yield DecodedVideoQuery([object()], {})
        with patch.object(web_app, "decode_video_query", decode), \
                patch.object(web_app, "retrieve_video_query", return_value=video), \
                patch.object(web_app, "rerank_candidates_with_vlm", side_effect=rerank):
            result = service.search_video(b"video", official=True, hint_text="full DRES text")
        self.assertEqual(order, ["text", "ocr", "qwen"])
        self.assertEqual(len(result["results"]), 200)
        self.assertEqual(result["video_text_guidance"]["text_fusion"]["text_weight"], .7)

    def test_separate_ocr_endpoint_preserves_caption_and_rejects_shifted_provenance(self):
        client = self.client()
        pin = "a" * 64
        client.info = {"runtime": {"ocr_manifest_sha256": pin}}
        values = rows(2)
        evidence = [{**{k: r[k] for k in ("video_id", "frame_id", "keyframe_n")},
                     "ocr": {"status": "missing", "text": "", "source_format": "public_json",
                             "verified": False, "build_id": pin, "confidence": None, "engine": None,
                             "image_sha256": None}} for r in values]
        client.request = Mock(return_value={"candidates": evidence, "status": {"status": "attached"}})
        client.attach_ocr(values)
        self.assertTrue(all(r["retrieval_text"] == "original caption" for r in values))
        self.assertNotIn("retrieval_text", client.request.call_args.args[1]["candidates"][0])
        for field, value in (("verified", True), ("confidence", .9), ("build_id", "b" * 64)):
            evidence[0]["ocr"][field] = value
            with self.assertRaises(RuntimeError):
                client.attach_ocr(rows(2))
            evidence[0]["ocr"].update(verified=False, confidence=None, build_id=pin)
        evidence.reverse()
        with self.assertRaises(RuntimeError):
            client.attach_ocr(rows(2))

    def client(self):
        return RemoteWorker("http://127.0.0.1:18004", TOKEN, ("L01",))

    def test_only_explicit_loopback_ports_and_private_tokens(self):
        for url in ["http://example.com:1234", "https://127.0.0.1:1234", "http://127.0.0.1",
                    "http://user:pass@127.0.0.1:1234", "http://127.0.0.1:1234/path"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                RemoteWorker(url, TOKEN, ("L01",))
        with self.assertRaises(ValueError):
            RemoteWorker("http://127.0.0.1:1234", "short", ("L01",))

    def test_settings_do_not_enable_worker_by_default(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "missing.json"
            self.assertIsNone(worker_settings({}, path))
            self.assertEqual(worker_settings({"KIS_WORKER_URL": "http://127.0.0.1:12", "KIS_WORKER_TOKEN": TOKEN}, path)["token"], TOKEN)

    def test_full_pre_qwen_pool_not_truncated_and_query_not_shortened(self):
        client = self.client()
        client.request = Mock(return_value={"candidates": rows(), "diagnostics": {}})
        query = {"raw_query": "x" * 8000, "query_variants": ["full query"]}
        result = client.retrieve(query)
        self.assertEqual(len(result["candidates"]), 240)
        self.assertEqual(client.request.call_args.args[1]["structured_query"], query)
        self.assertNotIn(TOKEN, json.dumps(client.request.call_args.args[1]))

    def test_duplicate_short_nonfinite_and_out_of_scope_pools_fail(self):
        cases = [rows(199), rows() + [rows()[0]], [dict(row, video_id="L02_V001") for row in rows()],
                 [dict(row, score=float("nan")) for row in rows()], [dict(row, keyframe_n=None) for row in rows()]]
        for case in cases:
            with self.subTest(case=case[0].get("video_id") if case else None), self.assertRaises(RuntimeError):
                self.client().validate_candidates(case, complete=True)

    def test_config_and_model_mismatch_fail_closed(self):
        from kis.config import load_runtime_config, MODEL_MANIFEST
        config = load_runtime_config()
        client = self.client()
        client.request = Mock(return_value={"protocol": 1, "state": "ready", "runtime": {}, "models": MODEL_MANIFEST})
        with self.assertRaises(RuntimeError):
            client.connect(config, MODEL_MANIFEST)
        client.request.return_value["runtime"] = runtime_signature(config)
        client.request.return_value["result_limit"] = 200
        client.connect(config, MODEL_MANIFEST)
        client.request.return_value["result_limit"] = 100
        with self.assertRaises(RuntimeError):
            client.connect(config, MODEL_MANIFEST)

    def test_network_failure_is_distinct_from_a_missing_image(self):
        client = self.client()
        client._open_connection = Mock(side_effect=OSError("tunnel closed"))
        with self.assertRaises(RuntimeError):
            client.read("L01_V001", 1)
        self.assertTrue(client.transport_failed)

    def test_real_http_auth_image_404_and_no_redirect(self):
        runtime = SimpleNamespace(info={"state": "ready"}, image=Mock(side_effect=FileNotFoundError))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(runtime, TOKEN))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with self.assertRaises(HTTPError) as error:
                urlopen(url + "/status")
            self.assertEqual(error.exception.code, 401)
            client = RemoteWorker(url, TOKEN, ("L01",))
            self.assertEqual(client.request("/status")["state"], "ready")
            with self.assertRaises(FileNotFoundError):
                client.read("L01_V001", 1)
            with self.assertRaises(ValueError):
                client.read("../bad", 1)
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_worker_retains_pool_before_vlm_and_keeps_auxiliary_temporal(self):
        from kis.config import load_runtime_config
        runtime = WorkerRuntime.__new__(WorkerRuntime)
        runtime.config = load_runtime_config()
        for name in ("visual", "encoder", "bm25", "captions", "lookup", "text_reranker", "ocr"):
            setattr(runtime, name, Mock())

        def solve(*args, **kwargs):
            self.assertEqual(kwargs["rerank_top_k"], 0)
            self.assertTrue(kwargs["temporal_as_auxiliary"])
            self.assertEqual(kwargs["result_top_k"], 200)
            self.assertEqual(kwargs["retrieval_top_k"], 200)
            kwargs["candidate_selector"].select(rows(240))
            kwargs["diagnostics"].update(stage_seconds={"visual": 1.0}, temporal_results=[])
            return rows(200)

        with patch("kis.solve_kis.solve_kis", side_effect=solve):
            result = runtime.retrieve({"structured_query": {"raw_query": "whole query"}})
        self.assertEqual(len(result["candidates"]), 240)
        self.assertIn("temporal_results", result["diagnostics"])

    def test_worker_limit_trims_pool_and_rejects_bad_limit(self):
        from kis.config import load_runtime_config
        runtime = WorkerRuntime.__new__(WorkerRuntime)
        runtime.config = load_runtime_config()
        for name in ("visual", "encoder", "bm25", "captions", "lookup", "text_reranker", "ocr"):
            setattr(runtime, name, Mock())

        def solve(*args, **kwargs):
            kwargs["candidate_selector"].select(rows(240))
            return rows(200)

        query = {"raw_query": "q"}
        with patch("kis.solve_kis.solve_kis", side_effect=solve):
            result = runtime.retrieve({"structured_query": query, "limit": 200})
            self.assertEqual(len(result["candidates"]), 200)
            for bad in (199, "200", True, 20001):
                with self.assertRaises(ValueError):
                    runtime.retrieve({"structured_query": query, "limit": bad})

    def test_remote_service_load_does_not_load_laptop_retrieval_models(self):
        from kis import web_app
        from kis.config import MODEL_MANIFEST
        with patch("kis.remote_worker.worker_settings", return_value={"url": "http://127.0.0.1:18004", "token": TOKEN}):
            service = web_app.SearchService()
        service.remote_worker.connect = Mock(return_value={})
        with patch("kis.config.load_caption_runtime") as local_load:
            service._load()
        local_load.assert_not_called()
        self.assertIs(service.visual_encoder, service.remote_worker)
        self.assertEqual(service.state, "ready")
        service.remote_worker.connect.assert_called_once_with(service.runtime_config, MODEL_MANIFEST)

    def test_remote_text_keeps_full_pool_for_local_qwen_and_twenty_budget(self):
        from kis import web_app
        with patch("kis.remote_worker.worker_settings", return_value={"url": "http://127.0.0.1:18004", "token": TOKEN}):
            service = web_app.SearchService()
        service._load = Mock()
        service.remote_worker.retrieve = Mock(return_value={"candidates": rows(240), "diagnostics": {"stage_seconds": {"visual": .1}}})
        structured = {"query_id": "test", "raw_query": "x" * 8000, "query_variants": ["full"]}
        service.vlm_reranker = Mock()
        with patch.object(web_app, "create_structured_query", return_value=structured), \
                patch("kis.structure_query.create_query_structurer", return_value=Mock()), \
                patch.object(web_app, "rerank_candidates_with_vlm", side_effect=lambda values, *a, **k: values) as rerank:
            response = service.search("x" * 8000)
        self.assertEqual(len(rerank.call_args.args[0]), 240)
        self.assertEqual(rerank.call_args.kwargs["top_k"], 20)
        self.assertEqual(len(response["results"]), 200)
        self.assertEqual(service.remote_worker.retrieve.call_args.args[0]["raw_query"], "x" * 8000)
        self.assertEqual(response["stage_seconds"]["visual"], .1)


class ReviewFixesTest(unittest.TestCase):
    def test_transport_failure_is_per_thread(self):
        client = RemoteWorker("http://127.0.0.1:18013", TOKEN, ("L01",))
        client._open_connection = Mock(side_effect=OSError("tunnel closed"))
        failed_elsewhere = threading.Thread(target=lambda: self.assertRaises(RuntimeError, client.read, "L01_V001", 1))
        failed_elsewhere.start()
        failed_elsewhere.join()
        self.assertFalse(client.transport_failed)

    def test_exact_index_top_k_matches_full_sort_and_similar_uses_stored_row(self):
        import numpy as np
        from kis.school_worker import ExactVisualIndex
        index = ExactVisualIndex.__new__(ExactVisualIndex)
        rng = np.random.default_rng(0)
        matrix = rng.standard_normal((500, 768)).astype(np.float32)
        index.matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        index.rows = [{"video_id": "L01_V001", "frame_id": i, "keyframe_n": i + 1} for i in range(500)]
        index.row_of = {("L01_V001", i): i for i in range(500)}
        query = rng.standard_normal(768).astype(np.float32)
        scores = index.matrix @ (query / np.linalg.norm(query))
        expected = [int(i) for i in np.argsort(-scores, kind="stable")[:30]]
        self.assertEqual([r["frame_id"] for r in index.search(query, 30)], expected)
        self.assertEqual(len(index.search(query, 6400)), 500)
        nearest = index.similar("L01_V001", 7, 30)
        self.assertEqual(nearest[0]["frame_id"], 7)
        with self.assertRaises(FileNotFoundError):
            index.similar("L01_V001", 9999, 30)

    def test_bm25_postings_match_rank_bm25_scores(self):
        import numpy as np
        from kis.text import BM25Retriever
        data = [{"video_id": "L01_V001", "frame_id": i, "retrieval_text": text}
                for i, text in enumerate(["red car street", "blue car", "man red shirt red", "", "dog park"])]
        retriever = BM25Retriever(data, tokenizer_mode="unicode")
        tokens = ["red", "car", "red", "unknown"]
        np.testing.assert_array_equal(retriever.scores(tokens), retriever.bm25.get_scores(tokens))
        results = retriever.search_bm25("red car", top_k=2)
        full = retriever.bm25.get_scores(["red", "car"])
        self.assertEqual([r["frame_id"] for r in results], [int(i) for i in np.argsort(-full, kind="stable")[:2]])
        self.assertEqual(retriever.search_bm25("nothing", top_k=5), [])

    def test_remote_similar_does_not_read_local_features(self):
        from kis import web_app
        service = web_app.SearchService.__new__(web_app.SearchService)
        service.video_groups = ("L01",)
        service._operation_lock = threading.Lock()
        service._load = Mock()
        service.remote_worker = Mock()
        service.remote_worker.similar.return_value = [{"video_id": "L01_V001", "frame_id": 3, "keyframe_n": 4, "score": 1.0}]
        service.caption_retriever = Mock(get_caption=Mock(return_value={}))
        service.image_source = None
        service.object_lookup = None
        with patch.object(web_app, "frame_vector", side_effect=AssertionError("local NPY read")),                 patch.object(web_app, "serialize_search_results", return_value=[{"frame_id": 3}]):
            reply = service.similar("L01_V001", 3)
        service.remote_worker.similar.assert_called_once_with("L01_V001", 3, web_app.SIMILAR_RESULT_LIMIT)
        self.assertEqual(reply["results"], [{"frame_id": 3}])

class ObjectLookupCacheTest(unittest.TestCase):
    def test_prefetch_matches_direct_reads_and_first_mapping_row_wins(self):
        from kis.objects import ObjectMetadataLookup
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mapping/L01").mkdir(parents=True)
            (root / "mapping/L01/L01_V001.csv").write_text("n,pts_time,fps,frame_idx" + chr(10) + "1,0,25,0" + chr(10) + "2,1,25,25" + chr(10) + "3,2,25,25" + chr(10), encoding="utf-8")
            objects = root / "objects/L01/L01_V001"
            objects.mkdir(parents=True)
            for n in (1, 2, 3):
                (objects / f"{n:03d}.json").write_text(json.dumps({"detection_scores": [str(n / 10)]}), encoding="utf-8")
            with patch.dict("os.environ", {"KIS_VIDEO_GROUPS": "L01"}):
                fresh = ObjectMetadataLookup(root / "mapping", root / "objects")
                cached = ObjectMetadataLookup(root / "mapping", root / "objects")
                cached.prefetch([("L01_V001", 0), ("L01_V001", 25), ("L01_V001", 99)])
                for frame in (0, 25, 99):
                    self.assertEqual(cached.get(("L01_V001", frame)), fresh.get("L01_V001", frame))
                self.assertEqual(fresh.get_keyframe_n("L01_V001", 25), 2)
                self.assertIsNone(fresh.get("L01_V001", 99))

class ThumbnailTest(unittest.TestCase):
    def test_worker_thumbnail_is_small_cached_jpeg(self):
        from PIL import Image
        from kis.school_worker import WorkerRuntime
        buffer = BytesIO()
        Image.new("RGB", (1280, 720), (200, 30, 30)).save(buffer, format="JPEG", quality=95)
        runtime = WorkerRuntime.__new__(WorkerRuntime)
        runtime._thumbnails = {}
        runtime.image = Mock(return_value=(buffer.getvalue(), "image/jpeg"))
        data, mime = runtime.thumbnail("L01_V001", 1)
        self.assertEqual(mime, "image/jpeg")
        with Image.open(BytesIO(data)) as thumb:
            self.assertEqual(thumb.size, (384, 216))
        self.assertEqual(runtime.thumbnail("L01_V001", 1)[0], data)
        runtime.image.assert_called_once_with("L01_V001", 1)

    def test_api_thumb_uses_worker_thumbnail_and_full_stays_full(self):
        from fastapi.testclient import TestClient
        from kis import web_app
        source = SimpleNamespace(read=Mock(return_value=(b"full", "image/jpeg")),
                                 read_thumbnail=Mock(return_value=(b"thumb", "image/jpeg")))
        service = SimpleNamespace(image_source=source, video_groups=("L15",))
        with patch.object(web_app, "service", service), patch.object(web_app, "mapped_keyframes", return_value={1}):
            client = TestClient(web_app.app)
            self.assertEqual(client.get("/api/images/L15_V001/1?size=thumb").content, b"thumb")
            self.assertEqual(client.get("/api/images/L15_V001/1").content, b"full")
            self.assertEqual(client.get("/api/images/L15_V001/1?size=huge").status_code, 422)
        plain = SimpleNamespace(read=Mock(return_value=(b"full", "image/jpeg")))
        with patch.object(web_app, "service", SimpleNamespace(image_source=plain, video_groups=("L15",))),                 patch.object(web_app, "mapped_keyframes", return_value={1}):
            self.assertEqual(TestClient(web_app.app).get("/api/images/L15_V001/1?size=thumb").content, b"full")


class WorkerTransportAndBatchingTest(unittest.TestCase):
    @contextmanager
    def _serve(self, handler_cls):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", server
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_gzip_round_trip_and_plain_fallback_and_raw_images(self):
        import gzip
        import http.client
        from urllib.parse import urlsplit
        large_info = {"state": "ready", "padding": "alpha-beta-" * 400}
        raw_jpeg = b"\xff\xd8\xff" + (b"0" * 4096) + b"\xff\xd9"
        runtime = SimpleNamespace(info=large_info, image=Mock(return_value=(raw_jpeg, "image/jpeg")))
        with self._serve(handler(runtime, TOKEN)) as (url, _):
            parts = urlsplit(url)
            # Raw wire check with Accept-Encoding: gzip -> compressed + Vary header
            conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=10)
            try:
                conn.request("GET", "/status", headers={"Authorization": "Bearer " + TOKEN, "Accept-Encoding": "gzip"})
                resp = conn.getresponse()
                wire_body = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("Content-Encoding"), "gzip")
                self.assertEqual(resp.getheader("Vary"), "Accept-Encoding")
                self.assertLess(len(wire_body), len(json.dumps(large_info).encode()))
                self.assertEqual(json.loads(gzip.decompress(wire_body)), large_info)

                # Client without Accept-Encoding: gzip gets plain JSON
                conn.request("GET", "/status", headers={"Authorization": "Bearer " + TOKEN, "Accept-Encoding": "identity"})
                resp_plain = conn.getresponse()
                plain_body = resp_plain.read()
                self.assertEqual(resp_plain.status, 200)
                self.assertIsNone(resp_plain.getheader("Content-Encoding"))
                self.assertEqual(json.loads(plain_body), large_info)

                # Images stay raw even if client sends Accept-Encoding: gzip
                conn.request("GET", "/images/L01_V001/1", headers={"Authorization": "Bearer " + TOKEN, "Accept-Encoding": "gzip"})
                resp_img = conn.getresponse()
                img_body = resp_img.read()
                self.assertEqual(resp_img.status, 200)
                self.assertIsNone(resp_img.getheader("Content-Encoding"))
                self.assertEqual(img_body, raw_jpeg)
            finally:
                conn.close()

            # RemoteWorker decodes gzip transparently
            client = RemoteWorker(url, TOKEN, ("L01",))
            try:
                self.assertEqual(client.request("/status"), large_info)
                data, mime = client.read("L01_V001", 1)
                self.assertEqual((data, mime), (raw_jpeg, "image/jpeg"))
            finally:
                client.close()

    def test_keep_alive_shares_one_tcp_connection(self):
        runtime = SimpleNamespace(info={"state": "ready"})
        base_handler = handler(runtime, TOKEN)
        peer_addrs = []
        setup_calls = []

        class CountingHandler(base_handler):
            def setup(self):
                setup_calls.append(self.client_address)
                super().setup()

            def do_GET(self):
                peer_addrs.append(self.client_address)
                super().do_GET()

        with self._serve(CountingHandler) as (url, _):
            client = RemoteWorker(url, TOKEN, ("L01",))
            try:
                self.assertEqual(client.request("/status")["state"], "ready")
                first_sock = client._state.conn.sock
                self.assertIsNotNone(first_sock)
                self.assertEqual(client.request("/status")["state"], "ready")
                self.assertIs(client._state.conn.sock, first_sock)
            finally:
                client.close()
        self.assertEqual(len(setup_calls), 1)
        self.assertEqual(len(peer_addrs), 2)
        self.assertEqual(peer_addrs[0], peer_addrs[1])

    def test_old_http_10_no_gzip_server_compatibility(self):
        from http.server import BaseHTTPRequestHandler
        requests_seen = []

        class LegacyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                pass

            def do_GET(self):
                requests_seen.append(self.path)
                body = json.dumps({"state": "ready", "count": len(requests_seen), "pad": "x" * 3000}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with self._serve(LegacyHandler) as (url, _):
            client = RemoteWorker(url, TOKEN, ("L01",))
            try:
                first = client.request("/status")
                second = client.request("/status")
                self.assertEqual(first["count"], 1)
                self.assertEqual(second["count"], 2)
                self.assertFalse(client.transport_failed)
            finally:
                client.close()

    def test_stale_reused_connection_retries_once(self):
        from http.server import BaseHTTPRequestHandler
        conn_count = 0
        lock = threading.Lock()

        class DropSecondRequestOnFirstConnHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def setup(self):
                nonlocal conn_count
                super().setup()
                with lock:
                    conn_count += 1
                    self._conn_id = conn_count
                self._req_num = 0

            def do_GET(self):
                self._req_num += 1
                if self._conn_id == 1 and self._req_num == 2:
                    # Simulate server closing an idle keep-alive socket before replying.
                    self.close_connection = True
                    return
                body = json.dumps({"state": "ready", "conn": self._conn_id, "req": self._req_num}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with self._serve(DropSecondRequestOnFirstConnHandler) as (url, _):
            client = RemoteWorker(url, TOKEN, ("L01",))
            try:
                first = client.request("/status")
                self.assertEqual(first, {"state": "ready", "conn": 1, "req": 1})
                second = client.request("/status")
                self.assertEqual(second, {"state": "ready", "conn": 2, "req": 1})
                self.assertFalse(client.transport_failed)
            finally:
                client.close()

    def test_oversized_gzip_bomb_is_rejected(self):
        import gzip
        from http.server import BaseHTTPRequestHandler
        bomb = gzip.compress(b'{"a":"' + (b"x" * 65536) + b'"}', compresslevel=1)

        class BombHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(bomb)))
                self.end_headers()
                self.wfile.write(bomb)

        with self._serve(BombHandler) as (url, _):
            client = RemoteWorker(url, TOKEN, ("L01",))
            client.MAX_RESPONSE = 4096
            try:
                self.assertLess(len(bomb), client.MAX_RESPONSE)
                with self.assertRaisesRegex(RuntimeError, "bounded payload"):
                    client.request("/status")
            finally:
                client.close()

    def test_exact_visual_index_search_many_matches_per_vector_search(self):
        import numpy as np
        from kis.school_worker import ExactVisualIndex
        index = ExactVisualIndex.__new__(ExactVisualIndex)
        rng = np.random.default_rng(42)
        matrix = rng.standard_normal((400, 768)).astype(np.float32)
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        # Create intentional ties to verify stable tie-breaking.
        matrix[10] = matrix[5]
        matrix[20] = matrix[5]
        index.matrix = matrix
        index.rows = [{"video_id": "L01_V001", "frame_id": i, "keyframe_n": i + 1} for i in range(400)]
        index.row_of = {("L01_V001", i): i for i in range(400)}

        queries_arr = rng.standard_normal((5, 768)).astype(np.float32)
        queries_arr[0] = matrix[5] * 3.5  # hits the tied rows at top
        queries_list = [queries_arr[i] for i in range(len(queries_arr))]

        for batch in (queries_arr, queries_list):
            batched = index.search_many(batch, top_k=25)
            self.assertEqual(len(batched), len(queries_list))
            for q, got in zip(queries_list, batched):
                expected = index.search(q, top_k=25)
                self.assertEqual(
                    [(r["video_id"], r["frame_id"], r["keyframe_n"]) for r in got],
                    [(r["video_id"], r["frame_id"], r["keyframe_n"]) for r in expected],
                )
                for r_got, r_exp in zip(got, expected):
                    self.assertAlmostEqual(r_got["score"], r_exp["score"], places=5)

        # Empty input -> []
        self.assertEqual(index.search_many([], top_k=10), [])
        self.assertEqual(index.search_many(np.empty((0, 768), dtype=np.float32), top_k=10), [])
        # Validation errors match search()
        with self.assertRaises(ValueError):
            index.search_many([np.zeros(768, dtype=np.float32)], top_k=10)
        with self.assertRaises(ValueError):
            index.search_many([np.ones(10, dtype=np.float32)], top_k=10)
        with self.assertRaises(ValueError):
            index.search_many(queries_arr, top_k=0)

    def test_retrieve_compacts_temporal_diagnostics_and_preserves_results(self):
        from kis.config import load_runtime_config
        runtime = WorkerRuntime.__new__(WorkerRuntime)
        runtime.config = load_runtime_config()
        for name in ("visual", "encoder", "bm25", "captions", "lookup", "text_reranker", "ocr"):
            setattr(runtime, name, Mock())

        temporal_rep = {
            "video_id": "L01_V001", "frame_id": 5, "keyframe_n": 6, "score": 0.91,
            "retrieval_text": "keep representative text", "caption": "keep caption", "image_path": "p.jpg",
        }
        stream_hit = {
            "video_id": "L01_V001", "frame_id": 5, "keyframe_n": 6, "score": 0.88,
            "retrieval_text": "drop huge text", "caption": "drop caption", "image_path": "drop.jpg",
            "ocr": {"text": "drop ocr"},
        }

        def solve(*args, **kwargs):
            kwargs["candidate_selector"].select(rows(220))
            kwargs["diagnostics"].update(
                temporal={
                    "status": "applied",
                    "events": [{"action": "a", "streams": {"bm25": [stream_hit], "semantic": [dict(stream_hit)]}}],
                },
                temporal_results=[temporal_rep],
            )
            return rows(200)

        with patch("kis.solve_kis.solve_kis", side_effect=solve):
            result = runtime.retrieve({"structured_query": {"raw_query": "event a then event b"}})

        compacted = result["diagnostics"]["temporal"]["events"][0]["streams"]["bm25"][0]
        self.assertEqual(compacted, {"video_id": "L01_V001", "frame_id": 5, "keyframe_n": 6, "score": 0.88})
        # Original temporal_results and candidates remain untouched.
        self.assertEqual(result["diagnostics"]["temporal_results"][0]["retrieval_text"], "keep representative text")
        self.assertEqual(result["diagnostics"]["temporal_results"][0]["caption"], "keep caption")
        self.assertEqual(result["candidates"][0]["retrieval_text"], "original caption")
        # Original input dict was not mutated either.
        self.assertIn("retrieval_text", stream_hit)

    def test_thumbnail_lru_cache_is_thread_safe_and_prewarms_outside_lock(self):
        from collections import OrderedDict
        from PIL import Image
        from kis import school_worker

        buffer = BytesIO()
        Image.new("RGB", (640, 360), (40, 120, 200)).save(buffer, format="JPEG", quality=90)
        raw_img = buffer.getvalue()

        runtime = WorkerRuntime.__new__(WorkerRuntime)
        runtime._thumbnails = OrderedDict()
        runtime._thumbnail_lock = threading.Lock()
        runtime.MAX_THUMBNAILS = 8
        runtime.image = Mock(return_value=(raw_img, "image/jpeg"))

        # Verify true LRU eviction order: touch key 1 before inserting key 9 -> key 2 evicted, key 1 retained.
        for n in range(1, 9):
            runtime.thumbnail("L01_V001", n)
        runtime.thumbnail("L01_V001", 1)  # promote (L01_V001, 1) to MRU
        runtime.thumbnail("L01_V001", 9)  # evicts LRU = (L01_V001, 2)
        self.assertIn(("L01_V001", 1), runtime._thumbnails)
        self.assertNotIn(("L01_V001", 2), runtime._thumbnails)
        self.assertEqual(len(runtime._thumbnails), 8)

        # Concurrent multi-threaded hammering with evictions must never raise or exceed MAX_THUMBNAILS.
        errors = []
        barrier = threading.Barrier(8)

        def worker_fn(tid):
            try:
                barrier.wait(timeout=5)
                for step in range(40):
                    data, mime = runtime.thumbnail("L01_V001", ((tid * 7 + step) % 20) + 1)
                    if mime != "image/jpeg" or not data:
                        raise AssertionError("corrupt thumbnail")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker_fn, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        self.assertEqual(errors, [])
        self.assertLessEqual(len(runtime._thumbnails), runtime.MAX_THUMBNAILS)

        # Verify /retrieve prewarms top 60 candidates + temporal_results outside runtime.lock
        prewarm_done = threading.Event()
        prewarmed = []
        prewarm_lock = threading.Lock()
        lock_held_during_prewarm = []
        rt_lock = threading.Lock()

        def fake_thumb(vid, num):
            if rt_lock.locked():
                lock_held_during_prewarm.append((vid, num))
            with prewarm_lock:
                prewarmed.append((vid, num))
                if len(prewarmed) >= 61:
                    prewarm_done.set()
            return raw_img, "image/jpeg"

        fake_runtime = SimpleNamespace(
            info={"state": "ready"},
            lock=rt_lock,
            retrieve=Mock(return_value={
                "candidates": rows(80),
                "diagnostics": {"temporal_results": [{"video_id": "L01_V002", "frame_id": 9, "keyframe_n": 99, "score": 0.9}]},
            }),
            thumbnail=fake_thumb,
        )
        with self._serve(handler(fake_runtime, TOKEN)) as (url, _):
            client = RemoteWorker(url, TOKEN, ("L01",))
            try:
                reply = client.request("/retrieve", {"structured_query": {"raw_query": "q"}})
                self.assertEqual(len(reply["candidates"]), 80)
                self.assertTrue(prewarm_done.wait(timeout=5))
            finally:
                client.close()
        self.assertEqual(lock_held_during_prewarm, [])
        self.assertIn(("L01_V001", 1), prewarmed)
        self.assertIn(("L01_V001", 60), prewarmed)
        self.assertNotIn(("L01_V001", 61), prewarmed)
        self.assertIn(("L01_V002", 99), prewarmed)

    def test_connection_aborted_retries_only_when_reused(self):
        from io import BytesIO
        from email.message import Message

        def make_response(payload):
            headers = Message()
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode()
            resp = BytesIO(body)
            resp.status = 200
            resp.headers = headers
            resp.will_close = False
            resp.getheader = headers.get
            return resp

        class FakeConn:
            def __init__(self, responses):
                self.sock = SimpleNamespace(settimeout=Mock())
                self.timeout = 30
                self._responses = list(responses)
                self.closed = False

            def request(self, method, route, body=None, headers=None):
                item = self._responses.pop(0)
                if isinstance(item, Exception):
                    raise item
                self._next = item

            def getresponse(self):
                return self._next

            def close(self):
                self.closed = True
                self.sock = None

        conn1 = FakeConn([
            make_response({"state": "ready", "conn": 1}),
            ConnectionAbortedError(10053, "Software caused connection abort"),
        ])
        conn2 = FakeConn([make_response({"state": "ready", "conn": 2})])
        opened = []

        def open_conn(host, port, timeout):
            conn = [conn1, conn2][len(opened)]
            opened.append(conn)
            return conn

        worker = RemoteWorker("http://127.0.0.1:9999", TOKEN, ("L01",))
        with patch.object(worker, "_open_connection", side_effect=open_conn):
            first = worker.request("/status")
            second = worker.request("/status")
        self.assertEqual(first, {"state": "ready", "conn": 1})
        self.assertEqual(second, {"state": "ready", "conn": 2})
        self.assertEqual(len(opened), 2)
        self.assertTrue(conn1.closed)
        self.assertFalse(worker.transport_failed)
        worker.close()

        fresh_conn = FakeConn([ConnectionAbortedError(10053, "Software caused connection abort")])
        fresh_worker = RemoteWorker("http://127.0.0.1:9999", TOKEN, ("L01",))
        with patch.object(fresh_worker, "_open_connection", return_value=fresh_conn) as open_fresh:
            with self.assertRaisesRegex(RuntimeError, "School worker unavailable"):
                fresh_worker.request("/status")
        open_fresh.assert_called_once()
        self.assertTrue(fresh_worker.transport_failed)
        self.assertTrue(fresh_conn.closed)

    def test_handler_disables_nagle_and_uses_http11(self):
        worker_handler = handler(SimpleNamespace(), TOKEN)
        self.assertIs(worker_handler.disable_nagle_algorithm, True)
        self.assertEqual(worker_handler.protocol_version, "HTTP/1.1")


if __name__ == "__main__":
    unittest.main()
