from contextlib import contextmanager
from io import BytesIO
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from kis import media_query as media


def probe(duration=2, **overrides):
    stream = {"width": 320, "height": 180, "duration": str(duration), "avg_frame_rate": "10/1", **overrides}
    return json.dumps({"streams": [stream], "format": {"duration": str(duration)}}).encode()


class ImageDecodeTest(unittest.TestCase):
    @staticmethod
    def encoded(size=(40, 20), image_format="JPEG", **options):
        output = BytesIO()
        Image.new("RGB", size, (200, 10, 10)).save(output, image_format, **options)
        return output.getvalue()

    def test_supported_formats_are_rgb_oriented_and_closed(self):
        for image_format in ("JPEG", "PNG", "WEBP"):
            with media.decode_image_query(self.encoded(image_format=image_format)) as query:
                image = query.images[0]
                self.assertEqual((image.mode, image.size), ("RGB", (40, 20)))
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways, as phone cameras do
        with media.decode_image_query(self.encoded(exif=exif)) as query:
            self.assertEqual(query.images[0].size, (20, 40))

    def test_invalid_truncated_oversized_and_unsupported_images_are_rejected(self):
        good = self.encoded()
        for data in (b"", "text", b"not an image", good[:len(good) // 2], self.encoded(image_format="GIF"),
                     b"x" * (media.MAX_IMAGE_BYTES + 1)):
            with self.subTest(data=data[:10]), self.assertRaises(ValueError):
                with media.decode_image_query(data):
                    self.fail("invalid input")
        with patch.object(media, "MAX_IMAGE_PIXELS", 799), self.assertRaisesRegex(ValueError, "megapixels"):
            with media.decode_image_query(good):
                self.fail("too many pixels")


class VideoDecodeTest(unittest.TestCase):
    def test_samples_are_closed_and_upload_deleted_before_inference(self):
        paths = []

        def run(command):
            if "ffprobe" in command[0]:
                path = Path(command[-1])
                self.assertEqual(path.read_bytes(), b"video bytes")
                paths.append(path)
                return probe()
            self.assertIn("file,pipe", command)
            self.assertIn(media.INPUT_FORMATS, command)
            return bytes([50]) * (media.SAMPLE_SIZE ** 2 * 3 * 4)

        with patch.object(media.shutil, "which", side_effect=lambda name: name), \
                patch.object(media, "_run_media_tool", side_effect=run):
            with media.decode_video_query(b"video bytes") as clip:
                self.assertFalse(paths[0].exists())
                self.assertEqual(len(clip.images), 4)
                self.assertEqual(clip.metadata["sampled_frames"], 4)
                image = clip.images[0]
                self.assertEqual(image.getpixel((0, 0)), (50, 50, 50))
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))

    def test_input_and_missing_tools_rejected_without_subprocess(self):
        with patch.object(media, "_run_media_tool") as run:
            for data in (b"", "not bytes", b"x" * (media.MAX_VIDEO_BYTES + 1)):
                with self.subTest(size=len(data)):
                    with self.assertRaises(ValueError):
                        with media.decode_video_query(data):
                            self.fail("invalid input")
            with patch.object(media.shutil, "which", return_value=None):
                with self.assertRaises(RuntimeError):
                    with media.decode_video_query(b"video"):
                        self.fail("tools unavailable")
            run.assert_not_called()

    def test_duration_resolution_and_fps_are_bounded(self):
        for data in (probe(.01), probe(61), probe("nan"), probe(2, width=0),
                     probe(2, width=10000, height=10000), probe(2, avg_frame_rate="121/1"),
                     probe(2, avg_frame_rate="0/0"), b'{"streams":[]}'):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    media._video_metadata(data)
        for duration in (.1, 3, 60):
            self.assertEqual(media._video_metadata(probe(duration))["duration_seconds"], duration)

    def test_incomplete_or_excess_samples_rejected_and_temp_cleaned(self):
        for raw in (b"", b"incomplete", b"x" * (media.SAMPLE_SIZE ** 2 * 3 * 7)):
            with self.subTest(size=len(raw)), patch.object(media.shutil, "which", side_effect=lambda name: name), \
                    patch.object(media, "_run_media_tool", side_effect=[probe(), raw]):
                with self.assertRaises(ValueError):
                    with media.decode_video_query(b"video"):
                        self.fail("bad output")

    def test_tool_errors_are_sanitized_and_have_timeout(self):
        with patch.object(media.subprocess, "run", return_value=SimpleNamespace(returncode=1, stderr=b"private-path-and-secret")) as run:
            with self.assertRaises(ValueError) as error:
                media._run_media_tool(["ffmpeg", "args"])
            self.assertNotIn("private", str(error.exception))
            self.assertEqual(run.call_args.kwargs["timeout"], media.DECODE_TIMEOUT_SECONDS)
        with patch.object(media.subprocess, "run", side_effect=subprocess.TimeoutExpired("ffmpeg", 20)):
            with self.assertRaisesRegex(ValueError, "timed out"):
                media._run_media_tool(["ffmpeg"])


class VideoRetrievalTest(unittest.TestCase):
    def test_repeated_hits_expand_the_search_with_the_same_vector(self):
        rows = [{"video_id": "L01_V001", "frame_id": i, "score": .9 - i / 1000}
                for i in range(100)]
        retriever = Mock(search=Mock(side_effect=[rows[:10] * 10, rows]))
        diagnostics = {}
        results = media.retrieve_media_query(np.eye(1, 768, dtype=np.float32)[0], retriever, None,
            top_k=100, pool_diagnostics=diagnostics)
        self.assertEqual(len(results), 100)
        self.assertEqual(len({row["frame_id"] for row in results}), 100)
        self.assertEqual([call.kwargs["top_k"] for call in retriever.search.call_args_list], [100, 200])
        np.testing.assert_array_equal(retriever.search.call_args_list[0].args[0],
                                      retriever.search.call_args_list[1].args[0])
        self.assertEqual(diagnostics["expansions"], 1)

    def test_full_text_rank_fusion_weights_union_metadata_and_no_input_mutation(self):
        text = [{"video_id": "L01_V001", "frame_id": 1, "score": 20,
                 "final_score": .9, "keyframe_n": 2, "retrieval_text": "red shirt",
                 "text_ranking_score": .9, "vlm_raw_score": 10,
                 "evidence": {"bm25": {"raw_score": 20}}},
                {"video_id": "L01_V001", "frame_id": 2, "score": .5}]
        visual = [{"video_id": "L01_V001", "frame_id": 3, "score": .99},
                  {"video_id": "L01_V001", "frame_id": 2, "score": .8}]
        before = json.dumps([text, visual], sort_keys=True)
        result = media.fuse_text_media_results(text, visual)
        by_frame = {item["frame_id"]: item for item in result}
        self.assertEqual(len(result), 3)
        self.assertAlmostEqual(by_frame[1]["score"], .7)
        self.assertAlmostEqual(by_frame[3]["score"], .3)
        self.assertAlmostEqual(by_frame[2]["score"], 61 / 62)
        self.assertEqual(result[0]["frame_id"], 2)
        self.assertEqual(by_frame[1]["keyframe_n"], 2)
        self.assertEqual(by_frame[1]["evidence"]["text_pipeline"]["evidence"], text[0]["evidence"])
        self.assertNotIn("vlm_raw_score", by_frame[1])
        self.assertNotIn("text_ranking_score", by_frame[1])
        self.assertEqual(json.dumps([text, visual], sort_keys=True), before)

    def test_full_text_rank_fusion_deduplicates_caps_and_rejects_nonfinite_scores(self):
        rows = [{"video_id": "L01_V001", "frame_id": i, "score": .8} for i in range(120)]
        result = media.fuse_text_media_results([rows[0], *rows], [])
        self.assertEqual(len(result), 100)
        self.assertEqual(len({item["frame_id"] for item in result}), 100)
        self.assertAlmostEqual(result[1]["score"], .7 * 61 / 62)
        self.assertEqual(media.fuse_text_media_results([], []), [])
        for field in ("score", "final_score"):
            with self.assertRaises(ValueError):
                media.fuse_text_media_results([{**rows[0], field: float("nan")}], [])

    def test_normalized_pool_uses_image_encoder_and_hydrates_without_text_search(self):
        vectors = np.zeros((2, 768), dtype=np.float32)
        vectors[0, 0], vectors[1, 1] = 2, 4
        encoder = Mock(encode_images=Mock(return_value=vectors))
        retriever = Mock(search=Mock(return_value=[
            {"video_id": "L01_V001", "frame_id": 10, "score": .8},
            {"video_id": "L01_V001", "frame_id": 10, "score": .8},
            {"video_id": "L02_V001", "frame_id": 20, "score": .9},
        ]))
        captions = Mock(get_caption=Mock(return_value={"caption": "Scene", "retrieval_text": "Scene", "keyframe_n": 1}))
        images = [object(), object()]
        results = media.retrieve_media_query(media.pool_images(images, encoder), retriever, captions, top_k=2)
        actual = retriever.search.call_args.args[0]
        self.assertAlmostEqual(float(np.linalg.norm(actual)), 1, places=6)
        np.testing.assert_allclose(actual[:2], np.ones(2) / np.sqrt(2), atol=1e-6)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["video_id"], "L02_V001")
        self.assertEqual(results[0]["caption"], "Scene")
        self.assertEqual(results[0]["vlm_status"], "skipped_media_query")
        captions.search.assert_not_called()
        encoder.encode_text.assert_not_called()

    def test_invalid_embeddings_are_rejected_before_retrieval(self):
        for vectors in (np.zeros((1, 768)), np.ones((1, 384)), np.full((1, 768), np.nan)):
            with self.assertRaises(RuntimeError):
                media.pool_images([object()], Mock(encode_images=Mock(return_value=vectors)))


class MediaAPITest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from kis import web_app
        self.web = web_app
        self.service = Mock(search_media=Mock(return_value={"input_type": "video", "results": []}))
        self.patcher = patch.object(web_app, "service", self.service)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.client = TestClient(web_app.app)

    def test_raw_upload_works_without_multipart_and_without_llm(self):
        response = self.client.post("/api/search/video", content=b"video", headers={"Content-Type": "video/mp4"})
        self.assertEqual(response.status_code, 200)
        self.service.search_media.assert_called_once_with(b"video", "video", "")
        self.service.search.assert_not_called()

    def test_image_upload_passes_optional_text(self):
        response = self.client.post("/api/search/image", params={"text": "áo đỏ & mũ"}, content=b"image",
                                    headers={"Content-Type": "image/png"})
        self.assertEqual(response.status_code, 200)
        self.service.search_media.assert_called_once_with(b"image", "image", "áo đỏ & mũ")
        self.service.search_media.reset_mock()
        for params, headers, status in (({"text": "x" * 2001}, {"Content-Type": "image/png"}, 422),
                                        ({}, {"Content-Type": "video/mp4"}, 415),
                                        ({}, {"Content-Type": "image/png",
                                              "Content-Length": str(media.MAX_IMAGE_BYTES + 1)}, 413)):
            self.assertEqual(self.client.post("/api/search/image", params=params, content=b"image",
                                              headers=headers).status_code, status)
        self.service.search_media.assert_not_called()

    def test_bad_mime_empty_and_declared_oversize_are_rejected(self):
        cases = [(b"video", {"Content-Type": "application/json"}, 415),
                 (b"", {"Content-Type": "video/mp4"}, 422),
                 (b"x", {"Content-Type": "video/mp4", "Content-Length": str(media.MAX_VIDEO_BYTES + 1)}, 413)]
        for data, headers, status in cases:
            self.assertEqual(self.client.post("/api/search/video", content=data, headers=headers).status_code, status)
        self.service.search_media.assert_not_called()

    def test_streamed_upload_limit_cannot_be_bypassed_by_content_length(self):
        with patch.object(self.web, "MAX_VIDEO_BYTES", 3):
            response = self.client.post("/api/search/video", content=b"1234",
                headers={"Content-Type": "video/mp4", "Content-Length": "1"})
        self.assertEqual(response.status_code, 413)
        self.service.search_media.assert_not_called()

    def test_decode_errors_are_422_and_missing_runtime_503(self):
        for error, status in ((ValueError("invalid clip"), 422), (RuntimeError("missing tools"), 503)):
            self.service.search_media.side_effect = error
            response = self.client.post("/api/search/video", content=b"video", headers={"Content-Type": "video/mp4"})
            self.assertEqual(response.status_code, status)

    def test_video_service_does_not_need_query_planner_or_qwen(self):
        from kis.web_app import SearchService

        @contextmanager
        def decode(data):
            yield media.DecodedMediaQuery([object()], {"duration_seconds": 2, "sampled_frames": 1})

        service = SearchService()
        service._load = Mock()
        service.visual_encoder = Mock(encode_images=Mock(return_value=np.eye(1, 768, dtype=np.float32)))
        service.visual_retriever = Mock(search=Mock(return_value=[
            {"video_id": "L01_V001", "frame_id": i, "score": .9} for i in range(200)]))
        service.caption_retriever = Mock(get_caption=Mock(return_value={"keyframe_n": 1}))
        service.image_source = SimpleNamespace(reference=lambda *_: Path("001.jpg"))
        with patch.object(self.web, "decode_video_query", decode), \
                patch("kis.structure_query.create_query_structurer", side_effect=AssertionError("No LLM for video")):
            result = service.search_media(b"video", "video")
        self.assertEqual(result["input_type"], "video")
        self.assertIsNone(result["query_api"])
        self.assertFalse(result["vlm_enabled"])
        self.assertEqual(len(result["results"]), 200)
        self.assertEqual(service.visual_retriever.search.call_args.kwargs["top_k"], 200)
        self.assertEqual(result["result_limit"], 200)
        self.assertEqual(result["llm_scored_count"], 0)

    def test_runtime_connection_failure_is_actionable_and_closes_samples(self):
        from kis.web_app import SearchService

        image = Image.new("RGB", (4, 4))

        @contextmanager
        def decode(data):
            try:
                yield media.DecodedMediaQuery([image], {})
            finally:
                image.close()

        service = SearchService()
        service._load = Mock(side_effect=Exception("Synthetic Milvus transport error"))
        with patch.object(self.web, "decode_video_query", decode), self.assertLogs(self.web.logger, level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "Docker/Milvus"):
                service.search_media(b"video", "video")
        with self.assertRaises(ValueError):
            image.getpixel((0, 0))

    def test_video_with_text_scores_only_first_twenty_of_two_hundred_without_backfill(self):
        from kis.web_app import SearchService

        @contextmanager
        def decode(data):
            yield media.DecodedMediaQuery([object()], {"duration_seconds": 5, "sampled_frames": 1})

        @contextmanager
        def open_candidate(candidate, lookup):
            yield None if candidate["frame_id"] == 0 else Path(f"{candidate['frame_id']}.jpg")

        service = SearchService()
        service._load = Mock()
        service.vlm_enabled = True
        service.vlm_reranker = Mock(score=Mock(return_value=8))
        service.visual_encoder = Mock(encode_images=Mock(return_value=np.eye(1, 768, dtype=np.float32)),
                                      encode_text=Mock(return_value=np.ones(768, dtype=np.float32)))
        service.visual_retriever = Mock(search=Mock(return_value=[
            {"video_id": "L01_V001", "frame_id": i, "score": 1 - i / 201} for i in range(200)]))
        service.caption_retriever = Mock(get_caption=Mock(side_effect=lambda video_id, frame: {"keyframe_n": frame + 1}))
        service.image_source = SimpleNamespace(reference=lambda *_: Path("001.jpg"), open_candidate=open_candidate)
        service.query_structurer = SimpleNamespace(config=SimpleNamespace(provider="groq", protocol="openai", model="test"))
        text_results = [{"video_id": "L01_V001", "frame_id": i, "score": .8,
                         "final_score": .8, "keyframe_n": i + 1} for i in range(200)]
        structured = {"query_id": "text", "raw_query": "red shirt", "query_variants": ["person wearing red"]}
        with patch.object(self.web, "decode_video_query", decode), \
                patch.object(self.web, "create_structured_query", return_value=structured) as structure, \
                patch.object(self.web, "solve_kis", return_value=text_results) as solve:
            result = service.search_media(b"video", "video", "  red shirt  ")
        structure.assert_called_once_with("red shirt", output_path=None, generator=service.query_structurer)
        self.assertEqual(solve.call_args.kwargs["rerank_top_k"], 0)
        self.assertIsNone(solve.call_args.kwargs["vlm_reranker"])
        self.assertIs(solve.call_args.kwargs["text_bm25_retriever"], service.bm25_retriever)
        self.assertIs(solve.call_args.kwargs["text_semantic_retriever"], service.caption_retriever)
        self.assertIs(solve.call_args.kwargs["text_reranker_config"], service.runtime_config.text_reranker)
        self.assertIs(solve.call_args.kwargs["ocr_config"], service.runtime_config.ocr)
        self.assertEqual(len(result["results"]), 200)
        self.assertEqual(service.visual_retriever.search.call_args.kwargs["top_k"], 200)
        self.assertEqual(service.vlm_reranker.score.call_count, 19)
        self.assertEqual({int(call.args[0].stem) for call in service.vlm_reranker.score.call_args_list}, set(range(1, 20)))
        self.assertTrue(all(call.args[1] == "red shirt" for call in service.vlm_reranker.score.call_args_list))
        by_frame = {item["frame_id"]: item for item in result["results"]}
        self.assertEqual(by_frame[0]["vlm_status"], "missing_image")
        self.assertTrue(all(by_frame[i]["vlm_status"] == "unscored" for i in range(20, 200)))
        self.assertEqual(result["llm_scored_count"], 19)
        self.assertEqual(result["llm_scoring_limit"], 20)
        self.assertEqual(result["raw_query"], "red shirt")
        self.assertEqual(result["query_api"]["provider"], "groq")
        self.assertEqual(result["query_variants"], ["person wearing red"])
        self.assertEqual(result["fusion_method"], "text_media_weighted_rrf")
        service.visual_encoder.encode_text.assert_not_called()  # text is handled by solve_kis, not embedding fusion

    def test_disabled_vlm_still_runs_full_text_pipeline_and_changes_retrieval(self):
        from kis.web_app import SearchService

        @contextmanager
        def decode(data):
            yield media.DecodedMediaQuery([object()], {"duration_seconds": 5})

        service = SearchService()
        service._load = Mock()
        service.vlm_enabled = False
        service.vlm_reranker = Mock()
        service.visual_encoder = Mock(encode_images=Mock(return_value=np.eye(1, 768, dtype=np.float32)),
                                      encode_text=Mock(return_value=np.ones(768, dtype=np.float32)))
        service.visual_retriever = Mock(search=Mock(return_value=[
            {"video_id": "L01_V001", "frame_id": i, "score": .8} for i in range(200)]))
        service.caption_retriever = Mock(get_caption=Mock(return_value={"keyframe_n": 1}))
        service.image_source = SimpleNamespace(reference=lambda *_: Path("001.jpg"))
        service.query_structurer = SimpleNamespace(config=SimpleNamespace(provider="groq", protocol="openai", model="test"))
        structured = {"query_id": "text", "raw_query": "First sentence\nred shirt", "query_variants": ["red shirt"]}
        text_results = [{"video_id": "L01_V001", "frame_id": 200, "score": .8, "keyframe_n": 201}]
        with patch.object(self.web, "decode_video_query", decode), \
                patch.object(self.web, "create_structured_query", return_value=structured) as structure, \
                patch.object(self.web, "solve_kis", return_value=text_results):
            result = service.search_media(b"video", "video", "First sentence\nred shirt")
        self.assertEqual(result["results"][0]["frame_id"], 200)  # text-only candidate beats video-only candidate
        self.assertAlmostEqual(result["results"][0]["score"], .7)
        self.assertEqual(result["results"][0]["vlm_status"], "disabled")
        self.assertEqual(result["raw_query"], "First sentence\nred shirt")
        self.assertEqual(result["text_weight"], .7)
        structure.assert_called_once_with("First sentence\nred shirt", output_path=None, generator=service.query_structurer)
        self.assertEqual(result["llm_scored_count"], 0)
        self.assertFalse(result["vlm_enabled"])
        service.vlm_reranker.score.assert_not_called()

    def test_video_with_text_runs_real_text_solver_with_planner_three_streams_and_text_reranker(self):
        from kis.web_app import SearchService
        from kis.text_reranker import TextRerankerConfig
        from kis.llm import _api_ssl_context
        from tests.test_structure_query import valid_generated_query

        _api_ssl_context()  # Initialize Windows certificates before isolating environment.

        @contextmanager
        def decode(data):
            yield media.DecodedMediaQuery([object()], {"duration_seconds": 5})

        def hit(frame, score=.8):
            return {"video_id": "L01_V001", "frame_id": frame, "score": score}

        generated = valid_generated_query()
        generated["entities"] = []
        generated["stream_queries"] = {stream: list(generated["query_variants"])
                                       for stream in ("visual", "bm25", "semantic")}
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}, clear=True):
            service = SearchService()
            service._load = Mock()
            service.vlm_enabled = False
            service.vlm_reranker = Mock()
            service.runtime_config = replace(service.runtime_config,
                text_reranker=TextRerankerConfig(mode="rerank"))
            service.text_reranker = Mock(score_pairs=Mock(side_effect=lambda pairs: list(range(len(pairs)))))
            service.visual_encoder = Mock(
                spec=["encode_images", "encode_text"],
                encode_images=Mock(return_value=np.eye(1, 768, dtype=np.float32)),
                encode_text=Mock(return_value=np.eye(1, 768, k=1, dtype=np.float32)[0]))
            service.visual_retriever = Mock(spec=["search"], search=Mock(side_effect=lambda vector, **kw:
                [hit(i, .9 - i / 1000) for i in range(200)] if vector[0] else [hit(101)]))
            service.bm25_retriever = Mock(spec=["search_bm25"], search_bm25=Mock(return_value=[hit(2, 10)]))
            service.caption_retriever = Mock(
                spec=["search", "get_caption"],
                search=Mock(return_value=[hit(i + 100) for i in range(200)]),
                get_caption=Mock(side_effect=lambda vid, frame: {
                    "retrieval_text": f"caption {frame}", "keyframe_n": frame + 1}))
            service.image_source = SimpleNamespace(reference=lambda *_: Path("001.jpg"))
            with patch.object(self.web, "decode_video_query", decode), \
                    patch("kis.llm.HTTPQueryStructurer.generate", return_value=generated) as planner, \
                    patch("kis.llm.HTTPQueryStructurer._post", side_effect=AssertionError("No live API in tests")):
                result = service.search_media(b"video", "video", "First sentence.\nSecond sentence.")
        planner.assert_called_once_with("First sentence.\nSecond sentence.")
        self.assertGreater(service.visual_encoder.encode_text.call_count, 0)
        self.assertGreater(service.bm25_retriever.search_bm25.call_count, 0)
        self.assertGreater(service.caption_retriever.search.call_count, 0)
        self.assertGreater(service.text_reranker.score_pairs.call_count, 0)
        self.assertEqual(result["text_reranker"]["status"], "applied")
        self.assertEqual(len(result["results"]), 200)
        self.assertEqual(len({row["frame_id"] for row in result["results"]}), 200)
        self.assertIn(101, {row["frame_id"] for row in result["results"]})
        self.assertNotEqual(result["results"][0]["frame_id"], 0)
        self.assertEqual(result["query_api"]["provider"], "groq")
        self.assertEqual(result["query_variants"], [result["raw_query"], *generated["query_variants"]])
        self.assertNotIn("test-key", json.dumps(result))
        service.vlm_reranker.score.assert_not_called()

    def test_temporal_auxiliary_evidence_does_not_reduce_frames_or_receive_vlm_scores(self):
        from kis.web_app import SearchService

        @contextmanager
        def decode(data):
            yield media.DecodedMediaQuery([object()], {})

        temporal = {"status": "partial", "verified": False, "events": []}
        service = SearchService()
        service._load = Mock()
        service.vlm_enabled = True
        service.vlm_reranker = Mock()
        service.image_source = SimpleNamespace(reference=lambda *_: Path("001.jpg"))
        config = SimpleNamespace(provider="groq", protocol="openai", model="test")
        service.visual_encoder = Mock(encode_images=Mock(return_value=np.eye(1, 768, dtype=np.float32)))
        service._retrieve_text = Mock(return_value=(
            [{"video_id": "L01_V001", "frame_id": i, "keyframe_n": i + 1, "score": .8}
             for i in range(200)],
            {"query_variants": ["pour then stir"]},
            {"temporal": {"status": "applied", "presentation": "auxiliary"}, "temporal_results": [
                {"video_id": "L01_V001", "frame_id": 200, "keyframe_n": 201, "score": .8,
                 "temporal": temporal, "vlm_status": "skipped_temporal"}]}, config))
        with patch.object(self.web, "decode_video_query", decode), \
                patch.object(self.web, "retrieve_media_query", return_value=[]):
            result = service.search_media(b"video", "video", "pour then stir")
        self.assertEqual(len(result["results"]), 200)
        self.assertEqual(result["llm_scoring_limit"], 20)
        self.assertEqual(result["llm_scored_count"], 0)
        self.assertFalse(result["temporal_results"][0]["temporal"]["verified"])
        self.assertTrue(all(row["temporal"] is None for row in result["results"]))
        self.assertIsNone(result["temporal_results"][0]["vlm_score"])
        service.vlm_reranker.score.assert_not_called()

    def test_vlm_budget_applies_after_union_and_selects_text_only_candidates(self):
        from kis.web_app import SearchService

        @contextmanager
        def decode(data):
            yield media.DecodedMediaQuery([object()], {})

        @contextmanager
        def open_candidate(candidate, lookup):
            yield Path(f"{candidate['frame_id']}.jpg")

        def rows(start):
            return [{"video_id": "L01_V001", "frame_id": start + i, "score": .8,
                     "keyframe_n": start + i + 1} for i in range(200)]

        service = SearchService()
        service._load = Mock()
        service.vlm_enabled = True
        service.vlm_reranker = Mock(score=Mock(return_value=8))
        service.image_source = SimpleNamespace(reference=lambda *_: Path("001.jpg"), open_candidate=open_candidate)
        service.visual_encoder = Mock(encode_images=Mock(return_value=np.eye(1, 768, dtype=np.float32)))
        service._retrieve_text = Mock(return_value=(rows(200), {"query_variants": ["red shirt"]}, {},
            SimpleNamespace(provider="groq", protocol="openai", model="test")))
        with patch.object(self.web, "decode_video_query", decode), \
                patch.object(self.web, "retrieve_media_query", return_value=rows(0)):
            result = service.search_media(b"video", "video", "red shirt")
        self.assertEqual(len(result["results"]), 200)
        self.assertEqual(service.vlm_reranker.score.call_count, 20)
        self.assertEqual({int(call.args[0].stem) for call in service.vlm_reranker.score.call_args_list},
                          set(range(200, 220)))
        self.assertEqual(result["llm_scored_count"], 20)
        service._retrieve_text.assert_called_once_with("red shirt", rerank_top_k=0)

    def test_text_planner_failure_does_not_silently_fall_back_to_video_and_closes_images(self):
        from kis.web_app import SearchService
        image = Image.new("RGB", (4, 4))

        @contextmanager
        def decode(data):
            try:
                yield media.DecodedMediaQuery([image], {})
            finally:
                image.close()

        service = SearchService()
        service._load = Mock()
        service.visual_encoder = Mock(encode_images=Mock(return_value=np.eye(1, 768, dtype=np.float32)))
        service._retrieve_text = Mock(side_effect=RuntimeError("planner unavailable"))
        with patch.object(self.web, "decode_video_query", decode), \
                patch.object(self.web, "retrieve_media_query", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "planner unavailable"):
                service.search_media(b"video", "video", "red shirt")
        with self.assertRaises(ValueError):
            image.getpixel((0, 0))

    def test_image_search_uses_the_shared_runtime_and_rejects_bad_requests_before_loading(self):
        from kis.web_app import SearchService

        upload = BytesIO()
        Image.new("RGB", (64, 32), (10, 20, 30)).save(upload, "PNG")
        service = SearchService()
        service._load = Mock()
        service.image_source = None
        service.visual_encoder = Mock(encode_images=Mock(return_value=np.eye(1, 768, dtype=np.float32)))
        service.visual_retriever = Mock(search=Mock(return_value=[
            {"video_id": "L01_V001", "frame_id": i, "keyframe_n": i + 1, "score": .9} for i in range(200)]))
        result = service.search_media(upload.getvalue(), "image")
        self.assertEqual(result["input_type"], "image")
        self.assertEqual((result["media"]["width"], result["media"]["height"]), (64, 32))
        self.assertEqual(len(result["results"]), 200)
        self.assertEqual(result["llm_scoring_limit"], 0)
        service._load.reset_mock()
        for data, kind, text in ((b"", "image", ""), (b"x", "audio", ""), (b"x", "image", None),
                                 (b"x", "image", "x" * 2001), (b"not an image", "image", "")):
            with self.assertRaises(ValueError):
                service.search_media(data, kind, text)
        service._load.assert_not_called()


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires installed FFmpeg/ffprobe")
class RealVideoDecodeTest(unittest.TestCase):
    def test_five_second_video_samples_full_clip_with_six_frame_budget(self):
        with tempfile.TemporaryDirectory(prefix="kis-video-test-") as directory:
            path = Path(directory) / "query.mp4"
            subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=320x180:rate=10", "-t", "5", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                capture_output=True, check=True, timeout=30)
            with media.decode_video_query(path.read_bytes()) as clip:
                self.assertEqual(clip.metadata["duration_seconds"], 5)
                self.assertEqual(len(clip.images), 6)
                self.assertAlmostEqual(clip.metadata["sample_fps"], 1.2)

    def test_real_two_second_clip_and_playlist_rejection(self):
        with tempfile.TemporaryDirectory(prefix="kis-video-test-") as directory:
            path = Path(directory) / "test.mp4"
            subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
                "testsrc2=size=320x180:rate=10", "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                capture_output=True, check=True, timeout=30)
            with media.decode_video_query(path.read_bytes()) as clip:
                self.assertEqual(clip.metadata["duration_seconds"], 2)
                self.assertEqual(len(clip.images), 4)
            with self.assertRaises(ValueError):
                with media.decode_video_query(b"#EXTM3U\nhttp://127.0.0.1:1/private.ts\n"):
                    self.fail("Playlist was accepted")


class VideoLatencyOptimizationsTest(unittest.TestCase):
    def test_long_clip_uses_parallel_fast_seek_and_falls_back_on_error(self):
        frame_bytes = media.SAMPLE_SIZE ** 2 * 3
        seek_calls = []

        def run_fast(command):
            if "ffprobe" in command[0]:
                return probe(duration=18)
            seek_calls.append(command)
            self.assertIn("-ss", command)
            self.assertLess(command.index("-ss"), command.index("-i"))
            return bytes([42]) * frame_bytes

        with patch.object(media.shutil, "which", side_effect=lambda name: name), \
                patch.object(media, "_run_media_tool", side_effect=run_fast):
            with media.decode_video_query(b"long-video") as clip:
                self.assertEqual(len(clip.images), media.MAX_SAMPLE_FRAMES)
                self.assertEqual(len(seek_calls), media.MAX_SAMPLE_FRAMES)

        # Fallback to single-pass sequential decode if fast-seek fails.
        fallback_calls = []

        def run_fallback(command):
            if "ffprobe" in command[0]:
                return probe(duration=18)
            if "-ss" in command:
                raise ValueError("seek failed")
            fallback_calls.append(command)
            return bytes([7]) * (frame_bytes * media.MAX_SAMPLE_FRAMES)

        with patch.object(media.shutil, "which", side_effect=lambda name: name), \
                patch.object(media, "_run_media_tool", side_effect=run_fallback):
            with media.decode_video_query(b"long-video") as clip:
                self.assertEqual(len(clip.images), media.MAX_SAMPLE_FRAMES)
                self.assertEqual(len(fallback_calls), 1)

    def test_video_vector_cache_skips_decode_and_encode_on_repeat(self):
        from kis import web_app

        service = web_app.SearchService()
        service.state = "ready"
        service.object_lookup = None
        vec = np.eye(1, 768, dtype=np.float32)
        service.visual_encoder = Mock(spec=["encode_images"], encode_images=Mock(return_value=vec))
        rows = [{"video_id": "L01_V001", "frame_id": i, "keyframe_n": i + 1, "score": 0.9 - i / 1000} for i in range(200)]
        service.visual_retriever = Mock(spec=["search"], search=Mock(return_value=rows))
        service.caption_retriever = Mock(spec=["get_caption"], get_caption=Mock(return_value=None))

        decode_count = 0

        @contextmanager
        def fake_decode(_data):
            nonlocal decode_count
            decode_count += 1
            img = Image.new("RGB", (32, 32))
            try:
                yield media.DecodedMediaQuery([img], {"duration_seconds": 2.0, "sampled_frames": 1})
            finally:
                img.close()

        with patch.object(web_app, "decode_video_query", side_effect=fake_decode):
            first = service.search_media(b"same-video-bytes", "video")
            second = service.search_media(b"same-video-bytes", "video")
        self.assertEqual(decode_count, 1)
        self.assertEqual(service.visual_encoder.encode_images.call_count, 1)
        self.assertEqual(first["results"], second["results"])
        self.assertEqual(second["stage_seconds"]["decode"], 0.0)


if __name__ == "__main__":
    unittest.main()
