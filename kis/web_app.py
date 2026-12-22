from collections import OrderedDict
from contextlib import asynccontextmanager
import csv
import hashlib
import logging
import math
import os

import numpy as np
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Literal
from threading import Lock, Thread
from time import perf_counter

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from kis.paths import (DATA_DIR, KIS_ROOT, MAPPING_DIR, VIDEO_ID_PATTERN, is_keyframe_image, local_image_settings,
                       resolve_video_artifact, video_clip_path, video_image_dir)
from kis.caption_schema import load_frame_mapping
from kis.solve_kis import _resolve_candidate_image_path, solve_kis, rerank_candidates_with_vlm
from kis.ranking import get_search_profile
from kis.config import load_runtime_config, load_caption_runtime
from kis.structure_query import MAX_QUERY_CHARS, create_structured_query
from kis.llm import PROVIDER_PRESETS, load_query_api_config
from kis.text_reranker import LazyCrossEncoder
from kis.ocr import OCRRetriever
from kis.result_pool import WEB_RESULT_LIMIT, require_frame_count
from kis.media_query import (
    IMAGE_MIME_TYPES, MAX_IMAGE_BYTES, MAX_VIDEO_BYTES, TEXT_WEIGHT, VIDEO_MIME_TYPES, decode_image_query,
    decode_video_query, fuse_text_media_results, media_query_status, pool_images, retrieve_media_query,
)
from kis.planner_fallback import load_fallback_config, plan_query


WEB_DIR = KIS_ROOT / "web"
logger = logging.getLogger(__name__)
WEB_LLM_LIMIT = 20
SIMILAR_RESULT_LIMIT = 30  # image-to-image: only the nearest frames
MAX_MEDIA_TEXT_CHARS = 2000
MEDIA_VECTOR_CACHE_SIZE = 32


class QueryAPISettings(BaseModel):
    model_config = {"extra": "forbid"}
    provider: str | None = Field(default=None, min_length=1, max_length=64)
    protocol: Literal["openai", "gemini", "anthropic"] | None = None
    model: str | None = Field(default=None, min_length=1, max_length=256)
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = None
    response_format: Literal["auto", "json_object", "json_schema", "text"] | None = None

    def overrides(self):
        values = self.model_dump(exclude_none=True)
        if self.api_key is not None:
            values["api_key"] = self.api_key.get_secret_value()
        return values


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    llm: QueryAPISettings | None = None
    temporal: bool | None = None
    ocr_text: str | None = Field(default=None, min_length=1, max_length=256)
    ocr_region: Literal["all", "content", "overlay", "unknown"] | None = None


def _finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def serialize_search_results(results, object_lookup, image_resolver=None):
    image_resolver = image_resolver or _resolve_candidate_image_path
    serialized = []

    for rank, candidate in enumerate(results, start=1):
        image_path = None
        try:
            image_path = image_resolver(candidate, object_lookup)
        except (OSError, RuntimeError, ValueError):
            pass

        keyframe_n = candidate.get("keyframe_n")
        if keyframe_n is None and image_path is not None:
            try:
                keyframe_n = int(Path(image_path).stem)
            except ValueError:
                pass

        video_id = str(candidate["video_id"])
        frame_id = int(candidate["frame_id"])
        keyframe_n = int(keyframe_n) if keyframe_n is not None else None
        image_url = (
            f"/api/images/{video_id}/{keyframe_n}"
            if image_path is not None and keyframe_n is not None
            else None
        )

        serialized.append(
            {
                "rank": rank,
                "video_id": video_id,
                "image_number": keyframe_n,
                "frame_id": frame_id,
                "image_url": image_url,
                "caption": str(candidate.get("retrieval_text") or ""),
                "caption_raw": str(candidate.get("caption") or ""),
                "evidence": candidate.get("evidence", {}),
                "score": _finite_float(candidate.get("final_score")),
                "fusion_score": _finite_float(candidate.get("fusion_score")),
                "visual_score": _finite_float(candidate.get("visual_score")),
                "bm25_score": _finite_float(candidate.get("bm25_score")),
                "semantic_score": _finite_float(candidate.get("semantic_score")),
                "object_score": _finite_float(candidate.get("object_score")),
                "retrieval_score": _finite_float(candidate.get("score")),
                "text_ranking_score": _finite_float(candidate.get("text_ranking_score")),
                "text_logit": _finite_float(candidate.get("text_logit")),
                "text_rerank_status": candidate.get("text_rerank_status", "disabled"),
                "ocr": candidate.get("ocr"),
                "vlm_score": _finite_float(candidate.get("vlm_raw_score")),
                "vlm_error": candidate.get("vlm_error"),
                "vlm_status": candidate.get("vlm_status", "disabled"),
                "vlm_ocr_used": candidate.get("vlm_ocr_used", False),
                "temporal": serialize_temporal_evidence(candidate.get("temporal"), object_lookup, image_resolver),
            }
        )

    return serialized


def serialize_temporal_evidence(temporal, object_lookup, image_resolver):
    if temporal is None:
        return None
    events = []
    for event in temporal["events"]:
        item = dict(event, image_url=None)
        if event["frame_id"] is not None:
            try:
                path = image_resolver(dict(event), object_lookup)
                if path is not None and event.get("keyframe_n") is not None:
                    item["image_url"] = f"/api/images/{event['video_id']}/{int(event['keyframe_n'])}"
            except (OSError, RuntimeError, ValueError):
                pass
        events.append(item)
    return dict(temporal, events=events)


@lru_cache(maxsize=4096)
def mapped_keyframes(video_id):
    try:
        return frozenset(load_frame_mapping(video_id))
    except (OSError, ValueError, RuntimeError):
        return frozenset()


def frame_vector(video_id, frame_id):
    """Stored visual vector of one frame: row i of the features NPY is row i of the mapping CSV."""
    with resolve_video_artifact(MAPPING_DIR, video_id, ".csv").open(encoding="utf-8", newline="") as handle:
        rows = [i for i, row in enumerate(csv.DictReader(handle)) if int(row["frame_idx"]) == frame_id]
    if len(rows) != 1:
        raise ValueError("Frame không có (hoặc trùng) trong mapping; không tìm tương tự")
    vector = np.asarray(np.load(video_clip_path(video_id), mmap_mode="r", allow_pickle=False)[rows[0]], dtype=np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Vector của frame không hợp lệ")
    return vector


@lru_cache(maxsize=4096)
def find_keyframe_image(video_id, image_number):
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        return None
    if image_number < 0 or image_number not in mapped_keyframes(video_id):
        return None

    image_dir = video_image_dir(video_id)
    if not image_dir.is_dir():
        return None

    for image_path in image_dir.iterdir():
        if is_keyframe_image(image_path, image_number) and image_path.is_file():
            return image_path
    return None


class LazyVLMReranker:
    """Do not load Qwen for temporal queries (or candidates without images)."""

    supports_ocr = True

    def __init__(self):
        self.model = None
        self.load_error = None

    def _load(self):
        if self.load_error is not None:
            raise RuntimeError(self.load_error)
        if self.model is None:
            try:
                from kis.vlm_reranker import VLMReranker
                import torch
                threads = torch.get_num_threads()
                try:
                    # The Windows loader hit a native torch_cpu.dll crash under
                    # concurrent CPU weight preparation. Serialize load only;
                    # restore inference threads even when model loading fails.
                    torch.set_num_threads(1)
                    self.model = VLMReranker()
                finally:
                    torch.set_num_threads(threads)
            except Exception as exc:
                self.load_error = str(exc)
                raise
        return self.model

    @property
    def supports_batch(self):
        return self.model is None or getattr(self.model, "supports_batch", False) is True

    @property
    def last_batch_stats(self):
        value = getattr(self.model, "last_batch_stats", {})
        return value if isinstance(value, dict) else {}

    @property
    def last_batch_errors(self):
        value = getattr(self.model, "last_batch_errors", [])
        return value if isinstance(value, list) else []

    def score_batch(self, image_paths, query, captions=None, *, ocrs=None):
        model = self._load()
        if ocrs is not None and any(ocr is not None for ocr in ocrs) and getattr(model, "supports_ocr", False) is not True:
            raise ValueError("VLM scorer does not support separate OCR evidence")
        return model.score_batch(image_paths, query, captions, ocrs=ocrs)

    def score(self, image_path, query, caption=None, *, ocr=None):
        self._load()
        if ocr is not None:
            if getattr(self.model, "supports_ocr", False) is not True:
                raise ValueError("VLM scorer does not support separate OCR evidence")
            return self.model.score(image_path, query, caption=caption, ocr=ocr)
        return self.model.score(image_path, query, caption=caption)


def _warmup_enabled():
    return os.environ.get("KIS_WARMUP", "1").strip().lower() not in {"0", "false", "no", "off"}


class SearchService:
    def __init__(self):
        self._operation_lock = Lock()
        self._planner_lock = Lock()
        self._media_vector_cache = OrderedDict()
        self.state = "cold"
        self.last_error = None
        self.runtime_config = load_runtime_config()
        self.text_reranker = LazyCrossEncoder(self.runtime_config.text_reranker)
        self.ocr_retriever = OCRRetriever(self.runtime_config.ocr_index or self.runtime_config.caption_root / "ocr/index.sqlite3",
                                          self.runtime_config.video_groups)
        if self.runtime_config.ocr_format == "public_json":
            from kis.public_ocr import PublicOCRRetriever

            self.ocr_retriever = PublicOCRRetriever(self.runtime_config.ocr_root, self.runtime_config.video_groups)
            if self.runtime_config.ocr.mode != "off":
                self.ocr_retriever.validate_config(self.runtime_config.ocr)
        self.profile = get_search_profile(self.runtime_config.retrieval_profile)
        self.caption_artifact_root = self.runtime_config.caption_root
        self.video_groups = self.runtime_config.video_groups
        self.vlm_enabled = os.environ.get("KIS_DISABLE_VLM", "").lower() not in {
            "1",
            "true",
            "yes",
        }
        self.query_structurer = None
        self.last_query_planner = None
        self.visual_encoder = None
        self.visual_retriever = None
        self.caption_retriever = None
        self.bm25_retriever = None
        self.object_lookup = None
        self.vlm_reranker = None
        self.image_source = None
        image_settings = local_image_settings()
        folder_id = os.environ.get("KIS_DRIVE_FOLDER_ID") or (
            image_settings.get("drive_folder_id") if image_settings.get("image_source") == "drive_api" else None)
        if folder_id:
            try:
                from kis.local_images import DriveImages
            except ModuleNotFoundError as exc:
                raise RuntimeError("Direct Drive images require the machine-local kis/local_images.py module") from exc
            self.image_source = DriveImages(folder_id, credentials_file=image_settings.get("credentials_file"))

    def _vlm_batch_stats(self):
        value = getattr(self.vlm_reranker, "last_batch_stats", {})
        return value if isinstance(value, dict) else {}

    def _ocr_status(self):
        return {**self.runtime_config.ocr.public(), **self.ocr_retriever.status()}

    def status(self):
        try:
            query_api = load_query_api_config().public()
        except (OSError, TypeError, ValueError):
            query_api = {"configured": False, "error": "Invalid query API configuration"}
        try:
            fallback_status = load_fallback_config().public()
        except (OSError, ValueError):
            fallback_status = {"enabled": False, "error": "Invalid planner fallback configuration"}
        return {
            "state": self.state,
            "input_modes": ["text", "image", "video"],
            "result_limit": WEB_RESULT_LIMIT,
            "llm_scoring_limit": WEB_LLM_LIMIT,
            "media_input": media_query_status(),
            "vlm_enabled": self.vlm_enabled,
            "last_error": self.last_error,
            "retrieval_profile": self.profile.name,
            "temporal": self.runtime_config.temporal.public(),
            "ocr": self._ocr_status(),
            "text_reranker": dict(self.runtime_config.text_reranker.public(),
                                  loaded=self.text_reranker.model is not None,
                                  load_error=self.text_reranker.load_error),
            "caption_artifact_root": str(self.caption_artifact_root),
            "video_groups": list(self.video_groups),
            "caption_backend": "internvl_dense_v3",
            "image_source": "drive_api" if self.image_source is not None else "local_files",
            "image_root": None if self.image_source is not None else str(DATA_DIR),
            "temporary_image_cleanup": self.image_source is not None,
            "query_planner_configured": query_api["configured"],
            "query_api": query_api,
            "query_planner_fallback": fallback_status,
            "last_query_planner": self.last_query_planner,
            "caption_vectors": self.caption_retriever.index.ntotal if self.caption_retriever is not None else None,
            "caption_groups": (sorted({item["video_id"].split("_")[0] for item in self.caption_retriever.caption_data})
                               if self.caption_retriever is not None else []),
        }

    def _load(self):
        if self.state == "ready":
            return

        self.state = "loading"
        self.last_error = None
        try:
            from kis.text import BM25Retriever
            from kis.objects import ObjectMetadataLookup
            from kis.paths import MAPPING_DIR, OBJECTS_DIR
            from kis.visual import SiglipRetriever, SiglipEncoder
            caption_retriever, video_ids = load_caption_runtime(self.runtime_config)
            if self.runtime_config.ocr_format == "public_json":
                self.ocr_retriever.set_video_ids(video_ids)
            visual_encoder = SiglipEncoder(device="cpu")
            visual_retriever = SiglipRetriever(video_groups=self.video_groups, nprobe=self.profile.nprobe)
            bm25_retriever = BM25Retriever(caption_retriever.caption_data, tokenizer_mode=self.profile.tokenizer_mode)
            object_lookup = ObjectMetadataLookup(
                mapping_dir=MAPPING_DIR,
                objects_dir=OBJECTS_DIR,
            )
            vlm_reranker = None
            if self.vlm_enabled:
                vlm_reranker = LazyVLMReranker()

            self.visual_encoder = visual_encoder
            self.visual_retriever = visual_retriever
            self.caption_retriever = caption_retriever
            self.bm25_retriever = bm25_retriever
            self.object_lookup = object_lookup
            self.vlm_reranker = vlm_reranker
            self.state = "ready"
        except Exception as exc:
            self.state = "failed"
            self.last_error = str(exc)
            raise

    def similar(self, video_id, frame_id):
        """Image-to-image: the chosen frame's own stored visual vector as the query."""
        if not VIDEO_ID_PATTERN.fullmatch(video_id) or video_id.split("_")[0] not in self.video_groups:
            raise ValueError("Video nằm ngoài phạm vi tìm kiếm")
        started_at = perf_counter()
        vector = frame_vector(video_id, frame_id)
        with self._operation_lock:
            self._load()
            results = self.visual_retriever.search(vector, top_k=SIMILAR_RESULT_LIMIT)
            for row in results:
                row["final_score"] = row["visual_score"] = row["score"]
                metadata = self.caption_retriever.get_caption(row["video_id"], row["frame_id"]) or {}
                for field in ("retrieval_text", "caption", "keyframe_n", "image_path"):
                    if row.get(field) is None and field in metadata:
                        row[field] = metadata[field]
            resolver = self.image_source.reference if self.image_source is not None else None
            serialized = serialize_search_results(results, self.object_lookup, image_resolver=resolver)
        return {"input_type": "similar", "source": {"video_id": video_id, "frame_id": frame_id},
                "raw_query": f"Tương tự {video_id} · frame {frame_id}", "query_variants": [],
                "elapsed_seconds": round(perf_counter() - started_at, 2), "vlm_enabled": False,
                "result_limit": SIMILAR_RESULT_LIMIT, "temporal_results": [], "results": serialized}

    def warmup(self):
        """Pre-load runtime/encoders under _operation_lock and pre-create the planner."""
        try:
            with self._operation_lock:
                self._load()
                try:
                    self.visual_encoder.encode_text("warmup")
                    self.caption_retriever.encode_query("warmup")
                except Exception as exc:
                    logger.warning("Background warm-up dummy encode failed: %s", exc)
        except Exception as exc:
            logger.warning("Background warm-up runtime load failed: %s", exc)
        try:
            query_api = load_query_api_config()
            if query_api.configured:
                from kis.structure_query import create_query_structurer
                with self._planner_lock:
                    if self.query_structurer is None:
                        self.query_structurer = create_query_structurer(query_api)
        except Exception as exc:
            logger.warning("Background warm-up planner init failed: %s", exc)

    def start_warmup(self):
        if not _warmup_enabled():
            return None
        thread = Thread(target=self.warmup, name="kis-warmup", daemon=True)
        thread.start()
        return thread

    def _validate_text_request(self, ocr_text=None, ocr_region=None):
        if ocr_text is not None and (not isinstance(ocr_text, str) or not ocr_text.strip() or len(ocr_text) > 256):
            raise ValueError("ocr_text must be nonempty and <=256 characters")
        ocr_config = self.runtime_config.ocr if ocr_region is None else replace(self.runtime_config.ocr, region=ocr_region)
        if self.runtime_config.ocr_format == "public_json" and ocr_config.mode != "off":
            self.ocr_retriever.validate_config(ocr_config)
        return ocr_config

    def _plan_text_query(self, raw_query, llm=None, ocr_text=None):
        from kis.structure_query import create_query_structurer

        query_api = load_query_api_config(overrides=llm)
        transient = llm is not None
        query_structurer = None
        if not transient:
            with self._planner_lock:
                query_structurer = self.query_structurer
        if query_structurer is not None:
            query_api = getattr(query_structurer, "config", query_api)

        def primary_plan():
            nonlocal query_structurer
            if query_structurer is None:
                if transient:
                    query_structurer = create_query_structurer(query_api)
                else:
                    with self._planner_lock:
                        if self.query_structurer is None:
                            self.query_structurer = create_query_structurer(query_api)
                        query_structurer = self.query_structurer
            return create_structured_query(raw_query, output_path=None, generator=query_structurer)

        try:
            planner_started = perf_counter()
            structured_query, used_api, planner_info = plan_query(
                raw_query, query_api, primary_plan, allow_fallback=not transient)
            query_api = used_api
            self.last_query_planner = planner_info
            planner_seconds = perf_counter() - planner_started
            if ocr_text is not None:
                structured_query["ocr_text"] = ocr_text.strip()
                structured_query["needs_ocr"] = True
            return structured_query, query_api, planner_info, planner_seconds
        finally:
            if transient and hasattr(query_structurer, "close"):
                query_structurer.close()

    def search(self, raw_query, llm=None, temporal=None, ocr_text=None, ocr_region=None):
        started_at = perf_counter()
        self._validate_text_request(ocr_text, ocr_region)
        precomputed_plan = self._plan_text_query(raw_query, llm=llm, ocr_text=ocr_text)
        with self._operation_lock:
            results, structured_query, diagnostics, query_api = self._retrieve_text(
                raw_query, llm, temporal, ocr_text, ocr_region, precomputed_plan=precomputed_plan)
            resolver = self.image_source.reference if self.image_source is not None else None
            serialized = serialize_search_results(results, self.object_lookup, image_resolver=resolver)
            require_frame_count(serialized, WEB_RESULT_LIMIT)
            temporal_results = serialize_search_results(
                diagnostics.get("temporal_results", []), self.object_lookup, image_resolver=resolver)

        return {
            "input_type": "text",
            "query_id": structured_query["query_id"],
            "raw_query": structured_query["raw_query"],
            "query_variants": structured_query["query_variants"],
            "elapsed_seconds": round(perf_counter() - started_at, 2),
            "vlm_enabled": self.vlm_enabled,
            "result_limit": WEB_RESULT_LIMIT,
            "llm_scoring_limit": WEB_LLM_LIMIT,
            "llm_scored_count": sum(item["vlm_status"] == "reranked" and item["vlm_score"] is not None for item in serialized),
            "retrieval_profile": self.profile.name,
            "caption_artifact_root": str(self.caption_artifact_root),
            "video_groups": list(self.video_groups),
            "caption_backend": "internvl_dense_v3",
            "query_api": {"provider": query_api.provider, "protocol": query_api.protocol, "model": query_api.model},
            "query_planner": diagnostics.get("query_planner"),
            "stage_seconds": diagnostics.get("stage_seconds", {}),
            "vlm_batch": diagnostics.get("vlm_batch", {}),
            "temporal": diagnostics.get("temporal", {}),
            "temporal_results": temporal_results,
            "result_pool": diagnostics.get("result_pool", {"status": "complete", "target": WEB_RESULT_LIMIT}),
            "text_reranker": diagnostics.get("text_reranker", {}),
            "ocr": diagnostics.get("ocr", {}),
            "fusion_method": self.profile.policy.cross_fusion,
            "results": serialized,
        }

    def _retrieve_text(self, raw_query, llm=None, temporal=None, ocr_text=None, ocr_region=None,
                       *, rerank_top_k=None, precomputed_plan=None):
        """Shared text pipeline. Caller holds _operation_lock; hybrid defers VLM."""
        ocr_config = self._validate_text_request(ocr_text, ocr_region)
        load_started = perf_counter()
        self._load()
        load_seconds = perf_counter() - load_started
        if precomputed_plan is None:
            structured_query, query_api, planner_info, planner_seconds = self._plan_text_query(
                raw_query, llm=llm, ocr_text=ocr_text)
        else:
            if len(precomputed_plan) == 4:
                structured_query, query_api, planner_info, planner_seconds = precomputed_plan
            else:
                structured_query, query_api, planner_info = precomputed_plan
                planner_seconds = (
                    float(planner_info.get("primary_seconds", 0.0))
                    + float(planner_info.get("fallback_seconds", 0.0))
                ) if isinstance(planner_info, dict) else 0.0
            if ocr_text is not None:
                structured_query["ocr_text"] = ocr_text.strip()
                structured_query["needs_ocr"] = True
        diagnostics = {}
        results = solve_kis(
            structured_query=structured_query,
            visual_retriever=self.visual_retriever,
            visual_encoder=self.visual_encoder,
            text_bm25_retriever=self.bm25_retriever,
            text_semantic_retriever=self.caption_retriever,
            object_lookup=self.object_lookup,
            vlm_reranker=self.vlm_reranker if rerank_top_k != 0 else None,
            retrieval_top_k=WEB_RESULT_LIMIT,
            rerank_top_k=(min(WEB_LLM_LIMIT, self.profile.rerank_top_k)
                          if rerank_top_k is None else rerank_top_k),
            result_top_k=WEB_RESULT_LIMIT,
            temporal_as_auxiliary=True,
            require_full_results=True,
            vlm_weight=0.5,
            policy=self.profile.policy,
            diagnostics=diagnostics,
            image_source=self.image_source,
            text_reranker_config=self.runtime_config.text_reranker,
            text_reranker=self.text_reranker,
            ocr_config=ocr_config,
            ocr_retriever=self.ocr_retriever,
            temporal_config=(self.runtime_config.temporal if temporal is None
                             else replace(self.runtime_config.temporal, enabled=temporal)),
        )
        diagnostics.setdefault("stage_seconds", {}).update(
            runtime_load=load_seconds, query_planning=planner_seconds)
        diagnostics["query_planner"] = planner_info
        return results, structured_query, diagnostics, query_api

    def _media_vector(self, data, kind):
        """Pooled query vector and metadata; a repeated upload skips decoding. Caller holds _operation_lock."""
        key = (kind, hashlib.sha256(data).hexdigest())
        stages = {"decode": 0.0, "runtime_load": 0.0, "encode": 0.0}
        cached = self._media_vector_cache.get(key)
        if cached is None:
            started = perf_counter()
            with (decode_image_query if kind == "image" else decode_video_query)(data) as query:
                stages["decode"] = perf_counter() - started
                started = perf_counter()
                try:
                    self._load()
                except Exception as exc:
                    logger.exception("Cannot initialize media search runtime")
                    raise RuntimeError("Search unavailable; check Docker/Milvus, caption artifacts and model cache") from exc
                stages["runtime_load"] = perf_counter() - started
                started = perf_counter()
                cached = (pool_images(query.images, self.visual_encoder), dict(query.metadata))
                stages["encode"] = perf_counter() - started
            self._media_vector_cache[key] = cached
            while len(self._media_vector_cache) > MEDIA_VECTOR_CACHE_SIZE:
                self._media_vector_cache.popitem(last=False)
        self._media_vector_cache.move_to_end(key)
        return cached[0], cached[1], stages

    def search_media(self, data, kind, text=""):
        """Search by an image or a video, optionally fused with the full text pipeline."""
        if kind not in {"image", "video"}:
            raise ValueError("Media kind must be image or video")
        if not isinstance(data, bytes) or not data:
            raise ValueError(f"Choose a nonempty {kind} file")
        if not isinstance(text, str) or len(text) > MAX_MEDIA_TEXT_CHARS:
            raise ValueError(f"Text must not exceed {MAX_MEDIA_TEXT_CHARS} characters")
        text = text.strip()
        started_at = perf_counter()
        structured_query, diagnostics, query_api = None, {}, None
        media_pool = {}
        with self._operation_lock:
            vector, media, stages = self._media_vector(data, kind)
            started = perf_counter()
            results = retrieve_media_query(vector, self.visual_retriever, self.caption_retriever,
                                           top_k=WEB_RESULT_LIMIT, pool_diagnostics=media_pool)
            stages["visual"] = perf_counter() - started
            if text:
                started = perf_counter()
                text_results, structured_query, diagnostics, query_api = self._retrieve_text(text, rerank_top_k=0)
                stages["text_pipeline"] = perf_counter() - started
                results = fuse_text_media_results(text_results, results, top_k=WEB_RESULT_LIMIT)
                started = perf_counter()
                if self.vlm_enabled and self.vlm_reranker is not None:
                    results = rerank_candidates_with_vlm(results, text, self.vlm_reranker,
                        self.object_lookup, top_k=WEB_LLM_LIMIT, image_source=self.image_source)
                else:
                    for candidate in results:
                        candidate["vlm_status"] = "disabled"
                stages["vlm"] = perf_counter() - started
            resolver = self.image_source.reference if self.image_source is not None else None
            serialized = serialize_search_results(results, self.object_lookup, image_resolver=resolver)
            require_frame_count(serialized, WEB_RESULT_LIMIT)
            temporal_results = serialize_search_results(
                diagnostics.get("temporal_results", []), self.object_lookup, image_resolver=resolver)
        not_applicable = {"status": "not_applicable", "reason": "media_query"}
        return {
            "input_type": kind,
            "query_id": "m_" + hashlib.sha256(data + b"\0" + text.encode()).hexdigest()[:12],
            "raw_query": text,
            "query_variants": structured_query["query_variants"] if structured_query else [],
            "media": media,
            "elapsed_seconds": round(perf_counter() - started_at, 2),
            "vlm_enabled": bool(text and self.vlm_enabled),
            "result_limit": WEB_RESULT_LIMIT,
            "llm_scoring_limit": WEB_LLM_LIMIT if text else 0,
            "llm_scored_count": sum(item["vlm_status"] == "reranked" and item["vlm_score"] is not None for item in serialized),
            "retrieval_profile": self.profile.name if text else "visual",
            "video_groups": list(self.video_groups),
            "query_api": ({"provider": query_api.provider, "protocol": query_api.protocol, "model": query_api.model}
                          if query_api else None),
            "query_planner": diagnostics.get("query_planner"),
            "fusion_method": "text_media_weighted_rrf" if text else "visual_mean_pool",
            "text_weight": TEXT_WEIGHT if text else 0.0,
            "stage_seconds": stages,
            "text_stage_seconds": diagnostics.get("stage_seconds", {}),
            "vlm_batch": self._vlm_batch_stats() if text else {},
            "temporal": diagnostics.get("temporal", not_applicable),
            "temporal_results": temporal_results,
            "result_pool": {"media": media_pool, "text": diagnostics.get("result_pool")},
            "ocr": diagnostics.get("ocr", not_applicable),
            "text_reranker": diagnostics.get("text_reranker", not_applicable),
            "results": serialized,
        }


@asynccontextmanager
async def _lifespan(_app):
    service.start_warmup()
    yield


service = SearchService()
app = FastAPI(title="KIS Framefinder", version="1.0.0", lifespan=_lifespan)
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
def api_status():
    return service.status()


@app.get("/api/query-providers")
def api_query_providers():
    return {"providers": [{"provider": name, "protocol": values[0], "base_url": values[1],
                            "api_key_env": values[2]} for name, values in PROVIDER_PRESETS.items()]}


@app.post("/api/search")
async def api_search(request: SearchRequest):
    try:
        if request.ocr_text is not None or request.ocr_region is not None:
            return await run_in_threadpool(service.search, request.query,
                request.llm.overrides() if request.llm is not None else None,
                request.temporal, request.ocr_text, request.ocr_region)
        if request.temporal is not None:
            return await run_in_threadpool(service.search, request.query,
                                          request.llm.overrides() if request.llm is not None else None,
                                          request.temporal)
        if request.llm is None:
            return await run_in_threadpool(service.search, request.query)
        return await run_in_threadpool(service.search, request.query, request.llm.overrides())
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {exc}",
        ) from exc


class SimilarRequest(BaseModel):
    video_id: str = Field(pattern=r"^L\d+_V\d+$", max_length=32)
    frame_id: int = Field(strict=True, ge=0)


@app.post("/api/similar")
async def api_similar(request: SimilarRequest):
    try:
        return await run_in_threadpool(service.similar, request.video_id, request.frame_id)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def _read_upload(request, kind, mime_types, max_bytes):
    """Raw binary upload: no multipart dependency or persistent upload directory."""
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type not in mime_types:
        raise HTTPException(status_code=415, detail=f"Send raw {kind} bytes with a supported {kind} Content-Type")
    too_large = HTTPException(status_code=413, detail=f"The {kind} file must not exceed {max_bytes // (1024 * 1024)} MiB")
    content_length = request.headers.get("content-length")
    if content_length is not None:
        if not content_length.isascii() or not content_length.isdigit():
            raise HTTPException(status_code=400, detail="Invalid Content-Length")
        if int(content_length) > max_bytes:
            raise too_large
    upload = bytearray()
    async for chunk in request.stream():
        if len(upload) + len(chunk) > max_bytes:
            raise too_large
        upload.extend(chunk)
    if not upload:
        raise HTTPException(status_code=422, detail=f"Choose a nonempty {kind} file")
    return bytes(upload)


async def _search_media(request, kind, text, mime_types, max_bytes):
    data = await _read_upload(request, kind, mime_types, max_bytes)
    try:
        return await run_in_threadpool(service.search_media, data, kind, text)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("%s search failed", kind)
        raise HTTPException(status_code=500, detail=f"The {kind} search failed; check server logs") from exc


def _binary_body(*mime_types):
    schema = {"schema": {"type": "string", "format": "binary"}}
    return {"requestBody": {"required": True, "content": {mime: schema for mime in mime_types}}}


@app.post("/api/search/image", openapi_extra=_binary_body("image/jpeg", "image/png", "image/webp"))
async def api_search_image(request: Request, text: str = Query(default="", max_length=MAX_MEDIA_TEXT_CHARS)):
    return await _search_media(request, "image", text, IMAGE_MIME_TYPES, MAX_IMAGE_BYTES)


@app.post("/api/search/video", openapi_extra=_binary_body("video/mp4", "application/octet-stream"))
async def api_search_video(request: Request, text: str = Query(default="", max_length=MAX_MEDIA_TEXT_CHARS)):
    return await _search_media(request, "video", text, VIDEO_MIME_TYPES, MAX_VIDEO_BYTES)


@app.get("/api/images/{video_id}/{image_number}", include_in_schema=False)
def api_image(video_id: str, image_number: int):
    # Keyframes never change: let the browser keep them.
    headers = {"Cache-Control": "private, max-age=86400, immutable"}
    if (not VIDEO_ID_PATTERN.fullmatch(video_id) or video_id.split("_")[0] not in service.video_groups
            or image_number < 0 or image_number not in mapped_keyframes(video_id)):
        raise HTTPException(status_code=404, detail="Image not found")
    if service.image_source is not None:
        try:
            data, mime = service.image_source.read(video_id, image_number)
            return Response(content=data, media_type=mime, headers=headers)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Image not found") from exc
        except (OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="Cannot read image source; check connection and access") from exc
    image_path = find_keyframe_image(video_id, image_number)
    if image_path is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(
        image_path,
        headers=headers,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("kis.web_app:app", host="127.0.0.1", port=8000, workers=1)
