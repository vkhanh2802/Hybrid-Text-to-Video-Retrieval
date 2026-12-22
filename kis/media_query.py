"""Bounded image and video queries in the SigLIP image embedding space."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from kis.config import VISUAL_CONFIG
from kis.result_pool import complete_frame_pool


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MIN_VIDEO_SECONDS = 0.1
MAX_VIDEO_SECONDS = 60.0
MAX_VIDEO_BYTES = 24 * 1024 * 1024
SAMPLE_FPS = 2
MAX_SAMPLE_FRAMES = 6
FAST_SEEK_MIN_SECONDS = 6.0
SAMPLE_SIZE = 256
MAX_FRAME_PIXELS = 3840 * 2160
MAX_VIDEO_FPS = 120
DECODE_TIMEOUT_SECONDS = 20
DURATION_TOLERANCE = 0.001
TEXT_WEIGHT = 0.7
IMAGE_MIME_TYPES = frozenset({"application/octet-stream", "image/jpeg", "image/png", "image/webp"})
VIDEO_MIME_TYPES = frozenset({
    "application/octet-stream", "video/mp4", "video/quicktime", "video/webm",
    "video/x-matroska", "video/x-msvideo", "video/avi", "video/x-m4v", "video/3gpp",
})
# Do not let an uploaded playlist fetch URLs or arbitrary demuxers open resources.
INPUT_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi"


def fuse_text_media_results(text_results, media_results, *, top_k=100, text_weight=TEXT_WEIGHT, k=60):
    """Weighted rank fusion: text pipeline and image similarity scores have different scales."""
    if (top_k <= 0 or k < 1 or not math.isfinite(text_weight) or not 0 <= text_weight <= 1):
        raise ValueError("Invalid text/media fusion settings")
    candidates = {}
    for channel, results, weight in (("text", text_results, text_weight),
                                     ("media", media_results, 1 - text_weight)):
        seen = set()
        for item in results:
            key = (item["video_id"], int(item["frame_id"]))
            if key in seen:
                continue
            seen.add(key)
            rank = len(seen)
            raw_score = float(item.get("final_score", item["score"]))
            if not math.isfinite(raw_score):
                raise ValueError("Text/media fusion received a non-finite score")
            if weight == 0:
                continue
            if key not in candidates:
                candidate = deepcopy(item)
                # Neither branch may carry stale VLM or pre-hybrid ranking scores.
                for field in ("vlm_raw_score", "vlm_error", "text_ranking_score", "norm_score", "raw_score"):
                    candidate.pop(field, None)
                candidate.update(score=0.0, final_score=0.0, fusion_score=0.0,
                                 vlm_status="unscored", evidence={})
                candidates[key] = candidate
            candidate = candidates[key]
            contribution = weight * (k + 1) / (k + rank)
            candidate["fusion_score"] += contribution
            candidate["evidence"]["text_pipeline" if channel == "text" else "media"] = {
                "rank": rank, "raw_score": raw_score, "weight": weight,
                "rrf_contribution": contribution, "evidence": deepcopy(item.get("evidence", {}))}
    for item in candidates.values():
        item["score"] = item["final_score"] = item["fusion_score"]
        item["evidence"]["text_fusion"] = {
            "mode": "weighted_rrf", "text_weight": text_weight,
            "media_weight": 1 - text_weight, "k": k}
    return sorted(candidates.values(), key=lambda item: item["score"], reverse=True)[:top_k]


def media_query_status():
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    return {
        "image": {"available": True, "max_bytes": MAX_IMAGE_BYTES},
        "video": {"available": not missing, "missing_dependencies": missing,
                  "min_seconds": MIN_VIDEO_SECONDS, "max_seconds": MAX_VIDEO_SECONDS,
                  "max_bytes": MAX_VIDEO_BYTES, "max_sample_frames": MAX_SAMPLE_FRAMES},
        "text_weight": TEXT_WEIGHT,
    }


def _run_media_tool(command):
    try:
        result = subprocess.run(command, capture_output=True, timeout=DECODE_TIMEOUT_SECONDS,
                                check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise ValueError("Video processing timed out; check clip size and FFmpeg runtime") from None
    except OSError:
        raise RuntimeError("Cannot start FFmpeg/ffprobe; check the server installation") from None
    if result.returncode != 0:
        # Decoder stderr may contain local paths or untrusted file metadata.
        raise ValueError("Cannot decode this video; use a valid MP4, MOV, WebM, MKV or AVI clip")
    return result.stdout


def _video_metadata(payload):
    try:
        info = json.loads(payload)
        stream = info["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
        raw_duration = stream.get("duration")
        if raw_duration in (None, "N/A"):
            raw_duration = info.get("format", {}).get("duration")
        duration = float(raw_duration)
        numerator, denominator = str(stream["avg_frame_rate"]).split("/")
        fps = float(numerator) / float(denominator)
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
        raise ValueError("Cannot determine the video's duration, frame rate or dimensions") from None
    if not math.isfinite(duration) or not (
            MIN_VIDEO_SECONDS - DURATION_TOLERANCE <= duration <= MAX_VIDEO_SECONDS + DURATION_TOLERANCE):
        raise ValueError(f"Video duration must be between {MIN_VIDEO_SECONDS:g} and {MAX_VIDEO_SECONDS:g} seconds")
    if width <= 0 or height <= 0 or width * height > MAX_FRAME_PIXELS:
        raise ValueError("Video resolution must not exceed 3840 x 2160 pixels (or portrait equivalent)")
    if not math.isfinite(fps) or not 0 < fps <= MAX_VIDEO_FPS:
        raise ValueError("Video frame rate must be greater than 0 and at most 120 FPS")
    return {"duration_seconds": duration, "width": width, "height": height, "fps": fps}


@dataclass
class DecodedMediaQuery:
    images: list
    metadata: dict


@contextmanager
def decode_image_query(data):
    """Validate an uploaded image in memory; close it after inference."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValueError("Choose a nonempty image file")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image file must not exceed {MAX_IMAGE_BYTES // (1024 * 1024)} MiB")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as source:
            # The header gives the size, so an oversized image is refused before decoding.
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError(f"Image must not exceed {MAX_IMAGE_PIXELS // 1_000_000} megapixels")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
        raise ValueError("Cannot decode this image; use a valid JPEG, PNG or WebP file") from None
    try:
        yield DecodedMediaQuery([image], {"width": image.width, "height": image.height, "sampled_frames": 1})
    finally:
        image.close()


@contextmanager
def decode_video_query(data):
    """Delete the temporary upload before inference and always close decoded images."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValueError("Choose a nonempty video file")
    if len(data) > MAX_VIDEO_BYTES:
        raise ValueError(f"Video file must not exceed {MAX_VIDEO_BYTES // (1024 * 1024)} MiB")
    if not media_query_status()["video"]["available"]:
        raise RuntimeError("Video input requires FFmpeg and ffprobe on the server PATH")
    images = []
    try:
        with tempfile.TemporaryDirectory(prefix="kis-video-query-") as directory:
            # Never use a client filename/path, URL, or an artifact directory.
            path = Path(directory) / "query.video"
            path.write_bytes(data)
            input_options = ["-protocol_whitelist", "file,pipe", "-format_whitelist", INPUT_FORMATS]
            probe = _run_media_tool([
                shutil.which("ffprobe"), "-v", "error", *input_options,
                "-select_streams", "v:0", "-show_entries",
                "stream=width,height,duration,avg_frame_rate:format=duration", "-of", "json", str(path),
            ])
            metadata = _video_metadata(probe)
            sample_fps = min(SAMPLE_FPS, MAX_SAMPLE_FRAMES / metadata["duration_seconds"])
            frame_bytes = SAMPLE_SIZE * SAMPLE_SIZE * 3
            ffmpeg_bin = shutil.which("ffmpeg")
            scale_crop = (
                f"scale={SAMPLE_SIZE}:{SAMPLE_SIZE}:force_original_aspect_ratio=increase,"
                f"crop={SAMPLE_SIZE}:{SAMPLE_SIZE}"
            )
            raw = None
            if metadata["duration_seconds"] > FAST_SEEK_MIN_SECONDS:
                duration = metadata["duration_seconds"]
                timestamps = [(i + 0.5) * duration / MAX_SAMPLE_FRAMES for i in range(MAX_SAMPLE_FRAMES)]

                def _seek_frame(ts):
                    return _run_media_tool([
                        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin",
                        *input_options, "-threads", "2", "-max_pixels", str(MAX_FRAME_PIXELS),
                        "-ss", f"{ts:.3f}", "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn",
                        "-vf", scale_crop, "-frames:v", "1", "-threads", "2",
                        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
                    ])

                try:
                    with ThreadPoolExecutor(max_workers=MAX_SAMPLE_FRAMES) as pool:
                        chunks = list(pool.map(_seek_frame, timestamps))
                    if len(chunks) == MAX_SAMPLE_FRAMES and all(len(c) == frame_bytes for c in chunks):
                        raw = b"".join(chunks)
                except ValueError:
                    raw = None
            if raw is None:
                raw = _run_media_tool([
                    ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin",
                    *input_options, "-threads", "4", "-max_pixels", str(MAX_FRAME_PIXELS),
                    "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn",
                    "-vf", f"fps={sample_fps},{scale_crop}",
                    # One extra sample detects a falsely short duration; never silently trim.
                    "-frames:v", str(MAX_SAMPLE_FRAMES + 1), "-threads", "4",
                    "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
                ])
        count, remainder = divmod(len(raw), frame_bytes)
        if not count or remainder:
            raise ValueError("Video has no complete decodable frames")
        if count > MAX_SAMPLE_FRAMES:
            raise ValueError("Decoded video exceeds the six-frame sampling budget")
        for offset in range(0, len(raw), frame_bytes):
            images.append(Image.frombytes("RGB", (SAMPLE_SIZE, SAMPLE_SIZE), raw[offset:offset + frame_bytes]))
        del raw
        metadata.update(sampled_frames=count, sample_fps=sample_fps)
        yield DecodedMediaQuery(images, metadata)
    finally:
        for image in images:
            image.close()


def pool_images(images, encoder):
    """Encode the query images and return their L2-normalized mean vector."""
    if not images or len(images) > MAX_SAMPLE_FRAMES:
        raise ValueError("Invalid query image count")
    vectors = np.asarray(encoder.encode_images(images), dtype=np.float32)
    if vectors.shape != (len(images), int(VISUAL_CONFIG["dimension"])) or not np.isfinite(vectors).all():
        raise RuntimeError("Image encoder returned invalid query embeddings")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= np.finfo(np.float32).eps):
        raise RuntimeError("Image encoder returned a zero query embedding")
    pooled = (vectors / norms).mean(axis=0)
    norm = np.linalg.norm(pooled)
    if not np.isfinite(norm) or norm <= np.finfo(np.float32).eps:
        raise RuntimeError("Cannot pool the query image embeddings")
    return (pooled / norm).astype(np.float32, copy=False)


def retrieve_media_query(vector, retriever, caption_retriever, *, top_k=20, pool_diagnostics=None):
    """Return exactly top_k distinct frames nearest to a pooled query vector.

    Captions only supply display metadata; they never become a text query.
    """
    if top_k <= 0:
        raise ValueError("Invalid retrieval limit")
    hits, info = complete_frame_pool(retriever.search(vector, top_k=top_k),
        lambda depth: retriever.search(vector, top_k=depth), target=top_k, initial_k=top_k)
    if pool_diagnostics is not None:
        pool_diagnostics.update(info)
    results, seen = [], set()
    for hit in hits:
        key = (hit["video_id"], int(hit["frame_id"]))
        if key in seen:
            continue
        seen.add(key)
        score = float(hit["score"])
        if not math.isfinite(score):
            raise RuntimeError("Visual retrieval returned a non-finite score")
        candidate = dict(hit, score=score, final_score=score, visual_score=score,
                         vlm_status="skipped_media_query", text_rerank_status="not_applicable",
                         evidence={"visual": {"raw_score": score, "metric": "cosine",
                                              "query_source": "image_mean_pool"}})
        metadata = caption_retriever.get_caption(*key) if caption_retriever is not None else None
        if metadata:
            for field in ("retrieval_text", "caption", "keyframe_n", "image_path", "image_sha256"):
                if field in metadata:
                    candidate[field] = metadata[field]
        results.append(candidate)
    return sorted(results, key=lambda item: item["final_score"], reverse=True)[:top_k]
