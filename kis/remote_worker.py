"""Loopback-only, authenticated school worker client. No provider/DRES secrets.

Errors are explicit: a lost tunnel never silently switches corpus or image source.
"""

from contextlib import contextmanager
import http.client
from io import BytesIO
import json
import math
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
import zlib

from kis.paths import KIS_ROOT, VIDEO_ID_PATTERN
from kis.result_pool import WEB_RESULT_LIMIT


def worker_settings(environ=None, path=None):
    env = os.environ if environ is None else environ
    path = Path(path) if path else KIS_ROOT / "config/worker.local.json"
    settings = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    url = env.get("KIS_WORKER_URL", settings.get("url", ""))
    token = env.get("KIS_WORKER_TOKEN", settings.get("token", ""))
    return {"url": url, "token": token} if url else None


def runtime_signature(config):
    result = {"video_groups": list(config.video_groups), "retrieval_profile": config.retrieval_profile,
            "temporal": config.temporal.public(), "ocr": config.ocr.public(),
             "text_reranker": config.text_reranker.public(), "ocr_format": config.ocr_format}
    if config.ocr_format == "school_snapshot":
        result["ocr_manifest_sha256"] = config.ocr_manifest_sha256
    return result


class RemoteWorker:
    source_name = "school_worker"
    MAX_RESPONSE = 24 * 1024 * 1024

    def __init__(self, url, token, groups, timeout=180):
        parts = urlsplit(url)
        if (parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "localhost", "::1"}
                or parts.username or parts.password or parts.path not in {"", "/"}
                or parts.query or parts.fragment or not parts.port):
            raise ValueError("Worker URL must be an explicit loopback HTTP port behind SSH")
        if not isinstance(token, str) or len(token) < 32 or any(c in token for c in "\r\n"):
            raise ValueError("Worker requires a private authentication token")
        self.url, self._token, self.groups = url.rstrip("/"), token, tuple(groups)
        self.timeout = timeout
        self.info = None
        self.captions = {}
        self._state = threading.local()

    @property
    def transport_failed(self):
        # Per thread: an image fetch failing in another request must not fail this search.
        return getattr(self._state, "failed", False)

    @transport_failed.setter
    def transport_failed(self, value):
        self._state.failed = value

    def _open_connection(self, host, port, timeout):
        return http.client.HTTPConnection(host, port, timeout=timeout)

    def _close_connection(self):
        conn = getattr(self._state, "conn", None)
        self._state.conn = None
        self._state.conn_target = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def close(self):
        self._close_connection()

    def _get_connection(self):
        parts = urlsplit(self.url)
        target = (parts.hostname, parts.port)
        conn = getattr(self._state, "conn", None)
        reused = False
        if conn is not None:
            if getattr(self._state, "conn_target", None) != target or conn.sock is None:
                self._close_connection()
                conn = None
            else:
                reused = True
        if conn is None:
            conn = self._open_connection(target[0], target[1], self.timeout)
            self._state.conn = conn
            self._state.conn_target = target
        else:
            conn.timeout = self.timeout
            if conn.sock is not None:
                conn.sock.settimeout(self.timeout)
        return conn, reused

    def _read_body(self, response, *, expect_gzip=False):
        encoding = (response.getheader("Content-Encoding") or "").strip().lower()
        if encoding in ("", "identity"):
            body = response.read(self.MAX_RESPONSE + 1)
            if len(body) > self.MAX_RESPONSE:
                self._close_connection()
                raise RuntimeError("School worker response exceeds the bounded payload")
            return body
        if encoding != "gzip" or not expect_gzip:
            self._close_connection()
            raise RuntimeError("Invalid school worker response type")
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        limit = self.MAX_RESPONSE
        raw_limit = limit + 65536
        chunks = []
        total = 0
        raw_total = 0
        try:
            while True:
                remaining = limit + 1 - total
                if remaining <= 0:
                    self._close_connection()
                    raise RuntimeError("School worker response exceeds the bounded payload")
                if decompressor.unconsumed_tail:
                    piece = decompressor.decompress(decompressor.unconsumed_tail, remaining)
                else:
                    raw = response.read(65536)
                    if not raw:
                        break
                    raw_total += len(raw)
                    if raw_total > raw_limit:
                        self._close_connection()
                        raise RuntimeError("School worker response exceeds the bounded payload")
                    piece = decompressor.decompress(raw, remaining)
                if piece:
                    total += len(piece)
                    if total > limit:
                        self._close_connection()
                        raise RuntimeError("School worker response exceeds the bounded payload")
                    chunks.append(piece)
            tail = decompressor.flush()
            if tail:
                total += len(tail)
                if total > limit:
                    self._close_connection()
                    raise RuntimeError("School worker response exceeds the bounded payload")
                chunks.append(tail)
            if not decompressor.eof:
                raise zlib.error("Truncated gzip stream")
        except zlib.error:
            self._close_connection()
            self.transport_failed = True
            raise RuntimeError("School worker unavailable; check VPN, SSH tunnel and worker") from None
        return b"".join(chunks)

    def request(self, route, payload=None, *, image=False):
        data = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
        method = "POST" if data is not None else "GET"
        headers = {
            "Authorization": "Bearer " + self._token,
            "Content-Type": "application/json",
        }
        if not image:
            headers["Accept-Encoding"] = "gzip"
        for attempt in range(2):
            reused = False
            try:
                conn, reused = self._get_connection()
                conn.request(method, route, body=data, headers=headers)
                response = conn.getresponse()
                status = response.status
                mime = response.headers.get_content_type()
                if not 200 <= status < 300:
                    self._close_connection()
                    body = None
                    break
                body = self._read_body(response, expect_gzip=not image)
                if response.will_close:
                    self._close_connection()
                break
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                self._close_connection()
                if reused and attempt == 0:
                    continue
                self.transport_failed = True
                raise RuntimeError("School worker unavailable; check VPN, SSH tunnel and worker") from None
            except (http.client.HTTPException, OSError, TimeoutError):
                self._close_connection()
                self.transport_failed = True
                raise RuntimeError("School worker unavailable; check VPN, SSH tunnel and worker") from None
        if not 200 <= status < 300:
            if image and status == 404:
                raise FileNotFoundError("Image absent from school dataset")
            self.transport_failed = True
            raise RuntimeError(f"School worker rejected request (HTTP {status}); no fallback applied")
        if image:
            if mime not in {"image/jpeg", "image/png"} or not body:
                raise RuntimeError("Invalid school image response")
            return body, mime
        if mime != "application/json":
            raise RuntimeError("Invalid school worker response type")
        return json.loads(body)

    def connect(self, config, models):
        info = self.request("/status")
        if (info.get("protocol") != 1 or info.get("state") != "ready"
                or info.get("result_limit") != WEB_RESULT_LIMIT
                or info.get("runtime") != runtime_signature(config) or info.get("models") != models):
            raise RuntimeError("School worker scope/config/model mismatch")
        self.info = info
        return info

    def validate_candidates(self, values, *, complete=False):
        if not isinstance(values, list) or len(values) > 20000:
            raise RuntimeError("Invalid school candidate pool")
        seen = set()
        for row in values:
            vid, frame, number = row.get("video_id"), row.get("frame_id"), row.get("keyframe_n")
            if (not isinstance(vid, str) or not VIDEO_ID_PATTERN.fullmatch(vid)
                    or vid.split("_")[0] not in self.groups or type(frame) is not int or frame < 0
                    or type(number) is not int or number < 1
                    or not math.isfinite(float(row.get("score", float("nan"))))):
                raise RuntimeError("Invalid/out-of-scope school candidate")
            key = (vid, frame)
            if key in seen:
                raise RuntimeError("Duplicate school candidate identity")
            seen.add(key)
            if len(self.captions) >= 8192:
                self.captions.pop(next(iter(self.captions)))
            self.captions[key] = row
        if complete and len(values) < WEB_RESULT_LIMIT:
            raise RuntimeError(f"School worker returned fewer than {WEB_RESULT_LIMIT} distinct frames")
        return values

    def retrieve(self, structured, *, temporal=None, ocr_region=None, limit=None):
        self.transport_failed = False
        payload = {"structured_query": structured, "temporal": temporal, "ocr_region": ocr_region}
        if limit is not None:
            payload["limit"] = limit  # older workers ignore it and return the full pool
        result = self.request("/retrieve", payload)
        result["candidates"] = self.validate_candidates(result["candidates"], complete=True)
        return result

    def attach_ocr(self, candidates):
        # Send identities only: never ship captions, hints or query pixels back.
        identities = [{k: row[k] for k in ("video_id", "frame_id", "keyframe_n")} for row in candidates]
        reply = self.request("/ocr-evidence", {"candidates": identities})
        evidence = reply.get("candidates")
        pin = (self.info or {}).get("runtime", {}).get("ocr_manifest_sha256")
        if not isinstance(evidence, list) or len(evidence) != len(candidates):
            raise RuntimeError("Invalid OCR evidence reply count")
        for expected, row in zip(identities, evidence):
            ocr = row.get("ocr", {})
            if (any(row.get(k) != v for k, v in expected.items()) or ocr.get("source_format") != "public_json"
                    or ocr.get("verified") is not False or ocr.get("status") not in {"ok", "empty", "error", "missing"}
                    or not isinstance(ocr.get("text"), str) or len(ocr["text"]) > 65536
                    or ocr.get("build_id") != pin or any(ocr.get(k) is not None for k in ("engine", "confidence", "image_sha256"))):
                raise RuntimeError("Invalid/unpinned OCR evidence reply")
        for candidate, row in zip(candidates, evidence):
            candidate["ocr"] = row["ocr"]
        return reply.get("status", {})

    def reference(self, candidate, lookup=None):
        vid, number = candidate.get("video_id"), candidate.get("keyframe_n")
        if not isinstance(vid, str) or not VIDEO_ID_PATTERN.fullmatch(vid) or vid.split("_")[0] not in self.groups:
            raise ValueError("Image outside school worker scope")
        if number is None:
            cached = self.captions.get((vid, candidate.get("frame_id")), {})
            number = cached.get("keyframe_n")
        if number is None:
            return None
        if type(number) is not int or number < 1:
            raise ValueError("Invalid school image number")
        candidate["keyframe_n"] = number
        return Path(f"{number:03d}.jpg")

    def read(self, video_id, number):
        self.reference({"video_id": video_id, "keyframe_n": number})
        return self.request(f"/images/{video_id}/{number}", image=True)

    def read_thumbnail(self, video_id, number):
        self.reference({"video_id": video_id, "keyframe_n": number})
        return self.request(f"/thumbs/{video_id}/{number}", image=True)

    @contextmanager
    def open_candidate(self, candidate, lookup):
        if self.reference(candidate, lookup) is None:
            yield None
            return
        data, _ = self.read(candidate["video_id"], candidate["keyframe_n"])
        with BytesIO(data) as stream:
            yield stream

    def encode_text(self, text):
        import numpy as np
        return np.asarray(self.request("/encode-text", {"text": text})["vector"], dtype=np.float32)

    def _encode_query_images(self, images):
        import base64
        if not 1 <= len(images) <= 6:
            raise ValueError("Video sample budget exceeded")
        encoded = []
        for image in images:
            rgb = image.convert("RGB") if getattr(image, "mode", "RGB") != "RGB" else image
            try:
                with BytesIO() as buffer:
                    # JPEG Q90 cuts upload size ~10-15x over PNG with negligible SigLIP cosine drift.
                    rgb.save(buffer, format="JPEG", quality=90, optimize=True)
                    encoded.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
            finally:
                if rgb is not image:
                    rgb.close()
        return encoded

    def encode_images(self, images):
        import numpy as np
        encoded = self._encode_query_images(images)
        self.transport_failed = False
        return np.asarray(self.request("/encode-images", {"images": encoded})["vectors"], dtype=np.float32)

    def video_search(self, images, top_k=100):
        import numpy as np
        encoded = self._encode_query_images(images)
        self.transport_failed = False
        try:
            result = self.request("/video-search", {"images": encoded, "top_k": top_k})
            return (self.validate_candidates(result["results"]),
                    np.asarray(result["vector"], dtype=np.float32))
        except RuntimeError as exc:
            # Backward-compatible fallback for older school workers without /video-search.
            if "HTTP 404" not in str(exc):
                raise
            self.transport_failed = False
            vectors = np.asarray(self.request("/encode-images", {"images": encoded})["vectors"], dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            pooled = (vectors / norms).mean(axis=0)
            combined = (pooled / np.linalg.norm(pooled)).astype(np.float32, copy=False)
            return self.search(combined, top_k=top_k), combined

    def search(self, vector, top_k=100):
        result = self.request("/visual-search", {"vector": vector.tolist(), "top_k": top_k})
        return self.validate_candidates(result["results"])

    def similar(self, video_id, frame_id, top_k):
        result = self.request("/similar", {"video_id": video_id, "frame_id": frame_id, "top_k": top_k})
        return self.validate_candidates(result["results"])

    def get_caption(self, video_id, frame_id):
        return self.captions.get((video_id, int(frame_id)))

    def get_keyframe_n(self, video_id, frame_id):
        row = self.get_caption(video_id, frame_id)
        return row.get("keyframe_n") if row else None

    @property
    def index(self):
        return SimpleNamespace(ntotal=self.info["caption_vectors"] if self.info else 0)

    @property
    def caption_data(self):
        return []  # Status uses the explicit remote handshake; no local corpus load.
