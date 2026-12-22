"""Lexical and semantic search over the same versioned caption corpus."""

from collections import OrderedDict
import json
from pathlib import Path
import re
import threading
import unicodedata

try:
    import faiss
except ModuleNotFoundError:  # pragma: no cover - optional in lightweight test envs
    faiss = None
import numpy as np
try:
    from rank_bm25 import BM25Okapi
except ModuleNotFoundError:  # pragma: no cover - optional in lightweight test envs
    BM25Okapi = None
try:
    from sentence_transformers import SentenceTransformer
except ModuleNotFoundError:  # pragma: no cover - optional in lightweight test envs
    SentenceTransformer = None

from kis.caption_schema import validate_caption_manifest
from kis.config import CAPTION_CONFIG
from kis.paths import DATASET_ROOT, MAX_VIDEO_GROUP, resolve_video_artifact, video_group

_QUERY_CACHE_MAXSIZE = 1024
_CACHE_INIT_LOCK = threading.Lock()


def _optional_method(obj, name):
    method = getattr(obj, name, None) if obj is not None else None
    return method if callable(method) else None


def tokenize_caption(text, mode="unicode"):
    text = str(text).lower()
    if mode == "legacy":
        return text.split()
    if mode != "unicode":
        raise ValueError("tokenizer mode must be legacy or unicode")
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text), flags=re.UNICODE)


class BM25Retriever:
    def __init__(self, caption_data, tokenizer_mode="legacy"):
        if BM25Okapi is None:
            raise ModuleNotFoundError("No module named 'rank_bm25'")
        self.caption_data = caption_data
        self.tokenizer_mode = tokenizer_mode
        self.corpus_tokens = [tokenize_caption(item.get("retrieval_text", ""), tokenizer_mode) for item in caption_data]
        self.bm25 = BM25Okapi(self.corpus_tokens)
        # rank_bm25.get_scores walks every document per token in Python; postings touch only matches.
        postings = {}
        for position, frequencies in enumerate(self.bm25.doc_freqs):
            for term, count in frequencies.items():
                postings.setdefault(term, ([], []))
                postings[term][0].append(position)
                postings[term][1].append(count)
        self._postings = {term: (np.asarray(docs, dtype=np.int64), np.asarray(counts, dtype=np.float64))
                          for term, (docs, counts) in postings.items()}
        doc_len = np.asarray(self.bm25.doc_len, dtype=np.float64)
        bm25 = self.bm25
        self._length_norm = bm25.k1 * (1 - bm25.b + bm25.b * doc_len / bm25.avgdl) if len(doc_len) else doc_len

    def scores(self, tokens):
        """Same values as BM25Okapi.get_scores(tokens)."""
        score = np.zeros(self.bm25.corpus_size)
        k1 = self.bm25.k1
        for token in tokens:
            hit = self._postings.get(token)
            if hit is None:
                continue
            docs, counts = hit
            score[docs] += (self.bm25.idf.get(token) or 0) * (counts * (k1 + 1) / (counts + self._length_norm[docs]))
        return score

    def search_bm25(self, query, top_k=100):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        tokens = tokenize_caption(query, self.tokenizer_mode)
        if not tokens:
            return []
        scores = self.scores(tokens)
        positive = np.flatnonzero(scores > 0)
        if len(positive) > top_k:
            positive = positive[np.argpartition(-scores[positive], top_k - 1)[:top_k]]
            positive.sort()
        results = []
        for idx in positive[np.argsort(-scores[positive], kind="stable")]:
            item = self.caption_data[idx]
            result = {"video_id": item["video_id"], "frame_id": item["frame_id"],
                      "score": float(scores[idx]), "retrieval_text": item.get("retrieval_text", "")}
            result.update({field: item[field] for field in ("keyframe_n", "image_path") if item.get(field) is not None})
            results.append(result)
        return results


class CaptionRetriever:
    @staticmethod
    def _collect_artifact_map(directory, pattern, groups, recursive_legacy=False):
        artifacts = {}
        # Filter roots before traversal; do not walk unrelated/cloud groups.
        paths = list(directory.rglob(pattern)) if recursive_legacy else list(directory.glob(pattern))
        if not recursive_legacy:
            for group in sorted(groups):
                paths.extend((directory / group).rglob(pattern))
        for path in sorted(set(paths)):
            if not path.is_file():
                continue
            video_id = path.name.removesuffix(".meta.json") if path.name.endswith(".meta.json") else path.stem
            if video_group(video_id) not in groups:
                continue
            if video_id in artifacts:
                raise RuntimeError(f"Duplicate artifacts for {video_id}: {artifacts[video_id]}, {path}")
            artifacts[video_id] = path
        return artifacts

    @staticmethod
    def _load_json_list(path, name):
        records = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"{name} must be a JSON array: {path}")
        return records

    @staticmethod
    def _validate_triplet(video_id, captions, mapping, index, paths):
        caption_path, mapping_path, index_path, manifest_path = paths
        if not captions:
            raise ValueError(f"Caption file is empty: {caption_path}")
        count = len(captions)
        if len(mapping) != count or index.ntotal != count:
            raise ValueError(f"Artifact count mismatch for {video_id}: captions={count}, mapping={len(mapping)}, index={index.ntotal}")
        for position, (caption, mapped) in enumerate(zip(captions, mapping)):
            identity = tuple(caption.get(key) for key in ("video_id", "frame_id", "keyframe_n"))
            if identity[0] != video_id or identity != tuple(mapped.get(key) for key in ("video_id", "frame_id", "keyframe_n")):
                raise ValueError(f"Artifact identity mismatch for {video_id} at row {position}: {caption_path}, {mapping_path}")
        validate_caption_manifest(video_id, caption_path, mapping_path, index_path, manifest_path, index, count)
        return any(item.get("retrieval_text") or item.get("caption") for item in captions)

    def __init__(self, video_id=None, json_path=None, index_path=None, mapping_path=None,
                 video_groups=None, artifact_root=None, caption_subdir="caption_generator"):
        groups = set(video_groups or (f"L{n:02d}" for n in range(1, MAX_VIDEO_GROUP + 1)))
        if any(int(video_group(f"{group}_V001")[1:]) > MAX_VIDEO_GROUP for group in groups):
            raise ValueError(f"Dataset scope ends at L{MAX_VIDEO_GROUP}")
        if video_id and int(video_group(video_id)[1:]) > MAX_VIDEO_GROUP:
            raise ValueError(f"Dataset scope ends at L{MAX_VIDEO_GROUP}: {video_id}")
        root = Path(artifact_root) if artifact_root is not None else DATASET_ROOT
        specs = ((root / caption_subdir, ".json"), (root / "caption_mapping", ".json"),
                 (root / "index", ".index"), (root / "index", ".meta.json"))
        single_video = video_id is not None or json_path is not None
        if video_id is not None:
            paths_by_video = {video_id: tuple(resolve_video_artifact(directory, video_id, suffix, video_groups=groups if video_groups is not None else None) for directory, suffix in specs)}
        elif json_path is not None:
            if index_path is None or mapping_path is None:
                raise ValueError("Caption paths must be provided")
            records = self._load_json_list(json_path, "Caption artifact")
            if not records:
                raise ValueError(f"Caption file is empty: {json_path}")
            vid = records[0].get("video_id")
            if int(video_group(vid)[1:]) > MAX_VIDEO_GROUP:
                raise ValueError(f"Dataset scope ends at L{MAX_VIDEO_GROUP}: {vid}")
            paths_by_video = {vid: (json_path, mapping_path, index_path, Path(index_path).with_name(f"{vid}.meta.json"))}
        else:
            maps = [self._collect_artifact_map(directory, f"L*_V*{suffix}", groups,
                                               recursive_legacy=video_groups is None) for directory, suffix in specs]
            ids = set(maps[0])
            if not ids or any(set(artifacts) != ids for artifacts in maps[1:]):
                raise FileNotFoundError("Incomplete caption artifacts: captions, mappings, indexes and manifests must cover the same videos")
            paths_by_video = {vid: tuple(artifacts[vid] for artifacts in maps) for vid in sorted(ids)}

        self.video_id = video_id
        self.caption_data, self.mapping = [], []
        self.index = None
        loaded_paths = []
        if faiss is None:
            raise ModuleNotFoundError("No module named 'faiss'")
        for vid, paths in paths_by_video.items():
            captions = self._load_json_list(paths[0], "Caption artifact")
            mapped = self._load_json_list(paths[1], "Caption mapping")
            index = faiss.read_index(str(paths[2]))
            if not self._validate_triplet(vid, captions, mapped, index, paths):
                if single_video:
                    raise ValueError(f"Caption artifact has no searchable text: {paths[0]}")
                continue
            if single_video:
                self.index = index
            else:
                if self.index is None:
                    self.index = faiss.IndexFlatIP(index.d)
                self.index.add(index.reconstruct_n(0, index.ntotal))
            self.caption_data.extend(captions)
            self.mapping.extend(mapped)
            loaded_paths.append(paths)
        if self.index is None:
            raise FileNotFoundError("No searchable caption indexes found")
        for position, attribute in enumerate(("json_path", "mapping_path", "index_path", "manifest_path")):
            setattr(self, attribute, loaded_paths[0][position] if single_video else [paths[position] for paths in loaded_paths])
        self._caption_by_identity = {(item["video_id"], int(item["frame_id"])): item for item in self.caption_data}
        self._caption_position = {(item["video_id"], int(item["frame_id"])): i for i, item in enumerate(self.caption_data)}
        self._query_cache = OrderedDict()
        self._query_cache_lock = threading.Lock()
        self._query_cache_maxsize = _QUERY_CACHE_MAXSIZE
        if SentenceTransformer is None:
            raise ModuleNotFoundError("No module named 'sentence_transformers'")
        self.model = SentenceTransformer(CAPTION_CONFIG["model"], revision=CAPTION_CONFIG["revision"], device="cpu")
        print(f"[Caption] Loaded {self.index.ntotal} caption vectors")

    def _query_cache_state(self):
        cache = self.__dict__.get("_query_cache")
        lock = self.__dict__.get("_query_cache_lock")
        if cache is None or lock is None:
            with _CACHE_INIT_LOCK:
                cache = self.__dict__.setdefault("_query_cache", OrderedDict())
                lock = self.__dict__.setdefault("_query_cache_lock", threading.Lock())
                self.__dict__.setdefault("_query_cache_maxsize", _QUERY_CACHE_MAXSIZE)
        return cache, lock, self.__dict__.get("_query_cache_maxsize", _QUERY_CACHE_MAXSIZE)

    def get_caption(self, video_id, frame_id):
        return self._caption_by_identity.get((video_id, int(frame_id)))

    def encode_queries(self, queries):
        queries = list(queries)
        if not queries:
            index = getattr(self, "index", None)
            dim = int(index.d) if getattr(index, "d", None) is not None else int(CAPTION_CONFIG["dimension"])
            return np.empty((0, dim), dtype=np.float32)
        cache, lock, maxsize = self._query_cache_state()
        hits = {}
        missing_order = []
        missing_seen = set()
        with lock:
            for query in queries:
                if query in hits or query in missing_seen:
                    continue
                cached = cache.get(query)
                if cached is not None:
                    cache.move_to_end(query)
                    hits[query] = cached.copy()
                else:
                    missing_seen.add(query)
                    missing_order.append(query)
        if missing_order:
            encoded = np.asarray(
                self.model.encode(missing_order, convert_to_numpy=True, normalize_embeddings=True),
                dtype=np.float32,
            )
            if encoded.ndim == 1:
                encoded = encoded.reshape(1, -1)
            for query, vec in zip(missing_order, encoded):
                hits[query] = vec
            if maxsize > 0:
                with lock:
                    for query, vec in zip(missing_order, encoded):
                        cache[query] = vec.copy()
                        cache.move_to_end(query)
                    while len(cache) > maxsize:
                        cache.popitem(last=False)
        dim = next(iter(hits.values())).shape[0]
        output = np.empty((len(queries), dim), dtype=np.float32)
        for i, query in enumerate(queries):
            output[i] = hits[query]
        return output

    def encode_query(self, query):
        return self.encode_queries([query])

    def _reconstruct_frame_vectors(self, frames):
        positions = self._caption_position
        selected = [(i, positions[(frame["video_id"], int(frame["frame_id"]))]) for i, frame in enumerate(frames)
                    if (frame["video_id"], int(frame["frame_id"])) in positions]
        if not selected:
            return np.empty(0, dtype=np.int64), None
        checked = [(int(frames[i]["keyframe_n"]), pos) for i, pos in selected if frames[i].get("keyframe_n") is not None]
        if checked:
            frame_kns = np.fromiter((kn for kn, _ in checked), dtype=np.int64, count=len(checked))
            caption_kns = np.fromiter(
                (int(self.caption_data[pos]["keyframe_n"]) for _, pos in checked),
                dtype=np.int64,
                count=len(checked),
            )
            if np.any(frame_kns != caption_kns):
                raise ValueError("Caption/local mapping identity mismatch")
        frame_indices = np.fromiter((i for i, _ in selected), dtype=np.int64, count=len(selected))
        pos_array = np.ascontiguousarray(
            np.fromiter((pos for _, pos in selected), dtype=np.int64, count=len(selected)),
            dtype=np.int64,
        )
        reconstruct_batch = _optional_method(self.index, "reconstruct_batch")
        vectors = None
        if reconstruct_batch is not None:
            try:
                vectors = np.asarray(reconstruct_batch(pos_array), dtype=np.float32)
            except (AttributeError, NotImplementedError):
                vectors = None
        if vectors is None:
            vectors = np.asarray([self.index.reconstruct(int(pos)) for pos in pos_array], dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        return frame_indices, vectors

    def score_frames(self, query, frames, query_vector=None):
        """Exact local cosine scores; missing captions stay unknown (NaN)."""
        scores = np.full(len(frames), np.nan, dtype=np.float32)
        if query_vector is None:
            qv = self.encode_query(query)[0]
        else:
            qv = np.asarray(query_vector, dtype=np.float32)
            if qv.ndim == 2 and qv.shape[0] == 1:
                qv = qv[0]
        frame_indices, vectors = self._reconstruct_frame_vectors(frames)
        if vectors is not None:
            scores[frame_indices] = vectors @ qv
        return scores

    def score_frames_many(self, actions, frames, query_vectors=None):
        """Exact local cosine scores for multiple actions; reconstructs frame vectors once."""
        actions = list(actions)
        scores = np.full((len(actions), len(frames)), np.nan, dtype=np.float32)
        if not actions:
            return scores
        if query_vectors is None:
            q_matrix = self.encode_queries(actions)
        else:
            q_matrix = np.asarray(query_vectors, dtype=np.float32)
            if q_matrix.ndim == 1:
                q_matrix = q_matrix.reshape(1, -1)
        if len(q_matrix) != len(actions):
            raise ValueError("Query vector count does not match action count")
        frame_indices, vectors = self._reconstruct_frame_vectors(frames)
        if vectors is not None:
            scores[:, frame_indices] = q_matrix @ vectors.T
        return scores

    def _build_search_rows(self, score_row, id_row):
        results = []
        for score, idx in zip(score_row, id_row):
            idx = int(idx)
            if idx < 0 or idx >= len(self.mapping):
                continue
            item, caption = self.mapping[idx], self.caption_data[idx]
            result = {"video_id": item["video_id"], "frame_id": int(item["frame_id"]), "score": float(score),
                      "retrieval_text": caption.get("retrieval_text", caption.get("caption", ""))}
            result.update({key: item[key] for key in ("keyframe_n", "image_path") if item.get(key) is not None})
            results.append(result)
        return results

    def search(self, query, top_k=50, query_vector=None):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if query_vector is None:
            vector = self.encode_query(query)
        else:
            vector = np.asarray(query_vector, dtype=np.float32)
            if vector.ndim == 1:
                vector = vector.reshape(1, -1)
            vector = np.ascontiguousarray(vector, dtype=np.float32)
        k = min(top_k, self.index.ntotal)
        if k <= 0:
            return []
        scores, ids = self.index.search(vector, k)
        return self._build_search_rows(scores[0], ids[0])

    def search_many(self, queries, top_k=50):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        queries = list(queries)
        if not queries:
            return []
        vectors = np.ascontiguousarray(self.encode_queries(queries), dtype=np.float32)
        k = min(top_k, self.index.ntotal)
        if k <= 0:
            return [[] for _ in queries]
        scores, ids = self.index.search(vectors, k)
        return [self._build_search_rows(score_row, id_row) for score_row, id_row in zip(scores, ids)]

    def search_with_text(self, query, top_k=20):
        return [{key: item[key] for key in ("video_id", "frame_id", "score", "retrieval_text")}
                for item in self.search(query, top_k)]
