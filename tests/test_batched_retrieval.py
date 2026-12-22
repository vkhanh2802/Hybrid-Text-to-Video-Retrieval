from contextlib import ExitStack, contextmanager
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kis.event_retrieval import LocalEventScorer, retrieve_event_segments
from kis.query_plan import build_event_plan
from kis.ranking import RetrievalPolicy
from kis.solve_kis import solve_kis
from kis.temporal import TemporalConfig
from kis.text import CaptionRetriever
from kis.visual import EMBEDDING_DIM, SiglipEncoder

try:
    import faiss
except ModuleNotFoundError:
    faiss = None


def _det_vec(text, dim=8, normalize=False):
    seed = sum((i + 1) * ord(ch) for i, ch in enumerate(str(text))) % (2**31 - 1)
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32) * 2.5 + 0.3
    if normalize:
        vec = vec / np.linalg.norm(vec)
    return vec.astype(np.float32)


class _FakeTensor:
    def __init__(self, array):
        self._array = np.asarray(array, dtype=np.float32)

    def to(self, device):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _FakeTorch:
    def __init__(self):
        self.inference_mode_calls = 0
        self.no_grad_calls = 0

    @contextmanager
    def inference_mode(self):
        self.inference_mode_calls += 1
        yield

    @contextmanager
    def no_grad(self):
        self.no_grad_calls += 1
        yield


def _make_fake_siglip_encoder(dim=EMBEDDING_DIM):
    encoder = object.__new__(SiglipEncoder)
    encoder.device = "cpu"
    encoder.torch = _FakeTorch()
    calls = []

    def tokenizer(texts):
        return _FakeTokens(list(texts))

    class _FakeTokens:
        def __init__(self, items):
            self.items = items

        def to(self, device):
            return self

    class _FakeModel:
        def encode_text(self, tokens):
            calls.append(list(tokens.items))
            rows = np.stack([_det_vec(t, dim=dim, normalize=False) for t in tokens.items])
            return _FakeTensor(rows)

    encoder.tokenizer = tokenizer
    encoder.model = _FakeModel()
    return encoder, calls


class _FakeSentenceModel:
    def __init__(self, dim=8):
        self.dim = dim
        self.calls = []

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        texts = list(texts)
        self.calls.append(texts)
        return np.stack([_det_vec(t, dim=self.dim, normalize=normalize_embeddings) for t in texts]).astype(np.float32)


class _FakeIPIndex:
    def __init__(self, matrix, mode="batch"):
        self.matrix = np.asarray(matrix, dtype=np.float32)
        self.ntotal, self.d = self.matrix.shape
        self.mode = mode
        self.search_calls = []
        self.reconstruct_calls = 0
        self.reconstruct_batch_calls = []

    def search(self, vectors, k):
        vectors = np.asarray(vectors, dtype=np.float32)
        self.search_calls.append((vectors.shape, k))
        sims = vectors @ self.matrix.T
        n_q = vectors.shape[0]
        k_eff = min(k, self.ntotal)
        scores = np.empty((n_q, k_eff), dtype=np.float32)
        ids = np.empty((n_q, k_eff), dtype=np.int64)
        for i in range(n_q):
            order = np.argsort(-sims[i], kind="stable")[:k_eff]
            ids[i] = order
            scores[i] = sims[i, order]
        return scores, ids

    def reconstruct(self, pos):
        self.reconstruct_calls += 1
        return self.matrix[int(pos)].copy()

    def reconstruct_batch(self, positions):
        if self.mode == "not_implemented":
            raise NotImplementedError("reconstruct_batch unsupported")
        positions = np.asarray(positions, dtype=np.int64)
        self.reconstruct_batch_calls.append(positions.copy())
        return self.matrix[positions].copy()


class _FakeIPIndexNoBatch(_FakeIPIndex):
    reconstruct_batch = None


def _make_caption_retriever(matrix, mode="batch", use_faiss=False):
    matrix = np.asarray(matrix, dtype=np.float32)
    n_rows, dim = matrix.shape
    retriever = CaptionRetriever.__new__(CaptionRetriever)
    retriever.caption_data = [
        {
            "video_id": f"L01_V{(i // 3) + 1:03d}",
            "frame_id": (i % 3 + 1) * 10,
            "keyframe_n": (i % 3) + 1,
            "retrieval_text": f"caption row {i}",
        }
        for i in range(n_rows)
    ]
    retriever.mapping = [
        {
            "video_id": row["video_id"],
            "frame_id": row["frame_id"],
            "keyframe_n": row["keyframe_n"],
        }
        for row in retriever.caption_data
    ]
    retriever._caption_by_identity = {(r["video_id"], int(r["frame_id"])): r for r in retriever.caption_data}
    retriever._caption_position = {(r["video_id"], int(r["frame_id"])): i for i, r in enumerate(retriever.caption_data)}
    retriever.model = _FakeSentenceModel(dim=dim)
    if use_faiss:
        index = faiss.IndexFlatIP(dim)
        index.add(matrix)
        retriever.index = index
    elif mode == "no_batch":
        retriever.index = _FakeIPIndexNoBatch(matrix, mode=mode)
    else:
        retriever.index = _FakeIPIndex(matrix, mode=mode)
    return retriever


class SiglipEncoderBatchAndCacheTest(unittest.TestCase):
    def test_encode_texts_one_pass_inference_mode_and_exact_semantics(self):
        encoder, calls = _make_fake_siglip_encoder(dim=EMBEDDING_DIM)
        empty = encoder.encode_texts([])
        self.assertEqual(empty.shape, (0, EMBEDDING_DIM))
        self.assertEqual(empty.dtype, np.float32)
        self.assertEqual(calls, [])

        batch = encoder.encode_texts(["red boat", "blue sky", "red boat"])
        self.assertEqual(batch.shape, (3, EMBEDDING_DIM))
        self.assertEqual(batch.dtype, np.float32)
        self.assertEqual(calls, [["red boat", "blue sky"]])
        self.assertEqual(encoder.torch.inference_mode_calls, 1)
        self.assertEqual(encoder.torch.no_grad_calls, 0)

        # Must preserve unnormalized vectors (no new normalization added).
        expected_boat = _det_vec("red boat", dim=EMBEDDING_DIM, normalize=False)
        self.assertGreater(abs(float(np.linalg.norm(expected_boat)) - 1.0), 0.1)
        np.testing.assert_allclose(batch[0], expected_boat, atol=1e-6)
        np.testing.assert_allclose(batch[2], expected_boat, atol=1e-6)
        np.testing.assert_allclose(batch[1], _det_vec("blue sky", dim=EMBEDDING_DIM, normalize=False), atol=1e-6)

        # encode_text shares cache and matches encode_texts.
        single = encoder.encode_text("red boat")
        self.assertEqual(single.shape, (EMBEDDING_DIM,))
        self.assertEqual(calls, [["red boat", "blue sky"]])
        np.testing.assert_allclose(single, batch[0], atol=1e-6)

    def test_cache_stitches_hits_and_misses_and_returns_independent_copies(self):
        encoder, calls = _make_fake_siglip_encoder(dim=16)
        v_a = encoder.encode_text("alpha")
        expected_a = v_a.copy()
        v_a[:] = -999.0  # Mutate caller's array.

        # Cache must remain uncorrupted and stitch cached "alpha" with uncached "beta".
        out = encoder.encode_texts(["alpha", "beta", "alpha"])
        self.assertEqual(calls, [["alpha"], ["beta"]])
        np.testing.assert_allclose(out[0], expected_a, atol=1e-6)
        np.testing.assert_allclose(out[2], expected_a, atol=1e-6)

        out[:, :] = 12345.0  # Mutate batch output.
        np.testing.assert_allclose(encoder.encode_text("alpha"), expected_a, atol=1e-6)
        np.testing.assert_allclose(encoder.encode_text("beta"), _det_vec("beta", dim=16, normalize=False), atol=1e-6)
        self.assertEqual(len(calls), 2)

    def test_lru_cache_bound_1024_and_thread_safety(self):
        encoder, calls = _make_fake_siglip_encoder(dim=8)
        keys = [f"k_{i}" for i in range(1024)]
        encoder.encode_texts(keys)
        self.assertEqual(len(encoder._text_cache), 1024)
        self.assertEqual(len(calls), 1)

        # Touch k_0 so k_1 becomes least-recently-used.
        encoder.encode_text("k_0")
        self.assertEqual(len(calls), 1)

        # Insert 1025th entry -> evicts k_1, keeps k_0 and k_1024.
        encoder.encode_text("k_1024")
        self.assertEqual(len(encoder._text_cache), 1024)
        self.assertEqual(len(calls), 2)

        encoder.encode_text("k_0")
        self.assertEqual(len(calls), 2)  # k_0 still cached.
        encoder.encode_text("k_1")
        self.assertEqual(len(calls), 3)  # k_1 was evicted and recomputed.

        # Thread safety under concurrent hits, misses, and caller mutations.
        errors = []

        def worker(tid):
            try:
                for j in range(30):
                    q = f"thread_{tid}_{j % 5}"
                    vec = encoder.encode_text(q)
                    np.testing.assert_allclose(vec, _det_vec(q, dim=8, normalize=False), atol=1e-6)
                    vec[:] = 0.0
                    batch = encoder.encode_texts([q, f"shared_{j % 4}"])
                    np.testing.assert_allclose(batch[0], _det_vec(q, dim=8, normalize=False), atol=1e-6)
                    batch[:] = 0.0
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(len(encoder._text_cache), 1024)


class CaptionRetrieverBatchTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        raw = rng.standard_normal((9, 8)).astype(np.float32)
        self.matrix = raw / np.linalg.norm(raw, axis=1, keepdims=True)

    def test_encode_queries_cache_copies_and_1024_bound(self):
        retriever = _make_caption_retriever(self.matrix)
        empty = retriever.encode_queries([])
        self.assertEqual(empty.shape, (0, 8))
        self.assertEqual(empty.dtype, np.float32)
        self.assertEqual(retriever.model.calls, [])

        batch = retriever.encode_queries(["q1", "q2", "q1"])
        self.assertEqual(batch.shape, (3, 8))
        self.assertEqual(retriever.model.calls, [["q1", "q2"]])
        expected_q1 = batch[0].copy()
        batch[:] = -5.0

        single = retriever.encode_query("q1")
        self.assertEqual(single.shape, (1, 8))
        self.assertEqual(len(retriever.model.calls), 1)
        np.testing.assert_allclose(single[0], expected_q1, atol=1e-6)
        single[:] = 99.0
        np.testing.assert_allclose(retriever.encode_query("q1")[0], expected_q1, atol=1e-6)

        # Verify 1024 LRU bound.
        retriever2 = _make_caption_retriever(self.matrix)
        retriever2.encode_queries([f"c_{i}" for i in range(1024)])
        self.assertEqual(len(retriever2._query_cache), 1024)
        retriever2.encode_query("c_0")
        retriever2.encode_query("c_1024")
        self.assertEqual(len(retriever2._query_cache), 1024)
        before = len(retriever2.model.calls)
        retriever2.encode_query("c_0")
        self.assertEqual(len(retriever2.model.calls), before)
        retriever2.encode_query("c_1")
        self.assertEqual(len(retriever2.model.calls), before + 1)

    def test_search_many_equals_per_query_search_and_precomputed_vector(self):
        retriever = _make_caption_retriever(self.matrix)
        queries = ["pouring soup", "red bicycle", "man walking"]
        expected = [retriever.search(q, top_k=4) for q in queries]
        retriever.index.search_calls.clear()
        batched = retriever.search_many(queries, top_k=4)

        self.assertEqual(len(retriever.index.search_calls), 1)
        self.assertEqual(retriever.index.search_calls[0], ((3, 8), 4))
        self.assertEqual(len(batched), len(expected))
        for b_rows, e_rows in zip(batched, expected):
            self.assertEqual(
                [(r["video_id"], r["frame_id"], r["keyframe_n"], r["retrieval_text"]) for r in b_rows],
                [(r["video_id"], r["frame_id"], r["keyframe_n"], r["retrieval_text"]) for r in e_rows],
            )
            np.testing.assert_allclose([r["score"] for r in b_rows], [r["score"] for r in e_rows], atol=1e-5)

        # Precomputed query_vector bypasses model.encode and matches search.
        qv = retriever.encode_query("pouring soup")
        calls_before = len(retriever.model.calls)
        direct = retriever.search("pouring soup", top_k=4, query_vector=qv[0])
        self.assertEqual(len(retriever.model.calls), calls_before)
        self.assertEqual(direct, expected[0])

    def test_score_frames_reconstruct_batch_fallbacks_and_score_frames_many(self):
        batch_ret = _make_caption_retriever(self.matrix, mode="batch")
        no_batch_ret = _make_caption_retriever(self.matrix, mode="no_batch")
        not_impl_ret = _make_caption_retriever(self.matrix, mode="not_implemented")

        frames = [
            {"video_id": "L01_V001", "frame_id": 10, "keyframe_n": 1},
            {"video_id": "L01_V999", "frame_id": 99, "keyframe_n": 1},  # missing caption -> NaN
            {"video_id": "L01_V002", "frame_id": 20, "keyframe_n": 2},
            {"video_id": "L01_V003", "frame_id": 30, "keyframe_n": 3},
        ]
        actions = ["open door", "sit down", "drink tea"]
        q_vecs = batch_ret.encode_queries(actions)

        loop_scores = np.stack([no_batch_ret.score_frames(a, frames, query_vector=qv) for a, qv in zip(actions, q_vecs)])
        not_impl_scores = np.stack([not_impl_ret.score_frames(a, frames, query_vector=qv) for a, qv in zip(actions, q_vecs)])
        single_batch_scores = np.stack([batch_ret.score_frames(a, frames, query_vector=qv) for a, qv in zip(actions, q_vecs)])

        batch_ret.index.reconstruct_batch_calls.clear()
        many_scores = batch_ret.score_frames_many(actions, frames, q_vecs)

        self.assertEqual(len(batch_ret.index.reconstruct_batch_calls), 1)
        self.assertEqual(batch_ret.index.reconstruct_batch_calls[0].dtype, np.int64)
        self.assertEqual(batch_ret.index.reconstruct_calls, 0)
        self.assertGreater(no_batch_ret.index.reconstruct_calls, 0)
        self.assertGreater(not_impl_ret.index.reconstruct_calls, 0)

        for actual in (single_batch_scores, not_impl_scores, many_scores):
            self.assertEqual(actual.shape, (3, 4))
            self.assertTrue(np.isnan(actual[:, 1]).all())
            np.testing.assert_allclose(actual[:, [0, 2, 3]], loop_scores[:, [0, 2, 3]], atol=1e-5)

        bad_frames = [dict(frames[0], keyframe_n=999)]
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            batch_ret.score_frames("open door", bad_frames)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            batch_ret.score_frames_many(actions, bad_frames, q_vecs)

    @unittest.skipIf(faiss is None, "faiss not installed")
    def test_faiss_index_flat_ip_search_many_and_reconstruct_batch_parity(self):
        ret = _make_caption_retriever(self.matrix, use_faiss=True)
        queries = ["pouring soup", "red bicycle", "man walking"]
        per_query = [ret.search(q, top_k=5) for q in queries]
        batched = ret.search_many(queries, top_k=5)
        for b_rows, e_rows in zip(batched, per_query):
            self.assertEqual([(r["video_id"], r["frame_id"]) for r in b_rows],
                             [(r["video_id"], r["frame_id"]) for r in e_rows])
            np.testing.assert_allclose([r["score"] for r in b_rows], [r["score"] for r in e_rows], atol=1e-5)

        frames = [
            {"video_id": "L01_V001", "frame_id": 10, "keyframe_n": 1},
            {"video_id": "L01_V999", "frame_id": 99, "keyframe_n": 1},
            {"video_id": "L01_V002", "frame_id": 20, "keyframe_n": 2},
        ]
        actions = ["open door", "sit down"]
        q_vecs = ret.encode_queries(actions)
        many = ret.score_frames_many(actions, frames, q_vecs)
        single = np.stack([ret.score_frames(a, frames, query_vector=qv) for a, qv in zip(actions, q_vecs)])
        # Compare against manual per-row index.reconstruct loop.
        manual = np.full((2, 3), np.nan, dtype=np.float32)
        for col, pos in ((0, 0), (2, 4)):
            vec = ret.index.reconstruct(pos)
            manual[:, col] = q_vecs @ vec
        self.assertTrue(np.isnan(many[:, 1]).all())
        np.testing.assert_allclose(many[:, [0, 2]], manual[:, [0, 2]], atol=1e-5)
        np.testing.assert_allclose(single[:, [0, 2]], manual[:, [0, 2]], atol=1e-5)


class _LoopVisualEncoder:
    def __init__(self, dim=8):
        self.dim = dim
        self.encode_text_calls = []

    def encode_text(self, text):
        self.encode_text_calls.append(text)
        return _det_vec(text, dim=self.dim, normalize=True)


class _BatchVisualEncoder(_LoopVisualEncoder):
    def __init__(self, dim=8):
        super().__init__(dim=dim)
        self.encode_texts_calls = []
        self._cache = {}

    def encode_texts(self, texts):
        texts = list(texts)
        self.encode_texts_calls.append(texts)
        rows = []
        for t in texts:
            if t not in self._cache:
                self._cache[t] = _det_vec(t, dim=self.dim, normalize=True)
            rows.append(self._cache[t].copy())
        return np.stack(rows) if rows else np.empty((0, self.dim), dtype=np.float32)


class _LoopVisualRetriever:
    def __init__(self, rows, matrix):
        self.rows = rows
        self.matrix = matrix
        self.search_calls = 0

    def search(self, vector, top_k=50):
        self.search_calls += 1
        vec = np.asarray(vector, dtype=np.float32)
        vec = vec / np.linalg.norm(vec)
        scores = self.matrix @ vec
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [dict(self.rows[int(i)], score=float(scores[int(i)])) for i in order]


class _BatchVisualRetriever(_LoopVisualRetriever):
    def __init__(self, rows, matrix):
        super().__init__(rows, matrix)
        self.search_many_calls = []

    def search_many(self, vectors, top_k=50):
        arr = np.asarray(vectors, dtype=np.float32)
        self.search_many_calls.append((arr.shape, top_k))
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        sims = self.matrix @ (arr / norms).T
        results = []
        for col in range(arr.shape[0]):
            scores = sims[:, col]
            order = np.argsort(-scores, kind="stable")[:top_k]
            results.append([dict(self.rows[int(i)], score=float(scores[int(i)])) for i in order])
        return results


class _LoopSemanticRetriever:
    def __init__(self, rows, matrix):
        self.rows = rows
        self.matrix = matrix
        self._pos = {(r["video_id"], int(r["frame_id"])): i for i, r in enumerate(rows)}
        self._by_id = {(r["video_id"], int(r["frame_id"])): r for r in rows}
        self.search_calls = 0
        self.encode_query_calls = 0
        self.score_frames_calls = 0

    def get_caption(self, video_id, frame_id):
        return self._by_id.get((video_id, int(frame_id)))

    def encode_query(self, query):
        self.encode_query_calls += 1
        return _det_vec(f"sem:{query}", dim=self.matrix.shape[1], normalize=True).reshape(1, -1)

    def search(self, query, top_k=50):
        self.search_calls += 1
        qv = self.encode_query(query)[0]
        scores = self.matrix @ qv
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [dict(self.rows[int(i)], score=float(scores[int(i)])) for i in order]

    def score_frames(self, query, frames, query_vector=None):
        self.score_frames_calls += 1
        qv = self.encode_query(query)[0] if query_vector is None else np.asarray(query_vector, dtype=np.float32)
        out = np.full(len(frames), np.nan, dtype=np.float32)
        for i, frame in enumerate(frames):
            pos = self._pos.get((frame["video_id"], int(frame["frame_id"])))
            if pos is not None:
                out[i] = float(self.matrix[pos] @ qv)
        return out


class _BatchSemanticRetriever(_LoopSemanticRetriever):
    def __init__(self, rows, matrix):
        super().__init__(rows, matrix)
        self.encode_queries_calls = []
        self.search_many_calls = []
        self.score_frames_many_calls = 0
        self._qcache = {}

    def encode_queries(self, queries):
        queries = list(queries)
        self.encode_queries_calls.append(queries)
        rows = []
        for q in queries:
            if q not in self._qcache:
                self._qcache[q] = _det_vec(f"sem:{q}", dim=self.matrix.shape[1], normalize=True)
            rows.append(self._qcache[q].copy())
        return np.stack(rows) if rows else np.empty((0, self.matrix.shape[1]), dtype=np.float32)

    def search_many(self, queries, top_k=50):
        queries = list(queries)
        self.search_many_calls.append((queries, top_k))
        q_mat = self.encode_queries(queries)
        sims = q_mat @ self.matrix.T
        out = []
        for row in sims:
            order = np.argsort(-row, kind="stable")[:top_k]
            out.append([dict(self.rows[int(i)], score=float(row[int(i)])) for i in order])
        return out

    def score_frames_many(self, actions, frames, query_vectors=None):
        self.score_frames_many_calls += 1
        q_mat = self.encode_queries(actions) if query_vectors is None else np.asarray(query_vectors, dtype=np.float32)
        out = np.full((len(actions), len(frames)), np.nan, dtype=np.float32)
        for col, frame in enumerate(frames):
            pos = self._pos.get((frame["video_id"], int(frame["frame_id"])))
            if pos is not None:
                out[:, col] = q_mat @ self.matrix[pos]
        return out


class _FakeBm25:
    def __init__(self, rows):
        self.rows = rows

    def search_bm25(self, query, top_k=50):
        return [dict(self.rows[i], score=float(len(self.rows) - i)) for i in range(min(top_k, len(self.rows)))]


class SolveKisAndEventRetrievalParityTest(unittest.TestCase):
    def _build_corpus(self, n_videos=3, frames_per_video=4, dim=8):
        rng = np.random.default_rng(7)
        rows = []
        for v in range(1, n_videos + 1):
            vid = f"L01_V{v:03d}"
            for f in range(1, frames_per_video + 1):
                rows.append({
                    "video_id": vid,
                    "frame_id": f * 10,
                    "keyframe_n": f,
                    "retrieval_text": f"video {vid} frame {f}",
                })
        vis_raw = rng.standard_normal((len(rows), dim)).astype(np.float32)
        vis_mat = vis_raw / np.linalg.norm(vis_raw, axis=1, keepdims=True)
        sem_raw = rng.standard_normal((len(rows), dim)).astype(np.float32)
        sem_mat = sem_raw / np.linalg.norm(sem_raw, axis=1, keepdims=True)
        return rows, vis_mat, sem_mat

    def test_solve_kis_batched_matches_loop_including_expanded_pool_and_priming(self):
        rows, vis_mat, sem_mat = self._build_corpus(n_videos=3, frames_per_video=4, dim=8)
        structured = {
            "raw_query": "chef cutting carrots",
            "query_variants": ["chef cutting carrots", "person slicing vegetables", "kitchen knife"],
            "stream_queries": {
                "visual": ["chef cutting carrots", "person slicing vegetables"],
                "bm25": ["carrots", "knife"],
                "semantic": ["chef cutting carrots", "kitchen knife"],
            },
            "entities": [],
        }
        policy = RetrievalPolicy(route_queries=True, variant_fusion="normalized_max", cross_fusion="rrf")
        bm25 = _FakeBm25(rows)

        loop_enc = _LoopVisualEncoder(dim=8)
        loop_vis = _LoopVisualRetriever(rows, vis_mat)
        loop_sem = _LoopSemanticRetriever(rows, sem_mat)
        loop_res = solve_kis(
            structured, loop_vis, loop_enc, bm25, loop_sem, None,
            retrieval_top_k=2, rerank_top_k=0, result_top_k=10,
            policy=policy, require_full_results=True,
        )

        batch_enc = _BatchVisualEncoder(dim=8)
        batch_vis = _BatchVisualRetriever(rows, vis_mat)
        batch_sem = _BatchSemanticRetriever(rows, sem_mat)
        batch_res = solve_kis(
            structured, batch_vis, batch_enc, bm25, batch_sem, None,
            retrieval_top_k=2, rerank_top_k=0, result_top_k=10,
            policy=policy, require_full_results=True,
        )

        self.assertEqual(len(batch_res), 10)
        self.assertEqual([(r["video_id"], r["frame_id"]) for r in batch_res],
                         [(r["video_id"], r["frame_id"]) for r in loop_res])
        np.testing.assert_allclose([r["score"] for r in batch_res], [r["score"] for r in loop_res], atol=1e-5)
        np.testing.assert_allclose([r["final_score"] for r in batch_res], [r["final_score"] for r in loop_res], atol=1e-5)

        # Verify batched paths were actually taken and priming prevented re-encoding.
        self.assertEqual(batch_enc.encode_text_calls, [])
        self.assertEqual(batch_enc.encode_texts_calls, [["chef cutting carrots", "person slicing vegetables"]])
        self.assertEqual(batch_vis.search_calls, 0)
        self.assertGreaterEqual(len(batch_vis.search_many_calls), 2)  # initial + fetch_expanded
        self.assertEqual(batch_sem.search_calls, 0)
        self.assertGreaterEqual(len(batch_sem.search_many_calls), 2)  # initial + fetch_expanded

    def test_event_retrieval_and_auxiliary_solve_kis_batched_vs_loop_parity(self):
        self.assertEqual(LocalEventScorer._video_data.cache_info().maxsize, 64)
        LocalEventScorer._video_data.cache_clear()
        self.addCleanup(LocalEventScorer._video_data.cache_clear)

        actions = ("pour eggs", "stir soup")
        rows, vis_mat, sem_mat = self._build_corpus(n_videos=3, frames_per_video=4, dim=8)
        # Plant clear ordered matches in L01_V001 and L01_V002 so temporal alignment fires.
        vis_mat[0] = _det_vec("pour eggs", dim=8, normalize=True)
        vis_mat[2] = _det_vec("stir soup", dim=8, normalize=True)
        sem_mat[0] = _det_vec("sem:pour eggs", dim=8, normalize=True)
        sem_mat[2] = _det_vec("sem:stir soup", dim=8, normalize=True)
        vis_mat[4] = _det_vec("pour eggs", dim=8, normalize=True) * 0.9 + vis_mat[4] * 0.1
        vis_mat[4] /= np.linalg.norm(vis_mat[4])
        vis_mat[7] = _det_vec("stir soup", dim=8, normalize=True) * 0.9 + vis_mat[7] * 0.1
        vis_mat[7] /= np.linalg.norm(vis_mat[7])

        structured = {
            "raw_query": "pour eggs then stir soup",
            "query_variants": ["cooking soup", "pour eggs"],
            "entities": [],
            "events": [{"action": a} for a in actions],
            "temporal_constraints": [{"type": "sequence", "order": list(actions)}],
        }
        bm25 = _FakeBm25(rows)
        tcfg = TemporalConfig(min_visual_similarity=0.5, min_semantic_similarity=0.5)

        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.callback(LocalEventScorer._video_data.cache_clear)
            root = Path(directory)
            for v in range(1, 4):
                vid = f"L01_V{v:03d}"
                csv_lines = ["n,frame_idx,pts_time"] + [f"{f},{f * 10},{float(f)}" for f in range(1, 5)]
                (root / f"{vid}.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
                np.save(root / f"{vid}.npy", vis_mat[(v - 1) * 4:v * 4])

            with patch("kis.event_retrieval.video_csv_path", side_effect=lambda vid: root / f"{vid}.csv"), \
                 patch("kis.event_retrieval.video_clip_path", side_effect=lambda vid: root / f"{vid}.npy"):
                loop_enc = _LoopVisualEncoder(dim=8)
                loop_vis = _LoopVisualRetriever(rows, vis_mat)
                loop_sem = _LoopSemanticRetriever(rows, sem_mat)
                loop_diag = {}
                loop_res = solve_kis(
                    structured, loop_vis, loop_enc, bm25, loop_sem, None,
                    retrieval_top_k=6, rerank_top_k=0, result_top_k=6,
                    temporal_config=tcfg, temporal_as_auxiliary=True, diagnostics=loop_diag,
                )

                batch_enc = _BatchVisualEncoder(dim=8)
                batch_vis = _BatchVisualRetriever(rows, vis_mat)
                batch_sem = _BatchSemanticRetriever(rows, sem_mat)
                batch_diag = {}
                batch_res = solve_kis(
                    structured, batch_vis, batch_enc, bm25, batch_sem, None,
                    retrieval_top_k=6, rerank_top_k=0, result_top_k=6,
                    temporal_config=tcfg, temporal_as_auxiliary=True, diagnostics=batch_diag,
                )

        # Main frame-retrieval results parity.
        self.assertEqual([(r["video_id"], r["frame_id"]) for r in batch_res],
                         [(r["video_id"], r["frame_id"]) for r in loop_res])
        np.testing.assert_allclose([r["score"] for r in batch_res], [r["score"] for r in loop_res], atol=1e-5)

        # Temporal segment results parity.
        loop_temp = loop_diag["temporal_results"]
        batch_temp = batch_diag["temporal_results"]
        self.assertTrue(len(loop_temp) >= 2)
        self.assertEqual([(r["video_id"], r["frame_id"]) for r in batch_temp],
                         [(r["video_id"], r["frame_id"]) for r in loop_temp])
        np.testing.assert_allclose([r["score"] for r in batch_temp], [r["score"] for r in loop_temp], atol=1e-5)
        for b_seg, l_seg in zip(batch_temp, loop_temp):
            self.assertEqual(b_seg["temporal"]["status"], l_seg["temporal"]["status"])
            self.assertAlmostEqual(b_seg["temporal"]["coverage"], l_seg["temporal"]["coverage"], places=5)
            for b_ev, l_ev in zip(b_seg["temporal"]["events"], l_seg["temporal"]["events"]):
                self.assertEqual((b_ev["status"], b_ev["frame_id"]), (l_ev["status"], l_ev["frame_id"]))
                if l_ev["visual_similarity"] is not None:
                    self.assertAlmostEqual(b_ev["visual_similarity"], l_ev["visual_similarity"], places=5)
                if l_ev["semantic_similarity"] is not None:
                    self.assertAlmostEqual(b_ev["semantic_similarity"], l_ev["semantic_similarity"], places=5)

        # Verify priming batched unique visual queries + plan.actions in ONE first call.
        self.assertEqual(batch_enc.encode_texts_calls[0], ["cooking soup", "pour eggs", "stir soup"])
        self.assertEqual(batch_sem.encode_queries_calls[0], ["cooking soup", "pour eggs", "stir soup"])
        self.assertEqual(batch_enc.encode_text_calls, [])
        self.assertEqual(batch_vis.search_calls, 0)
        self.assertEqual(batch_sem.search_calls, 0)
        self.assertEqual(batch_sem.score_frames_calls, 0)
        self.assertEqual(batch_sem.score_frames_many_calls, 3)

    def test_spec_mocks_keep_loop_fallback(self):
        encoder = Mock(spec=["encode_text"], encode_text=Mock(return_value=[1.0, 0.0]))
        visual = Mock(spec=["search"], search=Mock(return_value=[{"video_id": "L01_V001", "frame_id": 10, "score": 0.9}]))
        bm25 = Mock(spec=["search_bm25"], search_bm25=Mock(return_value=[]))
        captions = Mock(spec=["search", "get_caption"], search=Mock(return_value=[]), get_caption=Mock(return_value=None))
        plan = build_event_plan({
            "raw_query": "a then b",
            "events": [{"action": "a"}, {"action": "b"}],
            "temporal_constraints": [{"type": "sequence", "order": ["a", "b"]}],
        })
        scorer = Mock(spec=["score"], score=Mock(side_effect=FileNotFoundError("skip")))
        diagnostics = {}
        retrieve_event_segments(plan, visual, encoder, bm25, captions, TemporalConfig(), diagnostics, scorer=scorer)
        self.assertEqual(encoder.encode_text.call_count, 2)
        self.assertEqual(visual.search.call_count, 2)
        self.assertEqual(captions.search.call_count, 2)


if __name__ == "__main__":
    unittest.main()
