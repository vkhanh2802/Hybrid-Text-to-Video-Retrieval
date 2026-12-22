import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class BM25PostingsTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
