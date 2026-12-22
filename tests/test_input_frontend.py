from pathlib import Path
import re
import shutil
import subprocess
import unittest

from kis.media_query import MAX_IMAGE_BYTES, MAX_VIDEO_BYTES
from kis.paths import KIS_ROOT


class FrontendMarkupTest(unittest.TestCase):
    def test_every_selector_in_the_script_exists_in_the_page(self):
        html = (KIS_ROOT / "web/index.html").read_text(encoding="utf-8")
        script = (KIS_ROOT / "web/app.js").read_text(encoding="utf-8")
        ids = set(re.findall(r'querySelector\("#([\w-]+)"\)', script))
        self.assertGreater(len(ids), 20)
        self.assertEqual(ids - set(re.findall(r'id="([\w-]+)"', html)), set())

    def test_upload_limits_match_the_server(self):
        script = (KIS_ROOT / "web/app.js").read_text(encoding="utf-8")
        limits = [int(value) * 1024 * 1024 for value in re.findall(r"maxBytes: (\d+) \* MiB", script)]
        self.assertEqual(limits, [MAX_IMAGE_BYTES, MAX_VIDEO_BYTES])


@unittest.skipUnless(shutil.which("node"), "requires Node for frontend interaction tests")
class FrontendInputsTest(unittest.TestCase):
    def test_scenarios(self):
        harness = Path(__file__).with_name("frontend_input_harness.cjs")
        for scenario in ("text", "image", "video", "error", "two-hundred", "images", "auxiliary-temporal",
                         "vlm-off", "similar", "planner"):
            with self.subTest(scenario):
                result = subprocess.run([shutil.which("node"), str(harness), str(KIS_ROOT / "web/app.js"), scenario],
                                        capture_output=True, text=True, encoding="utf-8", timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
