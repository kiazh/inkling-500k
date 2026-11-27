import tempfile
import unittest
from pathlib import Path

from scripts.parse_progress import parse

LOG = """\
0.10.000 I slot print_timing: id 0 | task 0 | prompt processing, n_tokens = 2048, progress = 0.06, t = 50.00 s / 40.96 tokens per second
1.60.000 I slot print_timing: id 0 | task 0 | prompt processing, n_tokens = 4096, progress = 0.12, t = 110.00 s / 37.24 tokens per second
1.70.000 I slot print_timing: id 0 | task 0 | n_gen = 32, tg = 19.50 t/s, tg_3s = 19.60 t/s
"""


class ProgressTests(unittest.TestCase):
    def test_depth_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "server.log"
            path.write_text(LOG, encoding="utf-8")
            parsed = parse(path)
        self.assertEqual(len(parsed["prompt"]), 2)
        self.assertEqual(len(parsed["decode"]), 1)
        second = parsed["prompt"][1]
        self.assertEqual(second["tokens"], 4096)
        self.assertEqual(second["delta_tokens"], 2048)
        self.assertAlmostEqual(second["delta_s"], 60.0)
        self.assertAlmostEqual(second["instant_tok_s"], 34.133, places=3)


if __name__ == "__main__":
    unittest.main()
