import re
import subprocess
import sys
import unittest
from pathlib import Path
from urllib.parse import unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


class DocumentationTests(unittest.TestCase):
    def test_markdown_local_links_resolve(self):
        for markdown in ROOT.rglob("*.md"):
            for target in LINK.findall(markdown.read_text(encoding="utf-8")):
                parsed = urlparse(target)
                if parsed.scheme or target.startswith("#"):
                    continue
                relative = unquote(parsed.path)
                if not relative:
                    continue
                with self.subTest(file=markdown.relative_to(ROOT), target=target):
                    self.assertTrue((markdown.parent / relative).resolve().exists())

    def test_documented_command_line_programs_show_help(self):
        for script in ("prepare_dataset.py", "recognize.py", "analysis.py", "evaluation.py", "train_recognizer.py",
                       "-m experiments.scale_training", "scripts/verify_gpu_runtime.py"):
            command = [sys.executable, *script.split(), "--help"]
            with self.subTest(script=script):
                result = subprocess.run(command, cwd=ROOT,
                                        text=True, capture_output=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
