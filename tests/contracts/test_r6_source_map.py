import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
R6 = ROOT / "docs" / "implementation" / "0.1.0" / "R6"


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


class R6SourceMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = (R6 / "SOURCE_MAP.md").read_text(encoding="utf-8")

    def test_open_and_merged_examples_match_git_ancestry(self):
        merged = "f2c81cf5dfff122d3b5f4854d2554971a83f3648"
        opened = "62a2f60ea854b2b6929bfba41f72418d58a14b1f"
        base = "b6284cb2f256845c89157672deaf5297f89455cb"
        self.assertEqual(git("merge-base", "--is-ancestor", merged, base).returncode, 0)
        self.assertEqual(git("merge-base", "--is-ancestor", opened, base).returncode, 1)
        self.assertIn("MERGED", self.document)
        self.assertIn("OPEN", self.document)
        self.assertIn("实际漂移为 0", self.document)

    def test_drift_case_is_explicit_and_fail_closed(self):
        self.assertIn("DRIFT", self.document)
        self.assertIn("假设任一远端 HEAD 变为其他 SHA", self.document)
        self.assertIn("不得静默改用新 HEAD", self.document)
        self.assertIn("来源 HEAD 漂移时重新审 diff", self.document)

    def test_all_source_pins_resolve_to_exact_commits(self):
        sources = (R6 / "sources.md").read_text(encoding="utf-8")
        pr_lines = [line for line in sources.splitlines() if "xModel-Ext/pull/" in line]
        pins = [pin for line in pr_lines for pin in re.findall(r"@ ([0-9a-f]{40})", line)]
        self.assertEqual(len(pins), 6)
        for pin in pins:
            with self.subTest(pin=pin):
                self.assertEqual(git("cat-file", "-e", pin + "^{commit}").returncode, 0)
                self.assertIn(pin, self.document)

    def test_research_scripts_are_not_product_execution_path(self):
        self.assertIn("禁止搬入外部训练脚本作为产品执行器", self.document)
        self.assertIn("真实 R6 训练必须从平台计划与适配器启动", self.document)
        self.assertIn("研究预览 HTML/脚本不进入生产", self.document)


if __name__ == "__main__":
    unittest.main()
