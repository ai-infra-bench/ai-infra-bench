"""Construction regression tests for the trusted JUnit completion gate."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

path = Path(__file__).resolve().parents[2] / "tests/check_junit.py"
spec = importlib.util.spec_from_file_location("completion", path)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class CompletionTests(unittest.TestCase):
    def report(self, names, marker=None):
        root = ET.Element("testsuites")
        suite = ET.SubElement(root, "testsuite")
        for name in names:
            node = ET.SubElement(suite, "testcase", name=name)
            if marker:
                ET.SubElement(node, marker)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.xml"
            ET.ElementTree(root).write(target)
            checker.check(target)

    def test_complete(self):
        self.report(sorted(checker.EXPECTED))

    def test_missing_empty_or_duplicate(self):
        names = sorted(checker.EXPECTED)
        for invalid in ([], names[:-1], names + [names[0]], names[:-1] + [names[0]]):
            with self.subTest(names=invalid), self.assertRaises(ValueError):
                self.report(invalid)

    def test_failed_errored_or_skipped(self):
        for marker in ("failure", "error", "skipped"):
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                self.report(sorted(checker.EXPECTED), marker)


if __name__ == "__main__":
    unittest.main()
