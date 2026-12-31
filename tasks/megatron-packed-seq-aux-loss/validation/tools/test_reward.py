"""CPU controls for stale verifier output and atomic reward publication."""

from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from reward import publish, reset_reward


class RewardTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.verifier = self.root / "verifier"
        self.verifier.mkdir()
        self.json = self.verifier / "reward.json"
        self.txt = self.verifier / "reward.txt"

    def assert_default_reward(self):
        self.assertEqual(self.txt.read_text(), "0\n")
        self.assertEqual(self.json.read_text(), '{"reward": 0}\n')
        self.assertEqual(sorted(p.name for p in self.verifier.iterdir()), ["reward.json", "reward.txt"])
        self.assertEqual(self.txt.stat().st_mode & 0o777, 0o644)
        self.assertEqual(self.json.stat().st_mode & 0o777, 0o644)

    def test_fresh_verifier_defaults_to_zero_until_success(self):
        reset_reward(self.verifier)
        self.assert_default_reward()
        publish(self.verifier, 1)
        self.assertEqual(self.txt.read_text(), "1\n")
        self.assertEqual(self.json.read_text(), '{"reward": 1}\n')

    def test_stale_rewards_are_discarded(self):
        self.json.write_text('{"reward": 1}\n')
        self.txt.write_text("1\n")
        reset_reward(self.verifier)
        self.assert_default_reward()

    def test_directory_and_symlink_are_discarded_without_following_them(self):
        target = self.root / "outside"
        target.write_text("unchanged\n")
        self.json.symlink_to(target)
        self.txt.mkdir()
        (self.txt / "nested").touch()
        reset_reward(self.verifier)
        self.assert_default_reward()
        self.assertEqual(target.read_text(), "unchanged\n")


if __name__ == "__main__":
    unittest.main()
