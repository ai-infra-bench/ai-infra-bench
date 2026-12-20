"""Run pytest in isolation, signalling normal completion separately from exit(0)."""
import json
import os
import sys


def run():
    import pytest

    # Keep stdlib and installed dependencies ahead of the frozen checkout.
    sys.path.extend([os.path.dirname(__file__), sys.argv[1]])

    class Events:
        def pytest_runtest_logreport(self, report):
            # unittest subtests also emit call events. Their failures already
            # affect pytest's exit status; emit one lifecycle per test method.
            if hasattr(report, 'context'):
                return
            print(json.dumps([report.nodeid, report.when, report.outcome]),
                  file=events, flush=True)

    with os.fdopen(3, 'w') as events:
        return pytest.main(sys.argv[2:], plugins=[Events()])


if __name__ == '__main__':
    sys.exit(42 if run() == 0 else 1)
