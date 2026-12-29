"""Unprivileged entry point. Return 42 only after the requested suite returns."""
import json
import os
import sys


def run():
    # Isolated mode ignores user site and PYTHONPATH. Installed dependencies
    # and the verifier helpers precede the frozen submission.
    sys.path.extend([os.path.dirname(__file__), sys.argv.pop(1)])
    if sys.argv[1] == 'benchmark':
        import benchmark_prefix
        del sys.argv[1]
        benchmark_prefix.main()
        return 0

    import pytest

    class Events:
        def pytest_runtest_logreport(self, report):
            event = [report.nodeid, report.when, report.outcome]
            print(json.dumps(event), file=events, flush=True)

    with os.fdopen(int(sys.argv[2]), 'w') as events:
        return pytest.main(sys.argv[3:], plugins=[Events()])


if __name__ == '__main__':
    rc = run()
    sys.exit(42 if rc == 0 else 1)
