import sys
import xml.etree.ElementTree as ET

try:
    root = ET.parse(sys.argv[1]).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    cases = [case for suite in suites for case in suite.findall("testcase")]
    assert len(cases) == 91, len(cases)
    assert all(not list(case) for case in cases)
except (AssertionError, ET.ParseError, OSError, IndexError) as exc:
    print(f"Incomplete verifier result: {exc}", file=sys.stderr)
    sys.exit(1)
