import sys
import xml.etree.ElementTree as ET

EXPECTED = {
    "test_two_rank_rollback",
    "test_retention_after_rollback",
    "test_replay_versions_survive_retention",
    "test_failed_restore_preserves_restart_and_retry",
    "test_interrupted_archive_keeps_previous_run",
    "test_failed_explicit_load_does_not_archive",
    "test_fresh_folder_initial_load_then_restart_uses_new_run",
    "test_latest_explicit_and_automatic_resume_still_load",
    "test_load_only_does_not_archive",
    "test_remote_dcp_rollback_archives_with_fsspec",
    "test_repeated_rollback_preserves_each_archived_generation",
    "test_retention_protects_current_and_future_entries",
    "test_rollback_archives_incomplete_and_staging_entries",
    "test_rollback_archives_newer_checkpoints_and_skips_them_on_restart",
}


def build_report(events, output):
    import json

    suite = ET.Element('testsuite', name='rollback')
    phases = ('setup', 'call', 'teardown')
    failures = 0
    with open(events, 'rb') as stream:
        for index in range(len(EXPECTED) * 3):
            line = stream.readline(1024)
            if not line:
                break
            node, phase, outcome = json.loads(line)
            if phase != phases[index % 3] or outcome not in ('passed', 'failed', 'skipped'):
                raise ValueError('Invalid test phase or outcome')
            if phase == 'setup':
                current = node
                module, name = node.rsplit('::', 1)
                case = ET.SubElement(suite, 'testcase', classname=module, name=name)
            if node != current:
                raise ValueError('Test identity changed during execution')
            if outcome != 'passed':
                failures += 1
                ET.SubElement(case, 'failure', message=f'{phase}: {outcome}, see pytest.log')
        if stream.read(1):
            raise ValueError('Unexpected extra test events')
    suite.set('tests', str(len(suite)))
    suite.set('failures', str(failures))
    ET.ElementTree(suite).write(output, encoding='utf-8', xml_declaration=True)
    if len(suite) != len(EXPECTED) or phase != 'teardown':
        raise ValueError('Incomplete test lifecycle')


def main() -> int:
    if len(sys.argv) == 3:
        build_report(sys.argv[2], sys.argv[1])
    elif len(sys.argv) != 2:
        print("usage: check_junit.py <junit.xml> [events]", file=sys.stderr)
        return 2
    root = ET.parse(sys.argv[1]).getroot()
    cases = root.findall(".//testcase")
    names = {case.get("name") for case in cases}
    missing = sorted(EXPECTED - names)
    if missing:
        print(f"missing test cases: {missing}")
        return 1
    problems = []
    for case in cases:
        name = case.get("name")
        if case.find("failure") is not None:
            problems.append(f"{name}: failure")
        if case.find("error") is not None:
            problems.append(f"{name}: error")
        if case.find("skipped") is not None:
            problems.append(f"{name}: skipped")
    if problems:
        print("failed test cases:")
        for problem in problems:
            print(problem)
        return 1
    if len(names) < len(EXPECTED):
        print(f"incomplete test report: {len(names)} of {len(EXPECTED)} test cases")
        return 1
    print(f"ok: {len(cases)} test cases across {len(names)} methods")
    return 0


if __name__ == "__main__":
    sys.exit(main())
