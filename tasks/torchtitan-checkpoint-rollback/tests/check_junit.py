"""Require exactly the complete root grader suite, with no failed or skipped tests."""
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


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: check_junit.py <junit.xml>')
    cases = ET.parse(sys.argv[1]).findall('.//testcase')
    names = {case.get('name') for case in cases}
    bad = [case.get('name') for case in cases if any(
        case.find(tag) is not None for tag in ('failure', 'error', 'skipped')
    )]
    if bad or names != EXPECTED or len(cases) != len(EXPECTED):
        print(f'{len(cases)} cases; missing={EXPECTED - names}, extra={names - EXPECTED}, unsuccessful={bad}')
        return 1
    print(f'ok: {len(cases)} test cases')
    return 0


if __name__ == '__main__':
    sys.exit(main())
