"""Trusted stdlib-only completion check; never imports candidate packages."""
import sys
import xml.etree.ElementTree as ET

EXPECTED = {
    *(f"test_multiturn_prefixes_and_partial_pages[{eagle}-{page}]"
      for eagle in ("False", "True") for page in (1, 4, 16, 64)),
    *(f"test_interleaved_namespaces_and_mutable_queries[{eagle}]" for eagle in ("False", "True")),
    "test_recency_locking_and_eviction",
    *(f"test_exact_eviction[{eagle}-{page}]"
      for eagle in (False, True) for page in (1, 4, 16)),
    *(f'test_locked_branch_survives_split_and_sibling_eviction[{eagle}]'
      for eagle in ('False', 'True')),
    *(f"test_short_lookup_does_not_refresh_cached_prefix[{eagle}]" for eagle in ("False", "True")),
    *(f"test_disabled_and_reset[{eagle}]" for eagle in ("False", "True")),
    "test_query_buffers_are_not_retained",
    "test_real_allocator_reclaims_slots_after_lookup_and_eviction",
    "test_long_running_shared_pool",
    "test_retry_under_pressure",
    "test_allocation_shortfall_preserves_history",
    *(f"test_miss_does_not_allocate_for_unused_tail[{shared}-{page}]"
      for shared in (0, 8192) for page in (16, 64)),
    *(f"test_full_hit_fixed_depth_scaling[{page}-{op}]"
      for page in (1, 16) for op in ("match", "insert")),
    *(f"test_inserted_keys_do_not_alias_caller_buffers[{eagle}-{page}]"
      for eagle in ("False", "True") for page in (1, 4)),
    *(f"test_multiturn_insert_extends_and_splits[{eagle}-{page}]"
      for eagle in ("False", "True") for page in (1, 4, 16)),
}


def check(path):
    root = ET.parse(path).getroot()
    names = [node.get("name") for node in root.findall(".//testcase")]
    if len(names) != len(EXPECTED) or set(names) != EXPECTED:
        raise ValueError(f"Incomplete/duplicate report: expected {sorted(EXPECTED)}, got {names}")
    for kind in ("failure", "error", "skipped"):
        if root.findall(f".//{kind}"):
            raise ValueError(f"Report contains {kind}")
    print(f"All {len(EXPECTED)} required cases completed without failure or skips")


def build_report(events, output):
    import json

    suite = ET.Element('testsuite', name='prefix')
    phases = ('setup', 'call', 'teardown')
    phase = None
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


if __name__ == "__main__":
    if len(sys.argv) == 3:
        build_report(sys.argv[2], sys.argv[1])
    check(sys.argv[1])
