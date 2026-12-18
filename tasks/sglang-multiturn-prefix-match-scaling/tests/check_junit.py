"""Trusted stdlib-only completion check; never imports candidate packages."""
import sys
import xml.etree.ElementTree as ET

EXPECTED = {
    *(f"test_multiturn_prefixes_and_partial_pages[{eagle}-{page}]"
      for eagle in ("False", "True") for page in (1, 4, 16, 64)),
    *(f"test_interleaved_namespaces_and_mutable_queries[{eagle}]" for eagle in ("False", "True")),
    "test_recency_locking_and_eviction",
    *(f"test_short_lookup_does_not_refresh_cached_prefix[{eagle}]" for eagle in ("False", "True")),
    *(f"test_disabled_and_reset[{eagle}]" for eagle in ("False", "True")),
    "test_query_buffers_are_not_retained",
    "test_real_allocator_reclaims_slots_after_lookup_and_eviction",
    *(f"test_first_page_miss_does_not_allocate_for_unused_tail[{page}]"
      for page in (16, 64)),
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


if __name__ == "__main__":
    check(sys.argv[1])
