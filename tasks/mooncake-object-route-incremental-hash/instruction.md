Under sustained KV metadata growth in `mooncake-store`, `ObjectRoute` (`mooncake-store/include/metadata/object_route.h`) exhibits severe `BatchPut` tail-latency spikes exceeding 100 ms P99. Because `ObjectRoute` shards keys across 1024 stripes that each back their slot table with a standard hash map sharing the same load-factor trigger, uniform key hashing pushes all 1024 stripes across full-table rehash boundaries within a narrow window. Each rehash stalls concurrent readers and writers behind that stripe's exclusive `std::shared_mutex`, while uncached string hashing adds repeated per-lookup and rehash overhead.

Fix `ObjectRoute` so metadata growth and shrinkage stay bounded in single-operation and tail latency without synchronized cross-stripe rehash cliffs:

1. Preserve all public `ObjectRoute`, `Guard`, `KeySlot`, `SlotHandle`, `ReadCursor`, and `WriteCursor` APIs and concurrency semantics.
2. Guarantee strict address stability for both `KeySlot*` and `key().data()` across arbitrary table growth, shrinking, and bucket-array reallocation without moving non-movable `KeySlot` instances.
3. Preserve zero-allocation heterogeneous `std::string_view` lookups.
4. Reclaim sparse and empty bucket memory automatically when slots are released via `SlotHandle::reset()`.
5. Maintain OOM and exception safety: allocation failures during growth or shrinking must not lose keys, corrupt state, or block subsequent reads, erasures, or recovery once memory is available.
6. Replace blocking full-table rehashes with bounded incremental work per operation and stagger growth/shrink triggers across the 1024 stripes so resize waves do not cluster.

Offline C++20 headers and prebuilt dependencies live under `/opt/mooncake-deps`; run `/opt/mooncake-deps/bin/run-object-route-test.sh` to build and execute `mooncake-store/tests/object_route_test.cpp`.
