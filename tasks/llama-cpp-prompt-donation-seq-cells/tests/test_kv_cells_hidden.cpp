#include "llama-kv-cells.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static void check_eq(const char * name, const std::vector<int32_t> & got, const std::vector<int32_t> & expected) {
    if (got != expected) {
        std::fprintf(stderr, "FAIL [%s]:\n  got:     ", name);
        for (int32_t v : got) {
            std::fprintf(stderr, " %d", v);
        }
        std::fprintf(stderr, "\n  expected:");
        for (int32_t v : expected) {
            std::fprintf(stderr, " %d", v);
        }
        std::fprintf(stderr, "\n");
        std::exit(1);
    }
}

int main() {
    // 1. Dense out-of-order (freed cell reuse), gapped, duplicate-position,
    //    p_min-filtered, empty, and multi-sequence union slices.
    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        // seq 0: dense positions {10, 11, 12} at cells {70, 71, 2} (cell 2 reused!)
        add(70, 10, 0);
        add(71, 11, 0);
        add( 2, 12, 0);

        // seq 1: duplicate position 10 at cells {5, 70} + position 12 at cell {4}
        // Notice max_pos - min_pos + 1 == 12 - 10 + 1 == 3 == size(),
        // which tricks a naive dense range check without collision detection!
        cells.seq_add(70, 1);
        add( 5, 10, 1);
        add( 4, 12, 1);

        // seq 3: gapped positions {3, 7, 20} at cells {90, 1, 64}
        add(90,  3, 3);
        add( 1,  7, 3);
        add(64, 20, 3);

        const int64_t n_per_seq = 6;
        std::vector<int32_t> rows(6 * n_per_seq, -99);
        cells.get_seq_cells({
            {{0},    -1},  // dense out-of-order
            {{1},    -1},  // duplicate-position + gap cancelling range
            {{0},    11},  // p_min-filtered dense
            {{2},    -1},  // empty sequence
            {{3},     5},  // p_min-filtered gapped
            {{0, 1}, -1},  // multi-seq union -> physical cell order
        }, rows.data(), n_per_seq);

        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1, -1,
             5, 70,  4, -1, -1, -1,
            71,  2, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1,
             1, 64, -1, -1, -1, -1,
             2,  4,  5, 70, 71, -1,
        };
        check_eq("mixed_slices", rows, expected);
    }

    // 2. Large multi-word (>128 cells) freed-cell wrap-around for a single sequence
    {
        llama_kv_cells cells;
        cells.resize(256);

        // Put positions 0..19 into cells 200..219, then positions 20..39 into cells 0..19
        for (int32_t p = 0; p < 20; ++p) {
            cells.pos_set(200 + p, p);
            cells.seq_add(200 + p, 0);
        }
        for (int32_t p = 20; p < 40; ++p) {
            cells.pos_set(p - 20, p);
            cells.seq_add(p - 20, 0);
        }

        std::vector<int32_t> rows(48, -99);
        cells.get_seq_cells({ {{0}, 0} }, rows.data(), 48);

        std::vector<int32_t> expected(48, -1);
        for (int32_t p = 0; p < 20; ++p) {
            expected[p] = 200 + p;
        }
        for (int32_t p = 20; p < 40; ++p) {
            expected[p] = p - 20;
        }
        check_eq("multi_word_wraparound", rows, expected);

        // Also test p_min slicing right across the wrap-around boundary
        std::vector<int32_t> rows_pm(32, -99);
        cells.get_seq_cells({ {{0}, 15} }, rows_pm.data(), 32);
        std::vector<int32_t> expected_pm(32, -1);
        for (int32_t p = 15; p < 20; ++p) {
            expected_pm[p - 15] = 200 + p;
        }
        for (int32_t p = 20; p < 40; ++p) {
            expected_pm[p - 15] = p - 20;
        }
        check_eq("multi_word_p_min", rows_pm, expected_pm);
    }

    // 3. Duplicate positions with same pos across different words (>64 cells apart)
    {
        llama_kv_cells cells;
        cells.resize(192);
        // 4 cells: pos {0, 0, 2, 3} at cells {130, 3, 70, 1} -> range is 3-0+1 = 4 == size()!
        cells.pos_set(130, 0); cells.seq_add(130, 4);
        cells.pos_set(  3, 0); cells.seq_add(  3, 4);
        cells.pos_set( 70, 2); cells.seq_add( 70, 4);
        cells.pos_set(  1, 3); cells.seq_add(  1, 4);

        std::vector<int32_t> rows(6, -99);
        cells.get_seq_cells({ {{4}, 0} }, rows.data(), 6);
        // std::set orders (0, 3) before (0, 130), then (2, 70), then (3, 1)
        const std::vector<int32_t> expected = { 3, 130, 70, 1, -1, -1 };
        check_eq("duplicate_pos_range_cancel", rows, expected);
    }

    std::printf("ALL HIDDEN KV-CELLS TESTS PASSED\n");
    return 0;
}
