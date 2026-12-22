#include "server-queue.h"
#include "server-slot-sched.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

static void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void require_eq(int64_t expected, int64_t actual, const char * msg) {
    if (expected != actual) {
        std::fprintf(stderr, "FAIL: %s (expected=%lld, actual=%lld)\n",
                     msg, (long long) expected, (long long) actual);
        std::exit(1);
    }
}

static void require_vec_eq(const std::vector<int> & expected, const std::vector<int> & actual, const char * msg) {
    if (expected != actual) {
        std::fprintf(stderr, "FAIL: %s\n  expected:", msg);
        for (int v : expected) std::fprintf(stderr, " %d", v);
        std::fprintf(stderr, "\n  actual:  ");
        for (int v : actual) std::fprintf(stderr, " %d", v);
        std::fprintf(stderr, "\n");
        std::exit(1);
    }
}

static server_prompt make_prompt(int n_tokens) {
    server_prompt p;
    if (n_tokens > 0) {
        p.tokens = server_tokens(llama_tokens(n_tokens, 1), false);
    }
    return p;
}

static server_slot_info make_slot(
    int id,
    const server_task * task,
    server_prompt * prompt,
    bool is_processing = true,
    bool is_running = true,
    bool is_paused = false
) {
    server_slot_info s;
    s.id = id;
    s.task = task;
    s.prompt = prompt;
    s.is_processing = is_processing;
    s.is_running = is_running;
    s.is_paused = is_paused;
    s.is_alora = false;
    s.is_text_only = true;
    s.audio_wait = false;
    s.preempt_epoch = 0;
    s.n_preempt_tokens = 0;
    return s;
}

static void test_select_pause_gating() {
    server_prompt prompt;
    server_slot_sched sched;

    std::vector<server_slot_info> slots(3);
    for (int i = 0; i < 3; ++i) {
        slots[i].id = i;
        slots[i].prompt = &prompt;
        slots[i].is_processing = i > 0;
        slots[i].is_running = i > 0;
    }

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    require_eq(0, sched.select(slots, task, {}, nullptr).id_slot, "idle slot picked when none paused");

    slots[2].is_paused = true;
    slots[2].is_running = false;
    require_eq(-1, sched.select(slots, task, {}, nullptr).id_slot, "wildcard request blocked when a slot is paused");

    task.id_slot = 0;
    require_eq(-1, sched.select(slots, task, {}, nullptr).id_slot, "pinned idle slot request blocked when a slot is paused");

    task.id_slot = 1;
    require_eq(-1, sched.select(slots, task, {}, nullptr).id_slot, "pinned busy slot request blocked when a slot is paused");

    task.id_slot = -1;
    slots[2].is_paused = false;
    slots[2].is_running = true;
    require_eq(0, sched.select(slots, task, {}, nullptr).id_slot, "idle slot picked again after pause clears");
}

static std::vector<int> run_deferred_case(const std::vector<std::pair<int, int>> & tasks, const std::vector<int> & wake_slots, int defer_rounds) {
    server_queue queue;
    std::vector<int> order;
    int n_updates = 0;

    queue.on_new_task([&](server_task && task, bool) {
        if (n_updates < defer_rounds) {
            queue.defer(std::move(task));
        } else {
            order.push_back(task.id);
        }
        return true;
    });

    queue.on_update_slots([&]() {
        n_updates++;
        if (n_updates <= defer_rounds) {
            for (int slot_id : wake_slots) {
                queue.pop_deferred_tasks(slot_id);
            }
        } else {
            queue.terminate();
        }
    });

    for (const auto & kv : tasks) {
        server_task t(SERVER_TASK_TYPE_COMPLETION);
        t.id = kv.first;
        t.id_slot = kv.second;
        queue.post(std::move(t));
    }

    queue.start_loop();
    return order;
}

static void test_pop_deferred_tasks_order() {
    // Multi-round wake preserving arrival order with single slot match moved first
    require_vec_eq(
        {3, 0, 1, 2, 4},
        run_deferred_case({{0, -1}, {1, -1}, {2, -1}, {3, 0}, {4, -1}}, {0, 1}, 2),
        "single matching task moved first, remaining order preserved across multiple wakes"
    );

    // Multiple tasks targeting the same slot: ONLY the FIRST matching task moves ahead
    require_vec_eq(
        {10, 12, 11, 13},
        run_deferred_case({{12, -1}, {10, 2}, {11, -1}, {13, 2}}, {2}, 1),
        "only first task matching released slot promoted, rest preserve arrival order"
    );

    // No matching slot: pure FIFO arrival order preserved
    require_vec_eq(
        {20, 21, 22, 23},
        run_deferred_case({{20, -1}, {21, 5}, {22, -1}, {23, 6}}, {0}, 2),
        "no matching slot preserves pure FIFO order"
    );

    // Empty deferred queue wake is safe
    {
        server_queue q;
        q.on_update_slots([&]() {
            q.pop_deferred_tasks(0);
            q.terminate();
        });
        q.start_loop();
    }
}

static void test_select_preempt_victim() {
    server_slot_sched sched;

    // Picks newest eligible request (largest task->id), not oldest or largest prompt
    {
        server_task t0(SERVER_TASK_TYPE_COMPLETION); t0.id = 10;
        server_task t1(SERVER_TASK_TYPE_COMPLETION); t1.id = 30;
        server_task t2(SERVER_TASK_TYPE_COMPLETION); t2.id = 20;
        server_prompt p0 = make_prompt(100);
        server_prompt p1 = make_prompt(10);
        server_prompt p2 = make_prompt(50);

        std::vector<server_slot_info> slots = {
            make_slot(0, &t0, &p0),
            make_slot(1, &t1, &p1),
            make_slot(2, &t2, &p2),
        };
        require_eq(1, sched.select_preempt_victim(slots, 0, {0, 0, 0}), "picks newest eligible task->id");
    }

    // Accounts for n_undecoded: skip slot with zero decoded cells
    {
        server_task t0(SERVER_TASK_TYPE_COMPLETION); t0.id = 10;
        server_task t1(SERVER_TASK_TYPE_COMPLETION); t1.id = 99;
        server_prompt p0 = make_prompt(20);
        server_prompt p1 = make_prompt(8);

        std::vector<server_slot_info> slots = {
            make_slot(0, &t0, &p0),
            make_slot(1, &t1, &p1),
        };
        require_eq(0, sched.select_preempt_victim(slots, 1, {0, 8}), "skips slot whose tokens are all undecoded");
    }

    // Skips all ineligible task categories
    {
        server_task t_ok(SERVER_TASK_TYPE_COMPLETION);       t_ok.id = 1;
        server_task t_emb(SERVER_TASK_TYPE_EMBEDDING);       t_emb.id = 100;
        server_task t_rnk(SERVER_TASK_TYPE_RERANK);          t_rnk.id = 101;
        server_task t_tts(SERVER_TASK_TYPE_TTS);             t_tts.id = 102;
        server_task t_rt(SERVER_TASK_TYPE_REALTIME);         t_rt.id = 103;
        server_task t_par(SERVER_TASK_TYPE_COMPLETION);      t_par.id = 104;
        t_par.child_tasks.push_back(server_task(SERVER_TASK_TYPE_COMPLETION));
        server_task t_chd(SERVER_TASK_TYPE_COMPLETION);      t_chd.id = 105; t_chd.id_parent = 104;
        server_task t_shr(SERVER_TASK_TYPE_COMPLETION);      t_shr.id = 106; t_shr.n_tokens_shared = 16;
        server_task t_alora(SERVER_TASK_TYPE_COMPLETION);    t_alora.id = 107;
        server_task t_mm(SERVER_TASK_TYPE_COMPLETION);       t_mm.id = 108;
        server_task t_idle_st(SERVER_TASK_TYPE_COMPLETION);  t_idle_st.id = 109;
        server_task t_p0(SERVER_TASK_TYPE_COMPLETION);       t_p0.id = 110;

        server_prompt p = make_prompt(16);
        server_prompt p_empty = make_prompt(0);

        auto s_ok = make_slot(0, &t_ok, &p);
        auto s_emb = make_slot(1, &t_emb, &p);
        auto s_rnk = make_slot(2, &t_rnk, &p);
        auto s_tts = make_slot(3, &t_tts, &p);
        auto s_rt = make_slot(4, &t_rt, &p);
        auto s_par = make_slot(5, &t_par, &p);
        auto s_chd = make_slot(6, &t_chd, &p);
        auto s_shr = make_slot(7, &t_shr, &p);
        auto s_alora = make_slot(8, &t_alora, &p); s_alora.is_alora = true;
        auto s_mm = make_slot(9, &t_mm, &p); s_mm.is_text_only = false;
        auto s_not_run = make_slot(10, &t_idle_st, &p, true, false, false);
        auto s_paused_empty = make_slot(11, &t_p0, &p_empty, true, false, true);
        auto s_null_task = make_slot(12, nullptr, &p);
        auto s_idle = make_slot(13, &t_mm, &p, false, false, false);

        std::vector<server_slot_info> slots = {
            s_ok, s_emb, s_rnk, s_tts, s_rt, s_par, s_chd, s_shr,
            s_alora, s_mm, s_not_run, s_paused_empty, s_null_task, s_idle
        };
        std::vector<int32_t> undec(slots.size(), 0);
        require_eq(0, sched.select_preempt_victim(slots, 5, undec), "all ineligible categories skipped");
    }

    // Actively recomputing paused slot (is_paused && n_cached > 0) IS eligible
    {
        server_task t0(SERVER_TASK_TYPE_COMPLETION); t0.id = 5;
        server_task t1(SERVER_TASK_TYPE_COMPLETION); t1.id = 50;
        server_prompt p = make_prompt(12);

        std::vector<server_slot_info> slots = {
            make_slot(0, &t0, &p, true, true, false),
            make_slot(1, &t1, &p, true, false, true),
        };
        require_eq(1, sched.select_preempt_victim(slots, 0, {0, 0}), "recomputing paused slot is eligible victim");
    }

    // Solo-livelock guards
    {
        server_task t_solo(SERVER_TASK_TYPE_COMPLETION); t_solo.id = 1;
        server_prompt p = make_prompt(20);
        server_prompt p_empty = make_prompt(0);

        // Alone -> -1
        require_eq(-1, sched.select_preempt_victim({ make_slot(0, &t_solo, &p) }, 0, {0}),
                   "sole failing eligible slot returns -1 when alone");

        // Sole eligible slot != id_failed -> allowed
        require_eq(0, sched.select_preempt_victim({ make_slot(0, &t_solo, &p) }, 1, {0}),
                   "sole eligible slot returned when it is not id_failed");

        // Non-releasing companions (TTS, REALTIME, audio_wait, unstarted paused) -> -1
        server_task t_tts(SERVER_TASK_TYPE_TTS); t_tts.id = 2;
        server_task t_rt(SERVER_TASK_TYPE_REALTIME); t_rt.id = 3;
        server_task t_aw(SERVER_TASK_TYPE_COMPLETION); t_aw.id = 4;
        server_task t_pu(SERVER_TASK_TYPE_COMPLETION); t_pu.id = 5;
        auto s_aw = make_slot(2, &t_aw, &p); s_aw.audio_wait = true; s_aw.is_alora = true;
        auto s_pu = make_slot(3, &t_pu, &p_empty, true, false, true);
        require_eq(-1, sched.select_preempt_victim({
            make_slot(0, &t_solo, &p),
            make_slot(1, &t_tts, &p),
            make_slot(4, &t_rt, &p),
            s_aw,
            s_pu,
        }, 0, {0, 0, 0, 0, 0}), "solo failing slot does not wait on non-releasing slots");

        // Releasing non-preemptable companion (e.g. aLoRA or parent group) -> allowed to pause self
        server_task t_alora(SERVER_TASK_TYPE_COMPLETION); t_alora.id = 6;
        auto s_alora = make_slot(1, &t_alora, &p); s_alora.is_alora = true;
        require_eq(0, sched.select_preempt_victim({
            make_slot(0, &t_solo, &p),
            s_alora,
        }, 0, {0, 0}), "solo failing slot pauses to wait for releasing non-preemptable slot");
    }
}

static void test_can_resume() {
    server_slot_sched sched;
    server_task t0(SERVER_TASK_TYPE_COMPLETION); t0.id = 1;
    server_task t1(SERVER_TASK_TYPE_COMPLETION); t1.id = 2;
    server_task t2(SERVER_TASK_TYPE_COMPLETION); t2.id = 3;
    server_task t_tts(SERVER_TASK_TYPE_TTS); t_tts.id = 4;
    server_task t_rt(SERVER_TASK_TYPE_REALTIME); t_rt.id = 5;

    server_prompt p_empty = make_prompt(0);
    server_prompt p_10 = make_prompt(10);
    server_prompt p_50 = make_prompt(50);

    // Already recomputing -> always true even on same epoch and full cache
    {
        auto s0 = make_slot(0, &t0, &p_10, true, false, true);
        s0.preempt_epoch = 7;
        s0.n_preempt_tokens = 200;
        auto s1 = make_slot(1, &t1, &p_50);
        require(sched.can_resume({s0, s1}, 0, 7, 100), "recomputing paused slot always resumes");
    }

    // No other cell-releasing slot -> resumes immediately even on same epoch
    {
        auto s0 = make_slot(0, &t0, &p_empty, true, false, true);
        s0.preempt_epoch = 7;
        s0.n_preempt_tokens = 80;
        auto s_idle = make_slot(1, &t1, &p_50, false, false, false);
        auto s_tts = make_slot(2, &t_tts, &p_50);
        auto s_rt = make_slot(3, &t_rt, &p_50);
        auto s_aw = make_slot(4, &t2, &p_50); s_aw.audio_wait = true;
        require(sched.can_resume({s0, s_idle, s_tts, s_rt, s_aw}, 0, 7, 20),
                "paused slot resumes immediately when no other slot can release cells");
    }

    // Same epoch with another releasing slot -> false even with ample headroom
    {
        auto s0 = make_slot(0, &t0, &p_empty, true, false, true);
        s0.preempt_epoch = 5;
        s0.n_preempt_tokens = 20;
        auto s1 = make_slot(1, &t1, &p_10);
        require(!sched.can_resume({s0, s1}, 0, 5, 1000),
                "same release epoch blocks resume when another slot can release cells");
    }

    // Exact headroom boundary: (10+1) + (20+1) = 32
    {
        auto s0 = make_slot(0, &t0, &p_empty, true, false, true);
        s0.preempt_epoch = 5;
        s0.n_preempt_tokens = 20;
        auto s1 = make_slot(1, &t1, &p_10);
        require(sched.can_resume({s0, s1}, 0, 6, 32), "exact headroom boundary allows resume");
        require(!sched.can_resume({s0, s1}, 0, 6, 31), "one cell short blocks resume");
    }

    // Another paused slot counts its n_preempt_tokens + 1 (not prompt->n_tokens() + 1)
    {
        auto s0 = make_slot(0, &t0, &p_empty, true, false, true);
        s0.preempt_epoch = 1;
        s0.n_preempt_tokens = 20;
        auto s1 = make_slot(1, &t1, &p_10, true, false, true);
        s1.n_preempt_tokens = 40;
        // needs (20+1) + (40+1) = 62
        require(sched.can_resume({s0, s1}, 0, 2, 62), "counts other paused slot by n_preempt_tokens + 1 (fit)");
        require(!sched.can_resume({s0, s1}, 0, 2, 61), "counts other paused slot by n_preempt_tokens + 1 (short)");
    }

    // Overflow safety: sum exceeds INT32_MAX without wrapping negative
    {
        const int32_t half = std::numeric_limits<int32_t>::max() / 2 + 100;
        auto s0 = make_slot(0, &t0, &p_empty, true, false, true);
        s0.preempt_epoch = 1;
        s0.n_preempt_tokens = half;
        auto s1 = make_slot(1, &t1, &p_10, true, false, true);
        s1.n_preempt_tokens = half;
        require(!sched.can_resume({s0, s1}, 0, 2, std::numeric_limits<int32_t>::max()),
                "overflow-safe headroom check rejects sum > INT32_MAX");
    }
}

int main() {
    test_select_pause_gating();
    test_pop_deferred_tasks_order();
    test_select_preempt_victim();
    test_can_resume();
    std::printf("ALL HIDDEN KV-PREEMPT COMPONENT TESTS PASSED\n");
    return 0;
}
