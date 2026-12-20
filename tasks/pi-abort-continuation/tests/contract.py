"""Independent expectations over public events, provider inputs and tool effects."""
from secrets import token_hex


def scenarios():
    def case(at, tools=0, steer=0, follow=0, mode="one-at-a-time", clear=None, extra=False, abort=True):
        return dict(key=token_hex(12), at=at, tools=tools, mode=mode, clear=clear,
                    steering=[token_hex(8) for _ in range(steer)],
                    follow=[token_hex(8) for _ in range(follow)],
                    extra=token_hex(8) if extra else None, resume=bool(at and abort), abort=abort)

    return {
        "tool continuation": case("prepare", 1),
        "steering reservation": case("prepare", 1, 1),
        "follow-up reservation": case("prepare", 0, 0, 1),
        "mixed FIFO": case("prepare", 1, 2, 2),
        "batch delivery": case("prepare", 0, 2, 2, "all"),
        "clear pending steering": case("prepare", 1, 2, 1, clear="steer"),
        "clear pending follow-ups": case("prepare", 0, 0, 2, "all", "follow", True),
        "clear and replace": case("prepare", 1, 2, 2, "all", "all", True),
        "discard all": case("prepare", 0, 1, 1, clear="all"),
        "new input during preparation": case("prepare", 1, 1, 1, extra=True),
        "turn listener": case("turn", 1, 1, 1),
        "stop hook": case("stop", 0, 0, 2),
        "late provider success": case("response", 0, 1, 1),
        "late response after successful write": case("second", 1, 1, 1),
        "late parallel success": case("parallel", 2, 1, 1),
        "clear steering without stopping": case("prepare", 1, 2, 1, clear="steer", extra=True, abort=False),
        "replace follow-up with steering": case("prepare", 0, 0, 2, "all", "follow", True, abort=False),
        "clear all without continuation": case("prepare", 0, 1, 1, clear="all", abort=False),
        "normal FIFO": case(None, 1, 2, 2),
        "normal batches": case(None, 0, 2, 2, "all"),
    }


def check(case, result):
    key = case["key"]
    if "error" in result:
        return ["Agent operation failed: " + result["error"]]
    if result["key"] != key or result["held"] is not bool(case["at"]):
        return ["missing scenario or barrier"]
    steering = [] if case["clear"] in ("steer", "all") else list(case["steering"])
    follow = [] if case["clear"] in ("follow", "all") else case["follow"]
    if case["extra"]:
        steering.append(case["extra"])
    ids = [key + str(i) for i in range(case["tools"])]
    requests = [[key]]
    # The second provider call already owns the completed tool result.
    # Queue input only once that request is in flight.
    if case["at"] == "second":
        requests.append([key])
    boundary = len(requests)
    for queue in (steering, follow):
        if queue:
            batches = [queue] if case["mode"] == "all" else [[m] for m in queue]
            for batch in batches:
                requests.append(requests[-1] + batch)
        elif queue is steering and ids:
            requests.append([key])
    errors = []
    if case["at"] == "prepare" and result.get("queuedAtBarrier") is not bool(case["steering"] or case["follow"]):
        errors.append("queue visibility during preparation")
    for phase in ("before", "after"):
        state = result[phase]
        stopped = phase == "before" and case["resume"]
        expected = requests[:boundary] if stopped else requests
        runs = 1 + int(case["resume"] and phase == "after" and len(requests) > boundary)
        events = state["events"]
        checks = {
            "provider contexts": state["requests"] == expected,
            "transcript": state["users"] == state["delivered"] == expected[-1],
            "pending input": state["queued"] is bool(stopped and (steering or follow)),
            "side effects": sorted(state["effects"]) == sorted(ids),
            "successful results": state["results"] == [[i, False, i] for i in ids],
            "turns": events.count("turn_start") == events.count("turn_end") == len(expected),
            "settlement": state["idle"] and events[-1:] == ["agent_end"]
                          and events.count("agent_start") == events.count("agent_end") == runs,
        }
        errors.extend(f"{phase}: {name}" for name, ok in checks.items() if not ok)
    return errors
