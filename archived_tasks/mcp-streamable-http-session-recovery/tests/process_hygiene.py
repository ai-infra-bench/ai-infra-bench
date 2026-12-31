"""Stop candidate processes, including workers whose group leader exited."""
import os

from verifier_lib import terminate_agent_processes


def stop_user_processes(uid):
    if os.geteuid() != 0 or uid == 0:
        raise RuntimeError('candidate cleanup requires root and a non-root candidate UID')
    terminate_agent_processes(uid, max_rounds=500, sleep_sec=0.01)
