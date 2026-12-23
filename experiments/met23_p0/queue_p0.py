"""Reviewed P0 ready queue only. No provider access."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Job:
    key: str
    lane: str
    needs: tuple = ()
    priority: int = 10


def p0():
    # One provider job per platform at a time. CPU validates common Kaggle entry first.
    return (
        Job("ledger", "control"),
        Job("assets.A", "io"),
        Job("assets.B", "io"),
        Job("kg.cpu", "kaggle", ("ledger",)),
        Job("kg.gpu", "kaggle", ("kg.cpu",)),
        Job("native.A", "cpu", ("assets.A",)),
        Job("native.B", "cpu", ("assets.B",)),
        Job("rp.cpu", "runpod", ("ledger", "native.A", "native.B")),
        Job("rp.gpu", "runpod", ("rp.cpu",)),
        Job("compare", "control", ("kg.gpu", "rp.gpu")),
    )


def ready(jobs, states, slots):
    """Only independently verified outputs unblock consumers. Unknown leases hold a slot."""
    capacity = dict(slots)
    if set(states) - {j.key for j in jobs}:
        raise ValueError("task identity")
    for j in jobs:
        state = states.get(j.key, "pending")
        if state in (
            "claimed",
            "submitted",
            "queued",
            "running",
            "verifying",
            "unknown",
        ):
            capacity[j.lane] = capacity.get(j.lane, 0) - 1
        elif state not in ("pending", "verified", "failed", "blocked"):
            raise ValueError("unknown status")
    for j in sorted(jobs, key=lambda j: j.priority):
        if capacity.get(j.lane, 0) <= 0 or states.get(j.key, "pending") != "pending":
            continue
        if all(states.get(k) == "verified" for k in j.needs):
            capacity[j.lane] -= 1
            yield j


def allowed(job, gate):
    # Missing facts deny a reservation. Budget in integral seconds and micro-USD.
    if job.lane != "kaggle":
        return False
    if not all(
        gate.get(k) is True
        for k in ("pinned", "reconciled", "lease_ok", "inputs_ready", "watchdog")
    ):
        return False

    def integer(*keys):
        return all(type(gate.get(k)) is int and gate[k] >= 0 for k in keys)

    if not integer("prior", "seconds") or not gate["seconds"]:
        return False
    remaining = gate["prior"] + gate["seconds"]
    if not (
        210 < gate["seconds"]
        and 0 < gate["prior"]
        and remaining <= 2700
        and gate.get("terminal") == "ERROR"
        and integer("attempt")
        and 2 <= gate["attempt"] <= 4
        and re.fullmatch("[a-f0-9]{64}", gate.get("plan", "") or "")
    ):
        return False
    return job.key != "kg.gpu" or (
        gate.get("free_only") is True
        and integer("available")
        and gate["available"] >= gate["seconds"] + 9 * 3600
    )


def serve_p0(adapter):
    """A single invocation in trusted control. Adapter must persist transitions off-node.

    observe() reconciles every claim with exact provider status, verified R2 receipts
    and cumulative spend. reserve_and_submit must atomically recheck the snapshot,
    reserve task and platform, and use only pinned dispatchers. Never retry an
    ambiguous create. wait_event is bounded by the next provider lease or watchdog.
    """
    slots = dict(control=1, io=2, cpu=2, kaggle=1, runpod=1)
    while True:
        snap = adapter.observe()
        if snap["phase"] != "P0" or snap["formal_training_authorized"] is not False:
            raise PermissionError()
        if snap["stop"]:
            return "stopped"
        for j in ready(p0(), snap["states"], slots):
            gate = snap["gates"].get(j.key, {})
            if not allowed(j, gate):
                continue
            # A fresh observation after each submission prevents stale parallel budget decisions.
            if not adapter.reserve_and_submit(j, snap["revision"]):
                return "CHECKPOINT"
            break
        else:
            if all(snap["states"].get(j.key) == "verified" for j in p0()):
                return "WAITING_DECISION"
            if not adapter.wait_event(snap["revision"]):
                return "CHECKPOINT"
