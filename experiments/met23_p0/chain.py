"""Protected two-job synthetic P0 chain. No RunPod or formal path."""

import hashlib, json, time, io, tarfile, math
import os
from .queue_p0 import serve_p0, allowed, p0, ready

RUN = "met23-p0-20261223T193006-031c45"
PINS = {r: os.getenv("MET23_" + r.upper() + "_PLAN_SHA256", "") for r in ("cpu", "gpu")}
PAIR = "ad4eb0ec66c14a3692f1973763df170a2cf6c8c2bc69d1c072568277bbcb9b10"
CODE = "764c0bb1a203bbb6af40fe66851bb8ad8d1b6e95"
CTL = "4498309318aa4a5b4c238185c66934132b4e8398"
SEC = {"cpu": 900, "gpu": 1800}
ARMS = ["A0", "A1", "A2", "HRNet:I0", "HRNet:I2", "ResEncM:I0", "ResEncM:I2"]


def check(v):
    if not v:
        raise ValueError("unverified P0 event")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def name(role):
    return "mathewzhou/met23-p0-" + role + "-r2-" + PINS[role][:10] + "-bench"


def verify(role, blob, digest):
    check(len(blob) <= 800_000_000 and sha(blob) == digest)
    data = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:") as f:
        for m in f:
            if m.isdir() and m.name == "result":
                continue
            check(
                m.isfile()
                and m.name.startswith("result/")
                and m.name.count("/") == 1
                and m.name not in data
                and m.size < 700_000_000
            )
            data[m.name] = f.extractfile(m).read()
    j = lambda k: json.loads(data["result/" + k])
    h = j("hash.json")
    check(h == {k[7:]: sha(v) for k, v in data.items() if k != "result/hash.json"})
    env = j("environment.json")
    check(
        env["source"] == CODE
        and env["synthetic"] is True
        and j("proof.json")["cursor"] == 2
        and j("proof.json")["sha256"] == h["probe.pt"]
    )
    check(
        env["code"]["common/config.json"]
        == "8b769084635fd4b6f1899546d1395cf1dec6d30c25080a02988e0f0fe1fb5e6d"
    )
    check(
        env["image"]
        == "sha256:"
        + {
            "cpu": "7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66",
            "gpu": "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
        }[role]
    )
    check(j("d02.json")["encoder_unchanged"] and j("d02.json")["strong_merge_tp"] == 0)
    if role == "cpu":
        check(env["device"] == "CPU" and j("cpu.json")["match"]["hot"]["n"] == 3)
        return {"artifact": digest, "cpu": j("cpu.json")}
    c = j("coverage.json")
    check(
        c["complete"]
        and c["verified_arms"] == ARMS
        and not c["missing"]
        and c["synthetic"]
        and env["device"] != "CPU"
    )
    rows = list(map(json.loads, data["result/gpu.jsonl"].splitlines()))
    stats = {}
    for arm in ARMS:
        rr = [r for r in rows if r["arm"] == arm]
        if arm.endswith(":I2"):
            cache = [r["cache_forward_only"] for r in rr if "cache_forward_only" in r]
            check(len(cache) == 1 and cache[0]["exact"])
            for kind in ("shared", "I2_forward"):
                metrics = cache[0]["timing"][kind]
                check(metrics["n"] == 30 and 0 < metrics["rate"] < math.inf)
            stats[arm + ".cache"] = cache[0]
        for train in [False, True]:
            steps = [r for r in rr if r.get("train") is train and "step" in r][-35:]
            check([r["step"] for r in steps] == list(range(35)))
            check(
                all(
                    r["valid"]
                    and not r["warmup"]
                    and r["seconds"] > 0
                    and math.isfinite(r["seconds"])
                    for r in steps[5:]
                )
            )
            end = steps[-1]
            check(
                all(
                    rr["warmup"] == (rr["step"] < 5)
                    and rr["mb"] == end["mb"]
                    and rr["checkpoint"] == end["checkpoint"]
                    for rr in steps
                )
            )
            check(
                end["stats"]["n"] == 30 and end["failed"] == 0 and end["peak_bytes"] > 0
            )
            stats[arm + (".step" if train else ".infer")] = end
    return {"artifact": digest, "gpu": stats}


class Adapter:
    def __init__(self, service):
        self.s = service

    def observe(self):
        doc, rev = self.s.read()
        check(
            doc["run"] == RUN
            and doc["pins"] == PINS
            and doc["phase"] == "P0"
            and doc["formal_training_authorized"] is False
        )
        for k, v in list(doc["states"].items()):
            if v not in (
                "claimed",
                "unknown",
                "submitted",
                "queued",
                "running",
                "verifying",
            ):
                continue
            role = k.split(".")[1]
            check(k == "kg." + role and role in PINS)
            prior = doc["events"].get(k)
            try:
                event = self.s.event(role)
                if event["state"] != "unknown":
                    check(
                        event["kernel"] == name(role)
                        and event["version"] == 1
                        and event["id"]
                    )
                    old = doc["events"].get(k, {})
                    check(
                        event["state"]
                        in ("complete", "failed", "running", "queued", "submitted")
                    )
                    if old.get("id"):
                        check(old["id"] == event["id"])
                    doc["events"][k] = event
                status = event["state"]
                if status == "complete":
                    status = "verifying"
                    if v == "verifying":
                        try:
                            doc["results"][k] = self.s.collect(role)
                        except ValueError:
                            status = "failed"
                        else:
                            status = "verified"
                check(
                    status
                    in (
                        "submitted",
                        "queued",
                        "running",
                        "verifying",
                        "verified",
                        "failed",
                        "unknown",
                    )
                )
            except Exception:
                status = "unknown"
            doc["states"][k] = status
            if status != v:
                print("P0 role", role, status, flush=True)
            if status != v:
                doc.setdefault("history", []).append([int(time.time()), k, status])
            if status == v and doc["events"].get(k) == prior:
                continue
            if not self.s.cas(rev, doc):
                raise RuntimeError("CHECKPOINT: state changed")
            doc, rev = self.s.read()
        gates = {
            j.key: self.s.gate(j.key[3:])
            for j in ready(p0(), doc["states"], {"kaggle": 1})
            if j.lane == "kaggle"
        }
        return dict(doc, revision=rev, gates=gates, stop=self.s.expired())

    def reserve_and_submit(self, job, revision):
        doc, rev = self.s.read()
        if rev != revision or self.s.expired():
            return False
        check(
            doc["run"] == RUN
            and doc["pins"] == PINS
            and doc["phase"] == "P0"
            and doc["formal_training_authorized"] is False
        )
        check(
            job.key in ("kg.cpu", "kg.gpu")
            and job in ready(p0(), doc["states"], {"kaggle": 1})
        )
        role = job.key[3:]
        if not allowed(job, self.s.gate(role)):
            return False
        if role == "gpu":
            check(doc["states"].get("kg.cpu") == "verified")
            check(doc["results"]["kg.cpu"] == self.s.collect("cpu"))
        doc["states"][job.key] = "claimed"
        doc["leases"][job.key] = [RUN, "P0", "kaggle", role, 2, PINS[role]]
        if not self.s.cas(rev, doc):
            return False
        try:
            self.s.submit(role)
            return True
        except Exception:
            # Persist ambiguity. A later observation reconciles it, never an automatic retry.
            doc, rev = self.s.read()
            if doc["states"][job.key] == "claimed":
                doc["states"][job.key] = "unknown"
                self.s.cas(rev, doc)
            return False

    def wait_event(self, revision):
        return self.s.wait(revision)


def initial():
    return dict(
        phase="P0",
        formal_training_authorized=False,
        run=RUN,
        pins=PINS,
        states={
            "ledger": "verified",
            "assets.A": "blocked",
            "assets.B": "blocked",
            "native.A": "blocked",
            "native.B": "blocked",
            "rp.cpu": "blocked",
            "rp.gpu": "blocked",
            "compare": "blocked",
        },
        events={},
        leases={},
        results={},
    )


class Cloud:
    """The reviewed environment supplies the fixed dispatch module, S3 clients and official Kaggle API."""

    def __init__(self, dispatch, api, source, output, env):
        self.dispatch, self.api, self.env = dispatch, api, env
        self.src, self.bucket = source
        self.out, self.dest = output
        self.key = "private-bench/met23-p0-cpu/" + PINS["cpu"] + "/events-d02.json"
        self.deadline = time.monotonic() + 5100
        check(
            env["FORMAL_TRAINING_AUTHORIZED"] == "false"
            and env["NOVO_SOURCE_SHA"] == CTL
        )
        check(
            env["GITHUB_REPOSITORY"] == "Strange-Noah/BrainSeg-Longitudinal"
            and env["GITHUB_REF"] == "refs/heads/main"
        )

    def expired(self):
        return time.monotonic() >= self.deadline

    def read(self):
        r = self.out.get_object(Bucket=self.dest, Key=self.key)
        doc = json.loads(r["Body"].read())
        check(
            doc["run"] == RUN
            and doc["pins"] == PINS
            and doc["phase"] == "P0"
            and doc["formal_training_authorized"] is False
        )
        check(all(doc["states"].get(k) == v for k, v in initial()["states"].items()))
        return doc, r["ETag"]

    def cas(self, rev, doc):
        arg = {"IfMatch": rev} if rev else {"IfNoneMatch": "*"}
        try:
            self.out.put_object(
                Bucket=self.dest,
                Key=self.key,
                Body=json.dumps(doc, sort_keys=True, allow_nan=False).encode(),
                **arg,
            )
        except Exception as e:
            if getattr(e, "response", {}).get("ResponseMetadata", {}).get(
                "HTTPStatusCode"
            ) in (409, 412):
                return False
            raise
        return True

    def wait(self, revision):
        doc, rev = self.read()
        if rev != revision:
            return True
        if not any(
            x in ("claimed", "submitted", "queued", "running", "unknown", "verifying")
            for x in doc["states"].values()
        ):
            return False
        if self.expired():
            return False
        time.sleep(12)
        return True

    def kernel(self, slug):
        from kaggle.api.kaggle_api_extended import ApiGetKernelRequest

        r = ApiGetKernelRequest()
        r.user_name, r.kernel_slug = slug.split("/")
        with self.api.build_kaggle_client() as c:
            m = c.kernels.kernels_api_client.get_kernel(r).to_dict()["metadata"]
        check(m["currentVersionNumber"] == 1 and m["isPrivate"] and m["ref"] == slug)
        return m

    def status(self, slug):
        return self.api.kernels_status(slug).status.name.upper()

    def gate(self, role):
        slug = "met23-p0-" + role
        pin = PINS[role]
        check(self.env["MET23_" + role.upper() + "_PLAN_SHA256"] == pin)
        raw = self.src.get_object(
            Bucket=self.bucket, Key="private-bench/" + slug + "/" + pin + "/plan.json"
        )["Body"].read()
        p = json.loads(raw)
        check(
            sha(raw) == pin
            and p["controller"] == CTL
            and p["p0_only"] is True
            and p["role"] == slug
            and p["seconds"] == SEC[role]
            and p["prior_seconds"] == 600
        )
        b = self.src.get_object(
            Bucket=self.bucket, Key="private-bench/bundles/" + p["bundle"] + ".tar"
        )["Body"].read()
        check(
            sha(b) == p["bundle"]
            and p["attempt"] == 2
            and p["predecessor_terminal"] == "ERROR"
        )
        old = "mathewzhou/" + slug + "-bench"
        check(
            self.kernel(old)["id"] == {"cpu": 154384224, "gpu": 154385234}[role]
            and self.status(old) == "ERROR"
        )
        gate = dict(
            pinned=True,
            reconciled=True,
            lease_ok=not self.expired(),
            inputs_ready=True,
            watchdog=True,
            terminal="ERROR",
            plan=pin,
            prior=p["prior_seconds"],
            seconds=p["seconds"],
            attempt=p["attempt"],
        )
        if role == "gpu":
            q = self.api.quota_view().gpu_quota
            gate.update(
                available=int(
                    (
                        q.total_time_allowed - q.time_used - q.time_reserved
                    ).total_seconds()
                ),
                free_only=not q.is_pay_to_scale_enabled,
            )
        return gate

    def invoke(self, role, mode):
        slug = "mathewzhou/met23-p0-" + role
        gpu = role == "gpu" and mode == "benchmark"
        vals = dict(
            DATASET=slug + "-inputs",
            KERNEL=slug + "-bench",
            GPU_SESSION_SECONDS=str(SEC[role]),
            MODE=mode,
            P0_PLAN_DIGEST=PINS[role],
            FREE_RESOURCE_AUTHORIZED=str(gpu).lower(),
            APPROVED_GPU_BUDGET_SECONDS=str(SEC[role] if gpu else 0),
        )
        before = {k: os.environ.get(k) for k in vals}
        try:
            os.environ.update(vals)
            self.dispatch.main()
        finally:
            for k, v in before.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def submit(self, role):
        check(self.env["MODE"] == "benchmark" and not self.expired())
        self.invoke(role, "validate")
        self.invoke(role, "benchmark")

    def event(self, role):
        slug = name(role)
        m = self.kernel(slug)
        state = self.status(slug)
        status = {
            "COMPLETE": "complete",
            "ERROR": "failed",
            "CANCELLED": "failed",
            "QUEUED": "queued",
            "RUNNING": "running",
        }.get(state, "unknown")
        return dict(kernel=slug, id=m["id"], version=1, state=status)

    def collect(self, role):
        slug = name(role)
        m = self.kernel(slug)
        check(self.status(slug) == "COMPLETE")
        expected = {
            "cpu": "7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66",
            "gpu": "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
        }[role]
        check(m["dockerImage"].endswith("@sha256:" + expected))
        logs = self.api.kernels_logs(slug + "/1")
        check("MET23_PHASE child_recover" in logs and "MET23_PHASE put" in logs)
        self.invoke(role, "collect")
        k = "private-bench/met23-p0-" + role + "/" + PINS[role] + "/result.tar"
        get = lambda key: self.out.get_object(Bucket=self.dest, Key=key)["Body"].read()
        proof = json.loads(get(k + ".receipt"))
        check(proof["plan"] == PINS[role] and proof["sha256"] in logs)
        result = verify(role, get(k), proof["sha256"])
        check(self.kernel(slug)["id"] == m["id"])
        return result


def authorize(env):
    check(
        env["GITHUB_REPOSITORY"] == "Strange-Noah/BrainSeg-Longitudinal"
        and env["GITHUB_REF"] == "refs/heads/main"
    )
    check(
        env["GITHUB_EVENT_NAME"] == "workflow_dispatch"
        and env["GITHUB_ACTOR"] == "Strange-Noah"
    )
    check(
        env["NOVO_SOURCE_SHA"] == CTL and env["FORMAL_TRAINING_AUTHORIZED"] == "false"
    )
    check(
        env["MODE"] in ("validate", "benchmark")
        and env["GPU_SESSION_SECONDS"] == "1800"
    )
    check(
        sha((PINS["cpu"] + PINS["gpu"]).encode()) == PAIR
        and all(len(x) == 64 for x in PINS.values())
    )
    if env["MODE"] == "benchmark":
        check(
            env["FREE_RESOURCE_AUTHORIZED"] == "true"
            and env["APPROVED_GPU_BUDGET_SECONDS"] == "1800"
        )


def probe(control, run, attempt):
    # Never create production state, datasets or notebooks during validation.
    key = control.key
    control.key = key + ".probe-" + run + "-" + attempt
    try:
        first = initial()
        check(control.cas(None, first))
        data, rev = control.read()
        check(data == first and not control.cas(None, first))
        data["check"] = 1
        check(control.cas(rev, data))
        check(not control.cas(rev, first) and control.read()[0] == data)
    finally:
        control.key = key


def main():
    env = os.environ
    authorize(env)
    from cloud.storage import connect
    from experiments.met23_p0 import dispatch
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    control = Cloud(dispatch, api, connect(), connect(output=True), env)
    if env["MODE"] == "validate":
        for role in PINS:
            control.invoke(role, "validate")
            job = next(j for j in p0() if j.key == "kg." + role)
            check(allowed(job, control.gate(role)))
            print("P0 gate checked", role, flush=True)
        probe(control, env["GITHUB_RUN_ID"], env["GITHUB_RUN_ATTEMPT"])
        print("Dual plan and R2 CAS verified; no submission")
        return
    control.cas(None, initial())
    for cycle in range(2):
        result = serve_p0(Adapter(control))
        data, _ = control.read()
        states = [data["states"].get("kg." + r, "pending") for r in PINS]
        print("P0 outcome", result, states, flush=True)
        if states == ["verified", "verified"]:
            print("Synthetic pair verified; native inputs remain separate")
            return
        if control.expired() or not any(
            s in ("claimed", "unknown", "submitted", "running", "queued", "verifying")
            for s in states
        ):
            break
        time.sleep(12)
    raise RuntimeError("Pair incomplete. Reconcile existing leases before resuming.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise RuntimeError("P0 chain stopped: " + type(exc).__name__) from None
