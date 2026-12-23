import unittest, copy
from .chain import Adapter, initial, serve_p0, name, SEC, verify, sha


class Fake:
    def __init__(self, case="ok"):
        self.d = initial()
        self.rev = 1
        self.calls = []
        self.case = case
        self.n = 0

    def cas(self, r, d):
        if self.rev != r:
            return False
        self.d = copy.deepcopy(d)
        self.rev += 1
        return True

    def read(self):
        return copy.deepcopy(self.d), self.rev

    def expired(self):
        return self.case == "timeout" or self.n > 8

    def gate(self, r):
        return dict(
            pinned=True,
            reconciled=True,
            lease_ok=True,
            watchdog=True,
            inputs_ready=True,
            prior=600,
            seconds=SEC[r],
            attempt=2,
            terminal="ERROR",
            plan="a" * 64,
            available=10 if self.case == "low" else 100000,
            free_only=True,
        )

    def submit(self, r):
        self.calls.append(r)
        if self.case == "lost":
            raise TimeoutError()

    def event(self, r):
        if self.case == "lost":
            raise ConnectionError()
        d = dict(kernel=name(r), id=7, version=1, state="complete")
        if self.case == "version":
            d["version"] = 2
        return d

    def collect(self, r):
        if self.case == "corrupt":
            verify(r, b"bad", sha(b"good"))
        return {"digest": "passed"}

    def wait(self, r):
        self.n += 1
        return "verifying" in self.d["states"].values() and self.n < 8


class Replay(unittest.TestCase):
    def test_duplicate(self):
        f = Fake()
        for _ in range(2):
            serve_p0(Adapter(f))
        self.assertEqual(f.calls, ["cpu", "gpu"])
        self.assertEqual(f.d["states"]["kg.gpu"], "verified")

    def test_lost(self):
        f = Fake("lost")
        for _ in range(2):
            serve_p0(Adapter(f))
        self.assertEqual(f.calls, ["cpu"])
        self.assertEqual(f.d["states"]["kg.cpu"], "unknown")
        f.case = "ok"
        serve_p0(Adapter(f))
        self.assertEqual(f.calls, ["cpu", "gpu"])

    def test_corrupt(self):
        f = Fake("corrupt")
        serve_p0(Adapter(f))
        self.assertEqual(f.calls, ["cpu"])
        self.assertEqual(f.d["states"]["kg.cpu"], "failed")

    def test_timeout(self):
        f = Fake("timeout")
        serve_p0(Adapter(f))
        self.assertEqual(f.calls, [])

    def test_quota(self):
        f = Fake("low")
        serve_p0(Adapter(f))
        self.assertEqual(f.calls, ["cpu"])

    def test_version(self):
        f = Fake("version")
        serve_p0(Adapter(f))
        self.assertEqual(f.d["states"]["kg.cpu"], "unknown")

    def test_conflict(self):
        f = Fake()
        d, r = f.read()
        self.assertTrue(f.cas(r, d))
        self.assertFalse(f.cas(r, d))

    def test_cas_canary(self):
        from .chain import probe

        f = Store()
        probe(f, "123", "1")
        self.assertEqual(f.key, "stable")

    def test_gate_isolation(self):
        f = Fake()
        f.d["states"]["kg.cpu"] = "queued"
        f.event = lambda r: dict(kernel=name(r), id=7, version=1, state="queued")
        f.gate = lambda r: self.fail("unexpected gate during active lease")
        Adapter(f).observe()

    def test_untrusted_success(self):
        f = Fake()
        f.d["states"]["kg.cpu"] = "running"
        f.event = lambda r: dict(kernel=name(r), id=7, version=1, state="verified")
        Adapter(f).observe()
        self.assertEqual(f.d["states"]["kg.cpu"], "unknown")

    def test_forged_receipt(self):
        f = Fake()
        f.d["states"]["kg.cpu"] = "verified"
        f.d["results"]["kg.cpu"] = {}
        with self.assertRaises(ValueError):
            serve_p0(Adapter(f))
        self.assertFalse(f.calls)


class Store(Fake):
    def __init__(self):
        super().__init__()
        self.key = "stable"
        self.rev = 0

    def cas(self, r, d):
        if r is None and not self.rev:
            r = 0
        return super().cas(r, d)
