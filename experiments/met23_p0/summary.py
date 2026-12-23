"""Read one already accepted synthetic CPU tar. Never print paths or raw payloads."""
import json
import math
import os
from .chain import check, verify

PIN = "5a2b762ca1c91338696645176b46ff8f9354c73c175a76cc36a8245778b86a3a"
ARTIFACT = "a50a5c347d50325a26215b122451156f9cc68cd29f8ab485703d67d5984f5ff1"
OPS = ("standardize_instances", "decode", "match", "HRNet_crop_load",
       "ResEncM_crop_load", "HGB_synthetic_fit256", "HGB_synthetic_predict256")


def number(x):
    check(type(x) in (float, int) and math.isfinite(x) and x > 0)
    return x


def project(cpu):
    rows = {}
    for k in OPS:
        op = cpu[k]
        h = op["hot"]
        check(h["n"] == 3 and h["p50"] <= h["p95"] <= h["seconds"])
        rows[k] = dict(cold_s=number(op["cold"]), hot_n=3,
                       p50_s=number(h["p50"]), p95_s=number(h["p95"]),
                       hot_sum_s=number(h["seconds"]), calls_s=number(h["rate"]))
    return dict(artifact=ARTIFACT, synthetic=True, rss_MiB=number(cpu["rss_MiB"]), ops=rows)


def main():
    from cloud.storage import connect
    check(os.environ["MODE"] == "collect" and os.environ["FORMAL_TRAINING_AUTHORIZED"] == "false")
    out, bucket = connect(output=True)
    key = "private-bench/met23-p0-cpu/" + PIN + "/result.tar"
    def read(suffix, limit):
        r = out.get_object(Bucket=bucket, Key=key + suffix)
        check(0 < r["ContentLength"] <= limit)
        return r["Body"].read()
    receipt = json.loads(read(".receipt", 1024))
    check(receipt == {"plan": PIN, "sha256": ARTIFACT})
    report = project(verify("cpu", read("", 800_000_000), ARTIFACT)["cpu"])
    print("MET23_CPU_SUMMARY", json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise RuntimeError("CPU archive not verified") from None
