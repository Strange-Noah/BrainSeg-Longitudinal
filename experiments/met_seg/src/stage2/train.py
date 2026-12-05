"""Train the stage-2 refiner on the extracted training patches (GPU; 2026-12-04, docs/stage2_refiner_design.md).

Model selection protocol: --holdout-fold K leaves out the visits of fold K of the patient-grouped 5-fold split
(outputs/nnunet/nnUNet_preprocessed/Dataset501_UCSDBMETS_ET/splits_final.json) for choosing epochs / settings with
infer_eval.py --split train --fold K. The final model is retrained with --holdout-fold -1 (all 746 visits). The
official 159 validation visits are never used here.

Sampling per epoch (with replacement): 25 % truth-lesion patches (kind 1, seg loss only), 25 % true candidates,
50 % false candidates. Augmentation (CPU, per sample): random crop CROP^3 of the 64^3 patch, flips on 3 axes, axis
permutation, per-image intensity scale/shift; probability channel: with P_DROP set to the floor value 0.1 (no stage-1
information), otherwise logit * U(0.5, 1.5) + N(0, 0.3) per sample + N(0, 0.2) per voxel (stage-1 probabilities on
training visits are overconfident, design 2.1).
Loss = BCE + batch soft Dice (seg, all samples) + CLS_WEIGHT * BCE (cls, candidates only). AdamW, cosine, AMP.

    python train.py --name r1_f0 --holdout-fold 0 [--epochs 30] [--samples 6000] [--batch 16]
"""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import common as c  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from gpu_throttle import DutyController, install_duty  # noqa: E402
from model import Refiner  # noqa: E402

SPLITS = c.tp.PROJECT / "outputs" / "nnunet" / "nnUNet_preprocessed" / "Dataset501_UCSDBMETS_ET" / "splits_final.json"
P_DROP = 0.3
CLS_WEIGHT = 0.5


def holdout_exams(fold):
    if fold < 0:
        return set()
    return set(json.loads(SPLITS.read_text(encoding="utf-8"))[fold]["val"])


def index(patch_dir, exclude):
    exams, items = [], []
    for meta in sorted(patch_dir.glob("*_meta.npz")):
        exam = meta.name[: -len("_meta.npz")]
        if exam in exclude:
            continue
        with np.load(meta) as m:
            rows = m["rows"]
        v = len(exams)
        exams.append(exam)
        for i, r in enumerate(rows):
            items.append((v, i, int(r[0]), int(r[1])))
    return exams, np.array(items, dtype=np.int64).reshape(-1, 4)


class Patches(Dataset):
    def __init__(self, patch_dir, exams, items, crop, augment, seed):
        self.dir, self.exams, self.items, self.crop, self.augment = patch_dir, exams, items, crop, augment
        self.seed = seed
        self.cache = {}

    def arrays(self, v):
        if v not in self.cache:
            if len(self.cache) > 64:
                self.cache.clear()
            e = self.exams[v]
            self.cache[v] = (np.load(self.dir / f"{e}_x.npy", mmap_mode="r"), np.load(self.dir / f"{e}_y.npy", mmap_mode="r"))
        return self.cache[v]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, j):
        v, i, kind, cls = self.items[j]
        X, Y = self.arrays(v)
        rng = np.random.default_rng((self.seed, j, os.getpid(), int(perf_counter() * 1e6) % 2**31))
        o = (c.PATCH - self.crop) // 2
        if self.augment:
            o0, o1, o2 = rng.integers(0, c.PATCH - self.crop + 1, 3)
        else:
            o0 = o1 = o2 = o
        sl = (slice(o0, o0 + self.crop), slice(o1, o1 + self.crop), slice(o2, o2 + self.crop))
        x = np.asarray(X[i][(slice(None),) + sl], dtype=np.float32)
        y = np.asarray(Y[i][sl], dtype=np.float32)
        if self.augment:
            for ax in range(3):
                if rng.random() < 0.5:
                    x, y = np.flip(x, ax + 1), np.flip(y, ax)
            perm = rng.permutation(3)
            x, y = x.transpose(0, *(perm + 1)), y.transpose(*perm)
            x = np.ascontiguousarray(x)
            y = np.ascontiguousarray(y)
            for ch in range(4):
                x[ch] = x[ch] * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
            if rng.random() < P_DROP:
                x[4] = c.FUSED_FLOOR / 2
            else:
                p = np.clip(x[4], 1e-4, 1 - 1e-4)
                lg = np.log(p / (1 - p)) * rng.uniform(0.5, 1.5) + rng.normal(0, 0.3)
                lg = lg + rng.normal(0, 0.2, lg.shape).astype(np.float32)
                x[4] = 1.0 / (1.0 + np.exp(-lg))
        return torch.from_numpy(x), torch.from_numpy(y[None]), torch.tensor(float(cls)), torch.tensor(kind)


def epoch_sampler(items, n, rng):
    gt = np.flatnonzero(items[:, 2] == 1)
    pos = np.flatnonzero((items[:, 2] == 0) & (items[:, 3] == 1))
    neg = np.flatnonzero((items[:, 2] == 0) & (items[:, 3] == 0))
    parts = [rng.choice(g, k, replace=True) for g, k in ((gt, n // 4), (pos, n // 4), (neg, n - 2 * (n // 4)))
             if len(g)]
    out = np.concatenate(parts)
    rng.shuffle(out)
    return out


def losses(seg, logit, y, cls, kind):
    seg = seg.float()
    bce = F.binary_cross_entropy_with_logits(seg, y)
    p = torch.sigmoid(seg)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    m = kind == 0
    lcls = F.binary_cross_entropy_with_logits(logit.float()[m], cls[m]) if m.any() else seg.new_zeros(())
    return bce, dice, lcls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--holdout-fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--samples", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=56)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--patches", default=str(c.OUT / "patches" / "train"))
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after this many steps")
    ap.add_argument("--device", default="cuda", help="cpu: smoke test only")
    args = ap.parse_args()
    run = c.OUT / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    patch_dir = Path(args.patches)
    exclude = holdout_exams(args.holdout_fold)
    exams, items = index(patch_dir, exclude)
    if not len(items):
        raise SystemExit("no patches")
    cfg = dict(vars(args), n_visits=len(exams), n_items=int(len(items)), holdout_visits=len(exclude),
               kinds={"gt": int((items[:, 2] == 1).sum()), "cand_pos": int(((items[:, 2] == 0) & (items[:, 3] == 1)).sum()),
                      "cand_neg": int(((items[:, 2] == 0) & (items[:, 3] == 0)).sum())},
               p_drop=P_DROP, cls_weight=CLS_WEIGHT, splits=str(SPLITS), started=datetime.now().isoformat(timespec="seconds"))
    (run / "run_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(json.dumps(cfg), flush=True)

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    amp_dtype = torch.float16 if dev.type == "cuda" else torch.bfloat16
    frac = os.environ.get("CUDA_MEMORY_FRACTION")
    if frac and dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(frac))
    model = Refiner().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    steps_per_epoch = math.ceil(args.samples / args.batch)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    start = 0
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        sched.load_state_dict(ck["sched"])
        start = ck["epoch"] + 1
        print(f"resumed after epoch {ck['epoch']}", flush=True)
    if dev.type == "cuda":
        install_duty(model, opt, DutyController(1.0, 8, 18))

    ds = Patches(patch_dir, exams, items, args.crop, True, args.seed)
    step = 0
    for ep in range(start, args.epochs):
        rng = np.random.default_rng(args.seed + ep)
        order = epoch_sampler(items, args.samples, rng)
        dl = DataLoader(ds, batch_size=args.batch, sampler=order.tolist(), num_workers=args.workers,
                        pin_memory=dev.type == "cuda", drop_last=True, persistent_workers=False)
        model.train()
        t0, agg = perf_counter(), np.zeros(4)
        for b, (x, y, cls, kind) in enumerate(dl):
            x, y, cls, kind = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), cls.to(dev), kind.to(dev)
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
                seg, logit = model(x)
            bce, dice, lcls = losses(seg, logit, y, cls, kind)
            loss = bce + dice + CLS_WEIGHT * lcls
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            agg += [loss.item(), bce.item(), dice.item(), lcls.item()]
            step += 1
            if (b + 1) % 50 == 0:
                print(f"e{ep} {b + 1}/{steps_per_epoch} loss {agg[0] / (b + 1):.4f} bce {agg[1] / (b + 1):.4f} "
                      f"dice {agg[2] / (b + 1):.4f} cls {agg[3] / (b + 1):.4f} ({perf_counter() - t0:.0f} s)", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        n = b + 1
        rec = {"epoch": ep, "loss": agg[0] / n, "bce": agg[1] / n, "dice": agg[2] / n, "cls": agg[3] / n,
               "s": round(perf_counter() - t0), "lr": sched.get_last_lr()[0], "time": datetime.now().isoformat(timespec="seconds")}
        torch.save(model.state_dict(), run / f"epoch_{ep:02d}.pt")
        tmp = run / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep}, tmp)
        os.replace(tmp, run / "last.pt")
        with open(run / "epochs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print("EPOCH", json.dumps(rec), flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    print("train DONE", flush=True)


if __name__ == "__main__":
    main()
