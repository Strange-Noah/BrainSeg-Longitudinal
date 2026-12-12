"""Explore nested feature sets using the accepted candidate ledgers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluator import assign


BLOCKS = {
    "Probability": ("baseline_score", "mean", "peak", "p90"),
    "Shape": ("physical_volume_mm3", "surface_area_mm2", "compactness"),
    "Multi-view": tuple(f"{view}_{metric}" for view in ("v3", "cor", "sag")
                        for metric in ("peak", "support")),
    "Anatomy/Hessian": ("anatomy_label", "tube", "blob", "brain_surface_center_mm"),
    "History": ("predicted_history_distance_mm", "history_peak", "history_mean",
                "history_support_fraction"),
    "Temporal": ("local_temporal_l1",),
}
BUDGETS = (0, .25, .5, 1, 2)


def read(path):
    return json.loads(path.read_bytes())


def load_bank(source, patients):
    bank = []
    for slot, patient in enumerate(patients):
        ledger = read(source / f"v2-ledger-{slot}.json")
        auxiliary = read(source / f"v2-features-{slot}.json")["features"]
        assert ledger["slot"] == slot
        truth = ledger["localization"]["gt_ids"]
        candidates = ledger["catalog"]
        assert len(candidates) == len(ledger["scores"]) == len(auxiliary)
        assert set(auxiliary) == set(ledger["features"]) == {str(c["id"]) for c in candidates}
        upper = np.array([[target in row["associated_gt"] for target in truth]
                          for row in candidates], dtype=bool).reshape(len(candidates), len(truth))
        lower = {mode: np.zeros_like(upper) for mode in ("distance", "overlap")}
        for point in ledger["ordinary"].values():
            for mode, graph in lower.items():
                for row, column in point[mode]["pairs"]:
                    graph[row, column] = True
        assert all(not (graph & ~upper).any() for graph in lower.values())
        rows = []
        for candidate, score in zip(candidates, ledger["scores"], strict=True):
            key = str(candidate["id"])
            main, supplemental = ledger["features"][key], auxiliary[key]
            features = {**main, **supplemental, "baseline_score": score}
            for view, stats in main["views"].items():
                features.update({f"{view}_{name}": value for name, value in stats.items()})
            features.update({f"history_{name}": value for name, value in
                             (supplemental["history_probability"] or {}).items()})
            rows.append({"candidate": candidate,
                         "features": {name: features.get(name) for block in BLOCKS.values()
                                      for name in block},
                         "reviewed_history_distance_mm": main.get("reviewed_history_distance_mm")})
        bank.append(dict(visit=slot, patient=patient, gt_ids=truth, rows=rows,
                         lower={mode: graph.tolist() for mode, graph in lower.items()},
                         upper=upper.tolist(), ordinary=ledger["ordinary"],
                         identity=ledger["identity_contract"]))
    return bank


def train_and_predict(table, labels, patients, names):
    numeric = [i for i, name in enumerate(names) if name != "anatomy_label"]
    categorical = [i for i, name in enumerate(names) if name == "anatomy_label"]
    transformers = [("continuous", make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numeric)]
    if categorical:
        transformers.append(("anatomy", OneHotEncoder(handle_unknown="ignore"), categorical))
    probabilities = np.zeros(len(labels))
    for patient in np.unique(patients):
        test = patients == patient
        train = ~test
        if len(np.unique(labels[train])) != 2:
            raise ValueError("Patient-held-out training partition has fewer than two classes")
        model = make_pipeline(ColumnTransformer(transformers), LogisticRegression(max_iter=1000))
        model.fit(table[train], labels[train])
        probabilities[test] = model.predict_proba(table[test])[:, 1]
    return probabilities


def curves(bank, scores):
    offsets = np.cumsum([0] + [len(visit["rows"]) for visit in bank])
    ground_truth = sum(len(visit["gt_ids"]) for visit in bank)
    labels = np.array([row["candidate"]["primary"] is not None
                       for visit in bank for row in visit["rows"]])
    graphs = [(np.asarray(v["upper"]), {k: np.asarray(g) for k, g in v["lower"].items()})
              for v in bank]
    points = []
    for threshold in [None, *sorted(set(scores), reverse=True)]:
        accepted = scores >= threshold if threshold is not None else np.zeros(len(scores), bool)
        n = int(accepted.sum())
        fixed = int((accepted & labels).sum())
        bounds = {"distance": [0, 0], "overlap": [0, 0]}
        for i, (upper, lower) in enumerate(graphs):
            active = accepted[offsets[i]:offsets[i + 1]]
            upper = upper[active]
            possible = len(assign(np.zeros(upper.shape), upper))
            for mode, graph in lower.items():
                graph = graph[active]
                bounds[mode][0] += len(assign(np.zeros(graph.shape), graph))
                bounds[mode][1] += possible
        points.append(dict(threshold=threshold, accepted=n, fixed=[fixed, n - fixed],
                           bounds=bounds))
    budget = {}
    for rate in BUDGETS:
        cap = int(rate * len(bank))
        entry = {"fixed": max(p["fixed"][0] for p in points if p["fixed"][1] <= cap)}
        for mode in ("distance", "overlap"):
            entry[mode] = [
                max(p["bounds"][mode][0] for p in points if p["accepted"] - p["bounds"][mode][0] <= cap),
                max(p["bounds"][mode][1] for p in points if p["accepted"] - p["bounds"][mode][1] <= cap),
            ]
        budget[str(rate)] = dict(cap=cap, **entry)
    return dict(truth=ground_truth, points=points, budget=budget)


def replay_peak(bank):
    points = []
    scores = {float(key) for visit in bank for key in visit["ordinary"]}
    for threshold in sorted(scores, reverse=True):
        combined = {"distance": [0, 0], "overlap": [0, 0]}
        for visit in bank:
            keys = {float(key): value for key, value in visit["ordinary"].items()}
            eligible = [k for k in keys if k >= threshold]
            if eligible:
                point = keys[min(eligible)]
                for mode in combined:
                    combined[mode][0] += point[mode]["tp"]
                    combined[mode][1] += point[mode]["fp"]
        points.append(dict(threshold=threshold, **combined))
    return points


def study(bank):
    rows = [row for visit in bank for row in visit["rows"]]
    patients = np.array([visit["patient"] for visit in bank for _ in visit["rows"]])
    labels = np.array([row["candidate"]["primary"] is not None for row in rows])
    result = {}
    features = []
    for block, additional in BLOCKS.items():
        features.extend(additional)
        matrix = np.array([[row["features"][key] for key in features] for row in rows], dtype=float)
        scores = train_and_predict(matrix, labels, patients, features)
        by_patient = {}
        for patient in np.unique(patients):
            group = patients == patient
            by_patient[str(patient)] = {
                "ap": float(average_precision_score(labels[group], scores[group])),
                "auc": float(roc_auc_score(labels[group], scores[group])),
            }
        result[block] = dict(ap=float(average_precision_score(labels, scores)),
                             auc=float(roc_auc_score(labels, scores)),
                             by_patient=list(by_patient.values()),
                             available={key: int(np.isfinite(matrix[:, i]).sum())
                                        for i, key in enumerate(features)}, **curves(bank, scores))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    roster = read(args.source / "SCREENED_ROSTER.json")
    cases = {case["pair"]: case for case in roster["cases"]}
    first, second, third = (cases[key] for key in ("P01", "P02", "P03"))
    assert second["patient"] == third["patient"] and second["current"] == third["previous"]
    assert first["patient"] != second["patient"]
    patients = [first["patient"]] * 2 + [second["patient"]] * 3
    bank = load_bank(args.source, patients)
    followups = [bank[i] for i in (1, 3, 4)]
    report = dict(patients=len(set(patients)), visits=len(bank),
                  candidates=sum(len(visit["rows"]) for visit in bank),
                  positive=sum(row["candidate"]["primary"] is not None
                               for visit in bank for row in visit["rows"]),
                  inputs={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(args.source.glob("v2-*.json"))},
                  all_visits=study(bank), followups=study(followups), exact_peak=replay_peak(bank))
    args.output.mkdir(mode=0o700)
    for name, value in (("candidate_bank_private.json", bank), ("results.json", report)):
        with (args.output / name).open("x") as stream:
            json.dump(value, stream, allow_nan=False)


if __name__ == "__main__":
    main()
