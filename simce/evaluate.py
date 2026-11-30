import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

PACKAGE = Path(__file__).resolve().parents[1]
MAIN = ("ASZED", "RepOD", "MSU")
MODELS = ["SimCE", "EEGNet", "TeCh", "Medformer", "PatchTST", "REVE", "CBraMod", "LaBraM"]
VARIANTS = [s + b for s in ("S0", "S1", "S2") for b in ("B0", "B1", "B2")]
KEYS = ("f1", "auroc", "auprc")
DRAWS = 2000


def score(label, prob):
    pred = (prob >= 0.5).astype(int)
    return {"f1": 100 * f1_score(label, pred, average="macro", zero_division=0),
            "auroc": 100 * roc_auc_score(label, prob), "auprc": 100 * average_precision_score(label, prob)}


def folds(cell):
    out = []
    for path in sorted(cell.glob("fold*/window_predictions.csv"), key=lambda p: int(p.parent.name[4:])):
        rows = list(csv.DictReader(path.open(newline="")))
        out.append((np.array([r["subject_id"] for r in rows], dtype=object), np.array([int(r["label"]) for r in rows]),
                    np.array([float(r["probability_1"]) for r in rows])))
    return out


def summary(parts):
    assert len(parts) == 5, len(parts)
    pooled = score(np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]))
    return {"f1": float(np.mean([score(p[1], p[2])["f1"] for p in parts])), "auroc": pooled["auroc"], "auprc": pooled["auprc"]}


def stars(data):
    rng = np.random.default_rng(2026)
    pooled = {d: {m: tuple(np.concatenate([f[i] for f in data[d][m]]) for i in range(3)) for m in MODELS} for d in MAIN}
    groups = {}
    for d in MAIN:
        sid = np.array([f"{d}/{s}" for s in pooled[d][MODELS[0]][0]], dtype=object)
        subjects = np.unique(sid)
        groups[d] = (subjects, {m: {s: np.where(np.array([f"{d}/{x}" for x in pooled[d][m][0]], dtype=object) == s)[0]
                                    for s in subjects} for m in MODELS})
    boot = {m: {k: np.empty(DRAWS) for k in KEYS} for m in MODELS}
    for b in range(DRAWS):
        picks = {d: rng.integers(0, len(groups[d][0]), len(groups[d][0])) for d in MAIN}
        for m in MODELS:
            per = {k: [] for k in KEYS}
            for d in MAIN:
                subjects, where = groups[d]
                idx = np.concatenate([where[m][subjects[i]] for i in picks[d]])
                sc = score(pooled[d][m][1][idx], pooled[d][m][2][idx])
                for k in KEYS:
                    per[k].append(sc[k])
            for k in KEYS:
                boot[m][k][b] = np.mean(per[k])
    return {k: all(np.percentile(boot["SimCE"][k] - boot[m][k], 2.5) > 0 for m in MODELS[1:]) for k in KEYS}


def private(cell):
    (_, label, prob), = folds(cell)
    pred = prob >= 0.5
    tp, fp, fn = np.count_nonzero(pred & (label == 1)), np.count_nonzero(pred & (label == 0)), np.count_nonzero(~pred & (label == 1))
    return dict(score(label, prob), f1_severe=100 * 2 * tp / (2 * tp + fp + fn))


def leaves(tree, key=()):
    for k, v in tree.items():
        yield from leaves(v, key + (k,)) if isinstance(v, dict) else [(key + (k,), v)]


def main(runs, expected):
    data = {d: {m: folds(runs / d / m) for m in MODELS} for d in MAIN}
    got = {"table1": {}, "table2a": {}, "table2b": {}}
    for m in MODELS:
        got["table1"][m] = {d: summary(data[d][m]) for d in MAIN}
        got["table1"][m]["Mean"] = {k: float(np.mean([got["table1"][m][d][k] for d in MAIN])) for k in KEYS}
    for v in VARIANTS:
        row = {d: summary(data[d]["SimCE"] if v == "S0B0" else folds(runs / d / v))["f1"] for d in MAIN}
        got["table2a"][v] = dict(row, Mean=float(np.mean(list(row.values()))))
    with_private = (runs / "private").exists()
    if with_private:
        for m in MODELS:
            got["table2b"][m] = private(runs / "private" / m)
        for m in MODELS[1:]:
            got["table2b"][m]["delta_f1"] = round(got["table2b"]["SimCE"]["f1"], 1) - round(got["table2b"][m]["f1"], 1)
    got["stars"] = stars(data)
    time = {m: json.loads((runs / "ASZED" / m / "latency.json").read_text())["us_per_window"]
            for m in MODELS if (runs / "ASZED" / m / "latency.json").exists()}

    print("Table 1  F1/AUROC/AUPRC: " + " | ".join(MAIN + ("Mean",)) + " | Time (us)")
    for m in MODELS:
        t = got["table1"][m]
        cells = [" ".join(f"{t[d][k]:.1f}" + ("*" if d == "Mean" and m == "SimCE" and got["stars"][k] else "")
                          for k in KEYS) for d in MAIN + ("Mean",)]
        print(f"{m:10s} " + " | ".join(cells) + (f" | {time[m]:.1f}" if m in time else ""))
    print("Table 2a  F1: " + " | ".join(MAIN + ("Mean",)))
    for v in VARIANTS:
        print(f"{v:10s} " + " | ".join(f"{got['table2a'][v][d]:.1f}" for d in MAIN + ("Mean",)))
    if with_private:
        print("Table 2b  F1 AUROC AUPRC F1-severe dF1")
        for m in MODELS:
            t = got["table2b"][m]
            print(f"{m:10s} " + " ".join(f"{t[k]:.1f}" for k in ("f1", "auroc", "auprc", "f1_severe"))
                  + (f" {t['delta_f1']:+.1f}" if "delta_f1" in t else " --"))

    target = json.loads(expected.read_text())
    passed = total = 0
    for table in ("table1", "table2a", "table2b"):
        if table == "table2b" and not with_private:
            continue
        for key, value in leaves(target[table]):
            v = got[table]
            for k in key:
                v = v[k]
            ok = abs(v - value) < 0.05
            passed, total = passed + ok, total + 1
            print(f"{table} {' '.join(key)} {v:.4f} {value:.4f} {'PASS' if ok else 'FAIL'}")
    for k, value in target["stars"].items():
        ok = got["stars"][k] == value
        passed, total = passed + ok, total + 1
        print(f"star {k} {got['stars'][k]} {value} {'PASS' if ok else 'FAIL'}")
    (runs / "results.json").write_text(json.dumps(dict(got, time_us=time), indent=1) + "\n")
    print(f"PASS {passed}/{total}")
    return passed == total


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--expected", type=Path, default=PACKAGE / "expected_results.json")
    a = p.parse_args()
    raise SystemExit(0 if main(a.runs, a.expected) else 1)
