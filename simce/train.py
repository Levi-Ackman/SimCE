import argparse
import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .evaluate import MODELS
from .foundation import FM, encoder
from .models import build

PACKAGE = Path(__file__).resolve().parents[1]
RECIPES = {
    "v1": dict(warmup_cosine=False, decay_all=True, predict_batch=256, softmax_per_batch=False, bare_head=True),
    "v2": dict(warmup_cosine=True, decay_all=False, predict_batch=None, softmax_per_batch=True, bare_head=False),
}


def seed():
    random.seed(2026); np.random.seed(2026); torch.manual_seed(2026); torch.cuda.manual_seed_all(2026)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load(folder, ids, source):
    subjects = list(csv.DictReader((folder / "subjects.csv").open()))
    offsets = np.cumsum([0] + [int(r["windows"]) for r in subjects])
    where = {r["subject_id"]: (offsets[i], offsets[i + 1], int(r["label"])) for i, r in enumerate(subjects)}
    array = np.load(source, mmap_mode="r")
    arrays = [np.asarray(array[where[str(s)][0]:where[str(s)][1]]) for s in ids]
    counts = [len(a) for a in arrays]
    sy = torch.tensor([where[str(s)][2] for s in ids], device="cuda")
    x = torch.as_tensor(np.concatenate(arrays), device="cuda")
    subject = torch.repeat_interleave(torch.arange(len(ids), device="cuda"), torch.tensor(counts, device="cuda"))
    class_counts = torch.bincount(sy, minlength=2)
    weights = (len(x) / (2 * class_counts[sy] * torch.tensor(counts, device="cuda")))[subject]
    return dict(x=x, y=sy[subject], sy=sy, subject=subject, weights=weights, ids=ids, counts=counts)


def standardize(train):
    weights = 1.0 / (torch.tensor(train["counts"], device="cuda")[train["subject"]] * len(train["ids"]))
    mean = weights @ train["x"]
    scale = ((train["x"] - mean).square().T @ weights).sqrt()
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    train["x"] = (train["x"] - mean) / scale
    return mean, scale


def new_model(name, variant, cfg, meta, dimension):
    if cfg.get("head") == "Linear":
        return nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(dimension, 2)).cuda()
    if name in FM:
        return nn.Sequential(nn.Linear(dimension, cfg["dim"]), nn.GELU(), nn.Dropout(cfg["dropout"]),
                             nn.Linear(cfg["dim"], 2)).cuda()
    drop = None if name == "SimCE" and RECIPES[cfg["recipe"]]["bare_head"] else cfg["dropout"]
    return build(name, len(meta["channels"]), meta["samples"], cfg["dim"], drop, variant).cuda()


def learning_rate(peak, epoch):
    if epoch <= 5:
        return peak * epoch / 5
    return peak * (.01 + .99 * (1 + math.cos(math.pi * (epoch - 5) / 95)) / 2)


def fit(model, train, cfg, fm):
    recipe = RECIPES[cfg["recipe"]]
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    other = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    if recipe["decay_all"]:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        optimizer = getattr(torch.optim, cfg["optimizer"])([dict(params=decay, weight_decay=cfg["weight_decay"]),
                                                            dict(params=other, weight_decay=0.)],
                                                           lr=cfg["lr"], betas=(.9, .999), eps=1e-8)
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        lr = learning_rate(cfg["lr"], epoch) if recipe["warmup_cosine"] else cfg["lr"]
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        order = torch.randperm(len(train["x"]), device="cuda")
        sums = torch.zeros(2, device="cuda")
        for idx in order.split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fm):
                logits = model(train["x"][idx])
            ce = (F.cross_entropy(logits.float(), train["y"][idx], reduction="none",
                                  label_smoothing=cfg["label_smoothing"]) * train["weights"][idx]).mean()
            objective = ce + (cfg["explicit_l2"] * .5 * sum(p.square().sum() for p in decay) if fm else 0.)
            objective.backward()
            optimizer.step()
            if model.__class__.__name__ == "EEGNet":
                model.constrain()
            sums += torch.stack((ce.detach(), objective.detach())) * len(idx)
        history.append(dict(epoch=epoch, lr=lr, train_ce=float(sums[0] / len(order)),
                            train_objective=float(sums[1] / len(order))))
    return history


@torch.no_grad()
def predict(model, x, cfg, fm):
    recipe = RECIPES[cfg["recipe"]]
    model.eval()
    outputs = []
    for batch in x.split(recipe["predict_batch"] or cfg["batch_size"]):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fm):
            z = model(batch).float()
        outputs.append(z.softmax(-1) if recipe["softmax_per_batch"] else z)
    windows = torch.cat(outputs)
    return (windows if recipe["softmax_per_batch"] else windows.softmax(-1)).cpu().numpy()


@torch.inference_mode()
def latency(call, batch, channels, samples):
    x = torch.randn(batch, channels, samples, device="cuda")
    for _ in range(10):
        call(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(40):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record(); call(x); end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return float(np.median(times))


def runner(name, cfg, meta, weights, checkpoint):
    if name in FM:
        tokens = encoder(name, meta["channels"], meta["samples"], weights)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        seed()
        head = new_model(name, None, cfg, meta, ck["feature_mean"].numel())
        head.load_state_dict(ck["model"], strict=True)
        head.eval()
        mean, scale = ck["feature_mean"].cuda(), ck["feature_scale"].cuda()

        def call(x):
            out = tokens(x)
            return head(((out.flatten(1) if cfg["readout"] == "flatten" else out.flatten(1, 2).mean(1)) - mean) / scale)
        return call
    seed()
    model = new_model(name, None, cfg, meta, None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"], strict=True)
    model.eval()

    def call(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x)
    return call


def timing(data, weights, runs):
    meta = json.loads((data / "ASZED" / "meta.json").read_text())
    for name in MODELS:
        cfg = next(c for c in json.loads((PACKAGE / "configs" / "ASZED" / f"{name}.json").read_text())["folds"] if c["fold"] == 1)
        cell = runs / "ASZED" / name
        call = runner(name, cfg, meta, weights, cell / "fold1" / "model.pt")
        one = latency(call, 1, len(meta["channels"]), meta["samples"])
        many = latency(call, 256, len(meta["channels"]), meta["samples"])
        (cell / "latency.json").write_text(json.dumps({"batch1_ms": one, "us_per_window": 1000 * many / 256}) + "\n")
        print(json.dumps(dict(model=name, us_per_window=1000 * many / 256)), flush=True)
        del call
        torch.cuda.empty_cache()


def run(dataset, name, variant, folds, data, weights, runs):
    fm = name in FM
    folder = data / dataset
    meta = json.loads((folder / "meta.json").read_text())
    split = json.loads((folder / "split.json").read_text())["folds"]
    config = {c["fold"]: c for c in json.loads((PACKAGE / "configs" / dataset / f"{name}.json").read_text())["folds"]}
    cell = runs / dataset / (variant or name)
    features = runs / "features" / name / dataset
    if fm:
        subprocess.run([sys.executable, "-m", "simce.foundation", "--extract", "--model", name, "--dataset", dataset,
                        "--data", str(data), "--weights", str(weights), "--runs", str(runs)], check=True, cwd=PACKAGE)
    for k in folds or sorted(config):
        cfg, ids, out = config[k], split[k - 1], cell / f"fold{k}"
        source = features / f"{cfg['readout']}.npy" if fm else folder / "x.npy"
        out.mkdir(parents=True, exist_ok=True)
        seed()
        train = load(folder, ids["train"] + ids["validation"], source)
        stats = standardize(train) if fm else None
        seed()
        model = new_model(name, variant, cfg, meta, train["x"].shape[-1])
        history = fit(model, train, cfg, fm)
        seed()
        test = load(folder, ids["test"], source)
        if fm:
            test["x"] = (test["x"] - stats[0]) / stats[1]
        windows = predict(model, test["x"], cfg, fm)
        torch.save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                        feature_mean=stats[0].cpu() if fm else None, feature_scale=stats[1].cpu() if fm else None),
                   out / "model.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        with (out / "window_predictions.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["subject_id", "window_index", "label", "probability_0", "probability_1"])
            offset = 0
            for i, (sid, count) in enumerate(zip(test["ids"], test["counts"])):
                for j, prob in enumerate(windows[offset:offset + count]):
                    w.writerow([sid, j, int(test["sy"][i]), *prob.tolist()])
                offset += count
        print(json.dumps(dict(dataset=dataset, model=variant or name, fold=k, epochs=cfg["epochs"])), flush=True)
        del model, train, test
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset")
    p.add_argument("--model")
    p.add_argument("--variant")
    p.add_argument("--folds", type=int, nargs="+")
    p.add_argument("--time", action="store_true")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    a = p.parse_args()
    if a.time:
        timing(a.data, a.weights, a.runs)
    else:
        run(a.dataset, a.model, a.variant, a.folds, a.data, a.weights, a.runs)
