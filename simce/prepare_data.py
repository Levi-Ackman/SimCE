import argparse
import csv
import io
import json
import math
import re
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from scipy.io import loadmat

CHANNELS = {
    "ASZED": ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"],
    "RepOD": ["Fp2", "F8", "T4", "T6", "O2", "Fp1", "F7", "T3", "T5", "O1", "F4", "C4", "P4", "F3", "C3", "P3", "Fz", "Cz", "Pz"],
    "MSU": ["O1", "O2", "P3", "P4", "Pz", "T5", "T6", "C3", "C4", "Cz", "T3", "T4", "F3", "F4", "F7", "F8"],
    "private": ["F3", "F4", "F7", "F8", "C3", "C4", "CZ", "P3", "P4", "PZ", "O1", "O2", "T7", "T8", "P7", "P8"],
}


def edf_header(payload):
    text = lambda b: b.decode("latin-1").strip()
    count, size = int(text(payload[252:256])), int(text(payload[184:192]))
    records, seconds = int(text(payload[236:244])), float(text(payload[244:252]))
    fields, offset = {}, 256
    for name, width in (("label", 16), ("transducer", 80), ("dimension", 8), ("pmin", 8), ("pmax", 8), ("dmin", 8),
                        ("dmax", 8), ("prefilter", 80), ("samples", 8), ("reserved", 32)):
        fields[name] = [text(payload[offset + width * i:offset + width * (i + 1)]) for i in range(count)]
        offset += width * count
    return size, records, seconds, fields


def read_edf(payload, channels):
    size, records, seconds, h = edf_header(payload)
    labels = [re.sub(r"\[\d+\]$", "", s.strip().replace("EEG ", "").split("-")[0].strip()) for s in h["label"]]
    samples = [int(v) for v in h["samples"]]
    data = np.frombuffer(payload, "<i2", count=records * sum(samples), offset=size).reshape(records, sum(samples))
    starts = np.cumsum([0] + samples)
    rows = []
    for c in channels:
        i = labels.index(c)
        pmin, pmax, dmin, dmax = float(h["pmin"][i]), float(h["pmax"][i]), int(h["dmin"][i]), int(h["dmax"][i])
        scale = (pmax - pmin) / (dmax - dmin)
        digital = data[:, starts[i]:starts[i + 1]].reshape(-1)
        rows.append((digital.astype(np.float64) - dmin) * scale + pmin)
    return np.stack(rows), samples[labels.index(channels[0])] / seconds


def filter_main(raw, rate):
    v = np.asarray(raw, dtype=np.float64)
    sos = signal.butter(4, [.5, 45], btype="bandpass", fs=rate, output="sos")
    v = signal.sosfiltfilt(sos, v, axis=-1, padtype="odd")
    b, a = signal.iirnotch(50, 30, fs=rate)
    v = signal.filtfilt(b, a, v, axis=-1, padtype="odd")
    if rate != 128:
        ratio = Fraction(128 / rate).limit_denominator(10000)
        v = signal.resample_poly(v, ratio.numerator, ratio.denominator, axis=-1, window=("kaiser", 5.), padtype="constant")
    return v


def make_windows(v, size):
    n = v.shape[-1] // size
    return v[:, :n * size].reshape(v.shape[0], n, size).transpose(1, 0, 2)


def public_records(name, raw):
    if name == "ASZED":
        with zipfile.ZipFile(raw / "ASZED-153.zip") as archive:
            sheet = csv.DictReader(io.StringIO(archive.read("ASZED_SpreadSheet.csv").decode("utf-8-sig")))
            ids = [(int(s["sn"].split("_")[-1]), {"control": 0, "patient": 1}[s["category"].strip().lower()]) for s in sheet]
            for member in sorted([x for x in archive.namelist() if x.lower().endswith(".edf")], key=str.casefold):
                m = re.search(r"/subset_(\d+)/subject_(\d+)/(\d+)/Phase (\d+)\.edf$", member, re.I)
                if m is None:
                    continue
                subset, sid, _, phase = map(int, m.groups())
                if not ((subset == 1 and phase in [1, 3]) or (subset in [2, 3] and phase in [1, 4])):
                    continue
                payload = archive.read(member)
                _, _, seconds, h = edf_header(payload)
                if int(h["samples"][0]) / seconds not in [200., 256.]:
                    continue
                yield ids, sid, member, read_edf(payload, CHANNELS[name])
    elif name == "RepOD":
        names = sorted([p.name for p in (raw / "RepOD").iterdir() if p.name.lower().endswith(".edf")], key=str.casefold)
        ids = [(Path(n).stem, int(not n.lower().startswith("h"))) for n in names]
        for n in names:
            yield ids, Path(n).stem, n, read_edf((raw / "RepOD" / n).read_bytes(), CHANNELS[name])
    else:
        entries = []
        for label, part in ((0, "norm"), (1, "sch")):
            with zipfile.ZipFile(raw / "MSU" / f"{part}.zip") as archive:
                entries += [(label, Path(x).name, archive.read(x)) for x in archive.namelist() if x.lower().endswith(".eea")]
        entries.sort(key=lambda e: (e[0], e[1].casefold()))
        ids = [(Path(n).stem, label) for label, n, _ in entries]
        for label, n, payload in entries:
            raw16 = np.fromstring(payload.decode("ascii"), sep=" ", dtype=np.float64).reshape(16, 7680)
            yield ids, Path(n).stem, n, (raw16, 128.)


def build_public(name, raw):
    grouped, ids = defaultdict(list), None
    for ids, sid, member, (signal_, rate) in public_records(name, raw):
        windows = make_windows(filter_main(signal_, rate), 256).astype(np.float32)
        flat = np.zeros(len(windows), dtype=bool)
        if name == "RepOD":
            native = torch.as_tensor(make_windows(signal_, int(rate * 2)), device="cuda")
            flat = ((native.amax(-1) - native.amin(-1)) == 0).any(1).cpu().numpy()
            del native
        grouped[sid].append((member, windows, flat))
    candidates, owners, masks = [], [], []
    for sid, _ in ids:
        for member, windows, flat in sorted(grouped[sid], key=lambda s: s[0].casefold()):
            candidates.append(windows)
            owners += [sid] * len(windows)
            masks += flat.tolist()
    x = torch.as_tensor(np.concatenate(candidates), device="cuda")
    scale = x.std(-1, correction=0)
    keep = torch.isfinite(x).all((1, 2)) & (scale >= 1e-13).all(1) & (x != 0).any((1, 2))
    keep &= ~torch.tensor(masks, device="cuda")
    normalized = ((x - x.mean(-1, keepdim=True)) / scale.clamp_min(1e-6).unsqueeze(-1))[keep].cpu().numpy()
    kept = [o for o, k in zip(owners, keep.cpu().tolist()) if k]
    return normalized, [(sid, label, kept.count(sid)) for sid, label in ids]


def set_metadata(path):
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    scalar = lambda v: v.reshape(-1)[0] if isinstance(v, np.ndarray) else v
    events = []
    for e in np.atleast_1d(mat["event"]):
        value = int(scalar(e.type))
        suffix = str(value).zfill(3)[-3:] if value >= 0 else ""
        category = "Sample" if suffix in {"101", "102"} else "Response" if suffix in {"001", "007"} else "Other"
        events.append((float(scalar(e.latency)), category))
    return dict(nbchan=int(mat["nbchan"]), pnts=int(mat["pnts"]), trials=int(mat["trials"]), srate=float(mat["srate"]),
                fdt=path.parent / str(mat["data"]), channels=[str(c.labels).upper() for c in np.atleast_1d(mat["chanlocs"])],
                events=events, subject=int(re.search(r"\d{3}", path.name).group(0)))


def intervals(rec):
    events, out = rec["events"], []
    for i, (latency, category) in enumerate(events):
        if category != "Response":
            continue
        later = [j for j in range(i + 1, len(events)) if events[j][1] == "Sample" and events[j][0] > latency]
        if not later:
            continue
        j = later[0]
        response, sample = (latency - 1.0) / rec["srate"], (events[j][0] - 1.0) / rec["srate"]
        if sample > response and 1 <= latency <= rec["pnts"] and 1 <= events[j][0] <= rec["pnts"]:
            out.append((float(f"{response:.12g}"), float(f"{sample:.12g}")))
    for k, (response, sample) in enumerate(out, 1):
        start = int(math.ceil((response + 0.25) * 128 - 1e-09))
        end = int(math.floor((sample - 0.1) * 128 + 1e-09))
        for n in range(max(0, (end - start) // 192)):
            yield k, start + n * 192


def hard_qc(x):
    delta = x[:, :, 1:] - x[:, :, :-1]
    index = torch.arange(x.shape[-1], device=x.device)[None, None, :]
    starts = torch.cat([torch.ones_like(x[:, :, :1], dtype=torch.bool), delta != 0], dim=-1)
    runs = (index - torch.cummax(torch.where(starts, index, 0), dim=-1).values + 1).amax(-1)
    lo, hi, std = x.amin(-1), x.amax(-1), x.std(-1, correction=0)
    extremes = ((x == lo[:, :, None]) | (x == hi[:, :, None])).double().mean(-1)
    rules = [~torch.isfinite(x).all((1, 2)), (std < .05).any(1), ((hi - lo) < .5).any(1),
             ((delta == 0).double().mean(-1) >= .30).any(1), (runs >= .33 * 192).any(1), (x.abs().amax(-1) > 750).any(1),
             ((hi - lo) > 1500).any(1), (delta.abs().amax(-1) > 400).any(1),
             ((extremes >= .10) & (runs.double() / 192 >= .10)).any(1)]
    return ~torch.stack(rules).any(0)


def build_private(root):
    labels = list(csv.DictReader((root / "labels.csv").open()))
    ids = [int(r["subject_id"]) for r in labels]
    split = json.loads((root / "split.json").read_text())["folds"][0]
    paths = sorted((root / "EEG").rglob("*.set"), key=lambda p: p.relative_to(root / "EEG").as_posix().casefold())

    def process(path):
        rec = set_metadata(path)
        geometry = list(intervals(rec))
        if not geometry:
            return np.empty((0, 16, 192)), []
        mem = np.memmap(rec["fdt"], dtype="<f4", mode="r", shape=(rec["nbchan"], rec["pnts"] * rec["trials"]), order="F")
        data = np.asarray(mem[[rec["channels"].index(c) for c in CHANNELS["private"]]], dtype=np.float64)
        b, a = signal.iirnotch(50.0, 30.0, fs=rec["srate"])
        data = signal.filtfilt(b, a, data, axis=-1, padtype="odd")
        data = signal.sosfiltfilt(signal.butter(4, [0.5, 45.0], btype="bandpass", fs=rec["srate"], output="sos"), data,
                                  axis=-1, padtype="odd")
        data = signal.resample_poly(data, 32, 125, axis=-1, window=("kaiser", 5.0), padtype="constant")
        return np.stack([data[:, s:s + 192] for _, s in geometry]), [(rec["subject"], path.stem, k, s) for k, s in geometry]

    pieces, rows = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for a, r in pool.map(process, paths):
            if len(a):
                pieces.append(a)
                rows += r
    x = torch.as_tensor(np.concatenate(pieces), device="cuda")
    keep = hard_qc(x)
    retained = x[keep].float().cpu().numpy()
    accepted = [r for r, k in zip(rows, keep.cpu().tolist()) if k]
    order = [sorted([i for i, r in enumerate(accepted) if r[0] == sid], key=lambda i: accepted[i][1:]) for sid in ids]
    x = torch.as_tensor(np.concatenate([retained[o] for o in order]), device="cuda", dtype=torch.float64)
    car = x - x.mean(1, keepdim=True)
    owners = torch.tensor(sum([[sid] * len(o) for sid, o in zip(ids, order)], []), device="cuda")
    fit = torch.isin(owners, torch.tensor(split["train"] + split["validation"], device="cuda"))
    values = car[fit].permute(1, 0, 2).reshape(16, -1)
    center = torch.quantile(values, .5, dim=1)
    scale = (torch.quantile((values - center[:, None]).abs(), .5, dim=1) * 1.4826).clamp_min(1e-6)
    normalized = ((car - center[None, :, None]) / scale[None, :, None]).float().cpu().numpy()
    return normalized, [(str(sid), int(r["label"]), len(o)) for sid, r, o in zip(ids, labels, order)]


def save(out, name, split, x, subjects):
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    spec = json.loads(split.read_bytes())
    if "folds_by_filename_rank" in spec:
        # Public download filenames supply the subject IDs at preparation time.
        names = sorted(sid for sid, _, _ in subjects)
        folds = [{part: [names[i] for i in ranks] for part, ranks in fold.items()}
                 for fold in spec["folds_by_filename_rank"]]
        (folder / "split.json").write_text(json.dumps({"folds": folds}, indent=1) + "\n")
    else:
        (folder / "split.json").write_bytes(split.read_bytes())
    np.save(folder / "x.npy", x, allow_pickle=False)
    with (folder / "subjects.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_id", "label", "windows"])
        w.writerows(subjects)
    (folder / "meta.json").write_text(json.dumps({"channels": CHANNELS[name], "samples": x.shape[-1]}) + "\n")
    print(name, len(subjects), "subjects", len(x), "windows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--private", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    for name in ("ASZED", "RepOD", "MSU"):
        save(a.out, name, Path(__file__).resolve().parents[1] / "splits" / f"{name}.json", *build_public(name, a.raw))
    if a.private:
        save(a.out, "private", a.private / "split.json", *build_private(a.private))
