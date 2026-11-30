import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.transforms import Resample
from transformers import AutoModel

FM = ("REVE", "CBraMod", "LaBraM")
LABRAM_CHANNELS = [
    "FP1", "FPZ", "FP2", "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ", "AF2", "AF4", "AF6", "AF8", "AF10", "F9", "F7", "F5",
    "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10", "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8",
    "FT10", "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "T10", "TP9", "TP7", "CP5", "CP3", "CP1", "CPZ",
    "CP2", "CP4", "CP6", "TP8", "TP10", "P9", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10", "PO9", "PO7",
    "PO5", "PO3", "PO1", "POZ", "PO2", "PO4", "PO6", "PO8", "PO10", "O1", "OZ", "O2", "O9", "CB1", "CB2", "IZ", "O10",
    "T3", "T5", "T4", "T6", "M1", "M2", "A1", "A2", "CFC1", "CFC2", "CFC3", "CFC4", "CFC5", "CFC6", "CFC7", "CFC8",
    "CCP1", "CCP2", "CCP3", "CCP4", "CCP5", "CCP6", "CCP7", "CCP8", "T1", "T2", "FTT9h", "TTP7h", "TPP9h", "FTT10h",
    "TPP8h", "TPP10h", "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FP1-F3", "F3-C3",
    "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2"]
HF = "https://huggingface.co/{}/resolve/{}/{}"
WEIGHTS = [
    ("cbramod/pretrained_weights.pth", HF.format("weighting666/CBraMod", "500543c7e30bda1b22bfd51a49301b238dee21fd", "pretrained_weights.pth"),
     "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"),
    ("labram/labram-base.pth", "https://github.com/935963004/LaBraM/raw/c431221e6cfd23dbfa9950e0180682fb322b0548/checkpoints/labram-base.pth",
     "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c"),
] + [(f"reve-base/{f}", HF.format("brain-bzh/reve-base", "fa9a2163a4b7c0a42c8e28b56077ef9c368944dc", f), h) for f, h in [
    ("model.safetensors", "8ecc650619598748286c2457f81f5c6bd12e8bb59db44f7b02af1955c44de8fe"),
    ("config.json", "5b74a19202d1aaa5d1814b26b720e4184cd0047f28a672834d390318eed05945"),
    ("configuration_reve.py", "8abbf691a2de914dccb692aa42b987d20815b52dc0642b0db1fd216df4ccbbfb"),
    ("modeling_reve.py", "207a9c51218d806ab317eabf4eb6d3234eabe887f48e541ef5580c4b9b45359f")]] + [
    (f"reve-positions/{f}", HF.format("brain-bzh/reve-positions", "befa5b57a455b77cf302daf610c2e9ed8140bace", f), h) for f, h in [
    ("model.safetensors", "4b793820b9df0998667deb6c8ce2dbb86b38221d5165c1844bc4971941b13f13"),
    ("config.json", "8e89acf4d27cf1d24815add8df771e6cf138b68846e60796db57e36f1ec8d6f8"),
    ("configuration_bank.py", "148ac1c41478be7bfbcd1575d68fcf6d75076da5dfdf9f682e6742612cc88f73"),
    ("position_bank.py", "26ad5d55fb667da7c80bcc8e8512eb35bca33054a3b3e2bcafe4775543aa1cd0"),
    ("positions.json", "f62ca8d7dd4b88e1422ea17348440a41ed0b73b9ff7d12c3b1229492c9b448a5")]]


class CBPatch(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_encoding = nn.Parameter(torch.zeros(200), requires_grad=False)
        self.positional_encoding = nn.Sequential(nn.Conv2d(200, 200, (19, 7), padding=(9, 3), groups=200))
        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, (1, 49), stride=(1, 25), padding=(0, 24)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, (1, 3), padding=(0, 1)), nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, (1, 3), padding=(0, 1)), nn.GroupNorm(5, 25), nn.GELU())
        self.spectral_proj = nn.Sequential(nn.Linear(101, 200), nn.Dropout(0.1))

    def forward(self, x):
        b, c, s, t = x.shape
        temporal = self.proj_in(x.reshape(b, 1, c * s, t)).permute(0, 2, 1, 3).reshape(b, c, s, 200)
        spectral = self.spectral_proj(torch.fft.rfft(x.float(), norm="forward").abs())
        y = temporal + spectral
        return y + self.positional_encoding(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class CBBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn_s = nn.MultiheadAttention(100, 4, dropout=0.1, batch_first=True)
        self.self_attn_t = nn.MultiheadAttention(100, 4, dropout=0.1, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(200, 800), nn.Linear(800, 200)
        self.norm1, self.norm2 = nn.LayerNorm(200), nn.LayerNorm(200)
        self.dropout, self.dropout1, self.dropout2 = nn.Dropout(0.1), nn.Dropout(0.1), nn.Dropout(0.1)

    def forward(self, x):
        b, c, s, d = x.shape
        y = self.norm1(x)
        spatial = y[..., :100].transpose(1, 2).reshape(b * s, c, 100)
        temporal = y[..., 100:].reshape(b * c, s, 100)
        spatial = self.self_attn_s(spatial, spatial, spatial, need_weights=False)[0]
        temporal = self.self_attn_t(temporal, temporal, temporal, need_weights=False)[0]
        y = torch.cat((spatial.reshape(b, s, c, 100).transpose(1, 2), temporal.reshape(b, c, s, 100)), -1)
        x = x + self.dropout1(y)
        return x + self.dropout2(self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(x))))))


class CBEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([CBBlock() for _ in range(12)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class CBraMod(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = CBPatch()
        self.encoder = CBEncoder()
        self.proj_out = nn.Sequential(nn.Linear(200, 200))

    def forward(self, x):
        return self.encoder(self.patch_embedding(x))


class LabTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, (1, 15), stride=(1, 8), padding=(0, 7))
        self.conv2 = nn.Conv2d(8, 8, (1, 3), padding=(0, 1))
        self.conv3 = nn.Conv2d(8, 8, (1, 3), padding=(0, 1))
        self.norm1, self.norm2, self.norm3 = nn.GroupNorm(4, 8), nn.GroupNorm(4, 8), nn.GroupNorm(4, 8)

    def forward(self, x):
        b, c, s, t = x.shape
        x = x.reshape(b, 1, c * s, t)
        x = F.gelu(self.norm1(self.conv1(x)))
        x = F.gelu(self.norm2(self.conv2(x)))
        x = F.gelu(self.norm3(self.conv3(x)))
        return x.permute(0, 2, 3, 1).reshape(b, c * s, 200)


class LabAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(200, 600, bias=False)
        self.q_norm, self.k_norm = nn.LayerNorm(20, eps=1e-6), nn.LayerNorm(20, eps=1e-6)
        self.proj = nn.Linear(200, 200)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 10, 20).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))


class LabMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(200, 800), nn.Linear(800, 200)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LabBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(200, eps=1e-6), nn.LayerNorm(200, eps=1e-6)
        self.attn, self.mlp = LabAttention(), LabMLP()
        self.gamma_1, self.gamma_2 = nn.Parameter(torch.ones(200)), nn.Parameter(torch.ones(200))

    def forward(self, x):
        x = x + self.gamma_1 * self.attn(self.norm1(x))
        return x + self.gamma_2 * self.mlp(self.norm2(x))


class LaBraM(nn.Module):
    def __init__(self, channel_indices):
        super().__init__()
        self.channel_indices = channel_indices
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 200))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 200))
        self.pos_embed = nn.Parameter(torch.zeros(1, 129, 200))
        self.time_embed = nn.Parameter(torch.zeros(1, 16, 200))
        self.patch_embed = LabTemporal()
        self.blocks = nn.ModuleList([LabBlock() for _ in range(12)])
        self.norm = nn.LayerNorm(200, eps=1e-6)
        self.lm_head = nn.Linear(200, 8192)

    def forward(self, x):
        b, c, s, t = x.shape
        pos = self.pos_embed[:, self.channel_indices]
        y = self.patch_embed(x)
        y = y + pos[:, 1:, None, :].expand(b, c, s, 200).reshape(b, c * s, 200)
        y = y + self.time_embed[:, :s][:, None].expand(b, c, s, 200).reshape(b, c * s, 200)
        y = torch.cat(((self.cls_token + pos[:, 1:2]).expand(b, 1, 200), y), 1)
        for block in self.blocks:
            y = block(y)
        return self.norm(y)[:, 1:].reshape(b, c, s, 200)


def encoder(name, channels, samples, weights):
    if name == "CBraMod":
        model = CBraMod()
        model.load_state_dict(torch.load(weights / "cbramod/pretrained_weights.pth", map_location="cpu", weights_only=True), strict=True)
    elif name == "LaBraM":
        model = LaBraM([0] + [LABRAM_CHANNELS.index(c.upper()) + 1 for c in channels])
        ck = torch.load(weights / "labram/labram-base.pth", map_location="cpu", weights_only=False)["model"]
        model.load_state_dict({k.removeprefix("student."): v for k, v in ck.items() if k.startswith("student.")}, strict=True)
    else:
        model, loading = AutoModel.from_pretrained(str(weights / "reve-base"), trust_remote_code=True,
                                                   local_files_only=True, output_loading_info=True)
        assert not loading["missing_keys"] and not loading["unexpected_keys"], loading
    model.eval().cuda().requires_grad_(False)
    resample = Resample(128, 200).cuda()
    positions = None
    if name == "REVE":
        bank = AutoModel.from_pretrained(str(weights / "reve-positions"), trust_remote_code=True, local_files_only=True)
        names = {n.upper(): n for n in bank.mapping}
        positions = bank([names[c.upper()] for c in channels]).cuda()
        model.overlap_size = 0 if samples == 256 else 100

    def call(batch):
        batch = resample(batch)
        if name != "REVE":
            batch = batch.unfold(-1, 200, 200 if samples == 256 else 100)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch, positions.expand(len(batch), -1, -1)) if name == "REVE" else model(batch)
        return out.float()
    return call


def extract(name, dataset, data, weights, runs):
    from .train import seed
    seed()
    meta = json.loads((data / dataset / "meta.json").read_text())
    call = encoder(name, meta["channels"], meta["samples"], weights)
    x = torch.from_numpy(np.load(data / dataset / "x.npy")).float()
    mean, flat = [], []
    with torch.inference_mode():
        for batch in x.split(128):
            out = call(batch.cuda())
            assert torch.isfinite(out).all()
            mean.append(out.flatten(1, 2).mean(1).cpu())
            flat.append(out.flatten(1).cpu())
    out = runs / "features" / name / dataset
    out.mkdir(parents=True, exist_ok=True)
    for readout, parts in (("mean", mean), ("flatten", flat)):
        np.save(out / f"{readout}.tmp.npy", torch.cat(parts).numpy())
        (out / f"{readout}.tmp.npy").rename(out / f"{readout}.npy")


def fetch(weights):
    for path, url, digest in WEIGHTS:
        target = weights / path
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, target.with_suffix(".part"))
            target.with_suffix(".part").rename(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"sha256 mismatch: {target}")
        print("ok", path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--extract", action="store_true")
    p.add_argument("--model")
    p.add_argument("--dataset")
    p.add_argument("--data", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--runs", type=Path)
    a = p.parse_args()
    if a.fetch:
        fetch(a.weights)
    if a.extract:
        extract(a.model, a.dataset, a.data, a.weights, a.runs)
