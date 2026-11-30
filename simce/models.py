import math

import torch
from torch import nn
from torch.nn import functional as F


def sinusoid(length, width):
    phase = torch.arange(length)[:, None] * torch.exp(
        torch.arange(0, width, 2) * (-math.log(10000.0) / width))
    out = torch.zeros(length, width)
    out[:, 0::2], out[:, 1::2] = phase.sin(), phase.cos()
    return out


class EEGNet(nn.Module):
    def __init__(self, channels, samples, width=128, dropout=0.1):
        super().__init__()
        f1, f2 = width // 2, width
        self.temporal = nn.Sequential(nn.Conv2d(1, f1, (1, 64), padding="same", bias=False), nn.BatchNorm2d(f1))
        self.spatial = nn.Conv2d(f1, f2, (channels, 1), groups=f1, bias=False)
        self.features = nn.Sequential(nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
                                      nn.Conv2d(f2, f2, (1, 16), padding="same", groups=f2, bias=False),
                                      nn.Conv2d(f2, f2, 1, bias=False), nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, 8)),
                                      nn.Dropout(dropout), nn.Flatten())
        self.head = nn.Linear(f2 * (samples // 32), 2)

    def forward(self, x):
        return self.head(self.features(self.spatial(self.temporal(x[:, None]))))

    @torch.no_grad()
    def constrain(self):
        for weight, limit in [(self.spatial.weight, 1.0), (self.head.weight, 0.25)]:
            norm = weight.flatten(1).norm(dim=1)
            scale = torch.where(norm > limit, limit / norm, torch.ones_like(norm))
            weight.mul_(scale.reshape(-1, *([1] * (weight.ndim - 1))))


class SimCE(nn.Module):
    def __init__(self, channels, samples, width=128, blocks=2, kernel=8, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(channels, width, kernel, padding=kernel // 2, bias=False),
                                  nn.BatchNorm1d(width), nn.ReLU())
        layers = []
        for i in range(blocks):
            out = int(width * 1.414) if i > 0 else width
            layers += [nn.Conv1d(width, out, kernel, padding=kernel // 2, bias=False),
                       nn.BatchNorm1d(out), nn.MaxPool1d(2), nn.ReLU(),
                       nn.Conv1d(out, out, kernel, padding=kernel // 2, bias=False),
                       nn.BatchNorm1d(out), nn.ReLU()]
            width = out
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Linear(width, 2) if dropout is None else nn.Sequential(nn.Dropout(dropout), nn.Linear(width, 2))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean(-1))


def conv_bn_relu(cin, cout, kernel):
    return [nn.Conv1d(cin, cout, kernel, padding=kernel // 2, bias=False), nn.BatchNorm1d(cout), nn.ReLU()]


class StemAverageFirst(nn.Module):
    def __init__(self, width, kernel):
        super().__init__()
        self.encode = nn.Sequential(*conv_bn_relu(1, width, kernel))

    def forward(self, x):
        return self.encode(x.mean(1, keepdim=True))


class StemEncodeFirst(nn.Module):
    def __init__(self, width, kernel):
        super().__init__()
        self.encode = nn.Sequential(*conv_bn_relu(1, width, kernel))

    def forward(self, x):
        b, c, t = x.shape
        y = self.encode(x.reshape(b * c, 1, t))
        return y.reshape(b, c, y.shape[1], y.shape[2]).mean(1)


class MixerBlock(nn.Module):
    def __init__(self, width, out, length):
        super().__init__()
        self.norm_t = nn.LayerNorm(length)
        self.token = nn.Linear(length, length)
        self.pool = nn.AvgPool1d(2)
        self.norm_c = nn.LayerNorm(width)
        self.channel = nn.Linear(width, out)
        self.act = nn.GELU()

    def forward(self, x):
        x = x + self.token(self.act(self.norm_t(x)))
        x = self.pool(x)
        y = self.channel(self.act(self.norm_c(x.transpose(1, 2))))
        return y.transpose(1, 2)


class AblationNet(nn.Module):
    def __init__(self, stem, block, channels, samples, width=128, kernel=8, blocks=2, dropout=None):
        super().__init__()
        self.stem = {"S0": lambda: nn.Sequential(*conv_bn_relu(channels, width, kernel)),
                     "S1": lambda: StemAverageFirst(width, kernel), "S2": lambda: StemEncodeFirst(width, kernel)}[stem]()
        length = samples + 1
        layers, w = [], width
        for i in range(blocks):
            if block == "B0":
                out = int(w * 1.414) if i > 0 else w
                layers += [nn.Conv1d(w, out, kernel, padding=kernel // 2, bias=False),
                           nn.BatchNorm1d(out), nn.MaxPool1d(2), nn.ReLU(),
                           nn.Conv1d(out, out, kernel, padding=kernel // 2, bias=False),
                           nn.BatchNorm1d(out), nn.ReLU()]
            elif block == "B1":
                out = w
                layers += [nn.AvgPool1d(2)]
            else:
                out = int(w * 1.414) if i > 0 else w
                layers += [MixerBlock(w, out, length)]
            length //= 2
            w = out
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Linear(w, 2) if dropout is None else nn.Sequential(nn.Dropout(dropout), nn.Linear(w, 2))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean(-1))


class CoTAR(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin1, self.lin2 = nn.Linear(width, width), nn.Linear(width, width // 4)
        self.lin3, self.lin4 = nn.Linear(width + width // 4, width), nn.Linear(width, width)

    def forward(self, x):
        core = self.lin2(F.gelu(self.lin1(x)))
        core = (core * core.softmax(1)).sum(1, keepdim=True).expand(-1, x.shape[1], -1)
        return self.lin4(F.gelu(self.lin3(torch.cat((x, core), -1))))


class TeChBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.attn = CoTAR(width)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * width, width), nn.Dropout(dropout))

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        return self.norm2(x + self.mlp(x))


class TeCh(nn.Module):
    def __init__(self, channels, samples, width=128, layers=2, dropout=0.1, patch=12):
        super().__init__()
        self.patch = patch
        self.register_buffer("channel_position", sinusoid(channels, samples))
        self.channel_embedding = nn.Linear(samples, width)
        self.temporal_embedding = nn.Conv2d(1, width, (channels, patch), stride=(1, patch), bias=False)
        nn.init.kaiming_normal_(self.temporal_embedding.weight, mode="fan_in", nonlinearity="leaky_relu")
        self.channel_encoder = nn.Sequential(*[TeChBlock(width, dropout) for _ in range(layers)])
        self.temporal_encoder = nn.Sequential(*[TeChBlock(width, dropout) for _ in range(layers)])
        self.head = nn.Linear(width, 2)

    def forward(self, x):
        x = x + self.channel_position
        channel = self.channel_encoder(self.channel_embedding(x)).mean(1)
        patches = self.temporal_embedding(F.pad(x, (0, self.patch), mode="replicate")[:, None])
        temporal = self.temporal_encoder(patches.squeeze(2).transpose(1, 2)).mean(1)
        return self.head(channel + temporal)


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, x, previous=None):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(d // self.heads)
        if previous is not None:
            scores = scores + previous
        weights = F.dropout(scores.softmax(-1), self.dropout, self.training)
        out = (weights @ v).transpose(1, 2).reshape(b, n, d)
        return self.output(out), scores


class MedBlock(nn.Module):
    def __init__(self, scales, width, heads, dropout):
        super().__init__()
        self.intra = nn.ModuleList([Attention(width, heads, dropout) for _ in range(scales)])
        self.inter = Attention(width, heads, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(2 * width, width), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)

    def forward(self, xs):
        ys = [attn(x)[0] for attn, x in zip(self.intra, xs)]
        routers = self.inter(torch.cat([y[:, -1:] for y in ys], 1))[0]
        ys = [torch.cat([y[:, :-1], routers[:, i:i + 1]], 1) for i, y in enumerate(ys)]
        xs = [self.norm1(x + self.drop(y)) for x, y in zip(xs, ys)]
        return [self.norm2(x + self.ff(x)) for x in xs]


class Medformer(nn.Module):
    def __init__(self, channels, samples, width=128, layers=2, heads=8, dropout=0.1):
        super().__init__()
        self.patches = (16, 32, 64)
        self.register_buffer("channel_position", sinusoid(channels, samples))
        self.register_buffer("time_position", sinusoid(samples // 16 + 1, width))
        self.embedding = nn.ModuleList([nn.Conv2d(1, width, (channels, s), stride=(1, s), bias=False)
                                        for s in self.patches])
        for conv in self.embedding:
            nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="leaky_relu")
        self.scale_embedding = nn.Parameter(torch.randn(3, 1, width))
        self.blocks = nn.ModuleList([MedBlock(3, width, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Flatten(), nn.Linear(3 * width, 2))

    def forward(self, x):
        x = x + self.channel_position
        xs = []
        for i, (s, conv) in enumerate(zip(self.patches, self.embedding)):
            y = conv(F.pad(x, (0, s), mode="replicate")[:, None]).squeeze(2).transpose(1, 2)
            xs.append(y + self.time_position[:y.shape[1]] + self.scale_embedding[i])
        for block in self.blocks:
            xs = block(xs)
        return self.head(self.norm(torch.stack([y[:, -1] for y in xs], 1)))


class PatchBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.attn = Attention(width, heads, 0.0)
        self.norm1, self.norm2 = nn.BatchNorm1d(width), nn.BatchNorm1d(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, previous):
        y, scores = self.attn(x, previous)
        x = self.norm1((x + self.drop(y)).transpose(1, 2)).transpose(1, 2)
        x = self.norm2((x + self.drop(self.ff(x))).transpose(1, 2)).transpose(1, 2)
        return x, scores


class PatchTST(nn.Module):
    def __init__(self, channels, samples, width=128, layers=2, heads=8, dropout=0.1, patch=16, stride=8):
        super().__init__()
        self.patch, self.stride = patch, stride
        count = (samples - patch) // stride + 1
        self.embedding = nn.Linear(patch, width)
        self.position = nn.Parameter(torch.empty(count, width).uniform_(-0.02, 0.02))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([PatchBlock(width, heads, dropout) for _ in range(layers)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels * width, 2))

    def forward(self, x):
        b, c, t = x.shape
        x = self.embedding(x.unfold(-1, self.patch, self.stride)).flatten(0, 1)
        x = self.drop(x + self.position)
        scores = None
        for block in self.blocks:
            x, scores = block(x, scores)
        return self.head(x[:, -1].reshape(b, -1))


MODELS = {"SimCE": SimCE, "EEGNet": EEGNet, "TeCh": TeCh, "Medformer": Medformer, "PatchTST": PatchTST}


def build(name, channels, samples, width, dropout, variant=None):
    if variant and variant != "S0B0":
        return AblationNet(variant[:2], variant[2:], channels, samples, width, dropout=dropout)
    return MODELS[name](channels, samples, width=width, dropout=dropout)
