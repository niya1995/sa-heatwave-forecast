"""CNN encoder–decoder land–atmosphere model with step-aware FiLM fusion (Fig. 7).

Differences from the paper, all forced by the regional set-up:
  * replicate padding instead of geocyclic padding (a regional box does not
    wrap around the globe);
  * the land-sea mask is multiplied onto soil outputs so ocean stays zero
    during autoregressive rollouts.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .variables import DIAGNOSTIC, LAND_GROUPS, SOIL, all_channels, groups_for


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
class PartialConv2d(nn.Module):
    """Partial convolution (Liu et al. 2018): ignores masked-out (ocean) pixels."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, bias=False)
        self.bias = nn.Parameter(torch.zeros(cout))
        self.k = k
        self.register_buffer("ones", torch.ones(1, 1, k, k))

    def forward(self, x, mask):
        p = self.k // 2
        xp = F.pad(x * mask, (p, p, p, p), mode="replicate")
        mp = F.pad(mask, (p, p, p, p), mode="replicate")
        with torch.no_grad():
            msum = F.conv2d(mp, self.ones)
            new_mask = (msum > 0).to(x.dtype)
            ratio = (self.k * self.k) / msum.clamp(min=1.0)
        out = self.conv(xp) * ratio * new_mask + self.bias.view(1, -1, 1, 1) * new_mask
        return out, new_mask


class ConvBlock(nn.Module):
    """Padding -> Conv2D (or partial conv) -> BatchNorm -> GELU (Fig. 7b/d)."""

    def __init__(self, cin, cout, partial=False):
        super().__init__()
        self.partial = partial
        self.conv = PartialConv2d(cin, cout) if partial else nn.Conv2d(cin, cout, 3)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x, mask=None):
        if self.partial:
            x, mask = self.conv(x, mask)
        else:
            x = self.conv(F.pad(x, (1, 1, 1, 1), mode="replicate"))
        x = F.gelu(self.bn(x))
        return (x, mask) if self.partial else x


class Encoder(nn.Module):
    """3 scales: (Block x2) -> pool -> (Block x2) -> pool -> (Block x2)."""

    def __init__(self, cin, b, partial=False):
        super().__init__()
        self.partial = partial
        w = [b, 2 * b, 4 * b]
        self.blocks = nn.ModuleList()
        prev = cin
        for c in w:
            self.blocks.append(nn.ModuleList([ConvBlock(prev, c, partial), ConvBlock(c, c, partial)]))
            prev = c

    def forward(self, x, mask=None):
        feats = []
        for lvl, (b1, b2) in enumerate(self.blocks):
            if lvl > 0:
                x = F.max_pool2d(x, 2)
                if self.partial:
                    mask = F.max_pool2d(mask, 2)
            if self.partial:
                x, mask = b1(x, mask)
                x, mask = b2(x, mask)
            else:
                x = b2(b1(x))
            feats.append(x)
        return feats


class Decoder(nn.Module):
    """(Upsample + skip -> Block x2) x 2 -> Conv 1x1 (Fig. 7d)."""

    def __init__(self, b, cout):
        super().__init__()
        self.up1 = nn.ModuleList([ConvBlock(4 * b + 2 * b, 2 * b), ConvBlock(2 * b, 2 * b)])
        self.up2 = nn.ModuleList([ConvBlock(2 * b + b, b), ConvBlock(b, b)])
        self.out = nn.Conv2d(b, cout, 1)

    def forward(self, f):
        x = f[2]
        for blocks, skip in ((self.up1, f[1]), (self.up2, f[0])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], 1)
            for blk in blocks:
                x = blk(x)
        return self.out(x)


def step_embedding(t, dim):
    """Sinusoidal embedding of the lead time t (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], 1)


class StepFiLMFusion(nn.Module):
    """Step-aware FiLM gated fusion of two feature maps (Fig. 7c).

    Norm & concat -> 1x1 conv gives gating logits; the lead-time embedding is
    projected to (gamma, beta) which modulate those logits; a sigmoid gate mixes
    the two inputs; a Conv-ReLU-Conv head refines the result.
    """

    def __init__(self, ch, emb_dim):
        super().__init__()
        self.n1, self.n2 = nn.BatchNorm2d(ch), nn.BatchNorm2d(ch)
        self.logits = nn.Conv2d(2 * ch, ch, 1)
        self.film = nn.Linear(emb_dim, 2 * ch)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.head1 = nn.Conv2d(ch, ch, 3)
        self.head2 = nn.Conv2d(ch, ch, 3)

    def forward(self, x1, x2, emb):
        z = self.logits(torch.cat([self.n1(x1), self.n2(x2)], 1))
        g, b = self.film(emb).chunk(2, 1)
        z = z * (1 + g[..., None, None]) + b[..., None, None]
        gate = torch.sigmoid(z)
        f = gate * x1 + (1 - gate) * x2
        h = self.head2(F.relu(self.head1(F.pad(f, (1, 1, 1, 1), mode="replicate"))))
        return f + F.pad(h, (1, 1, 1, 1), mode="replicate")


# --------------------------------------------------------------------------
# Full model
# --------------------------------------------------------------------------
class HeatwaveNet(nn.Module):
    def __init__(self, model_type, land_mask, base=32, emb_dim=64):
        super().__init__()
        self.model_type = model_type
        self.groups = groups_for(model_type)
        self.out_names = all_channels(self.groups)
        self.in_names = [n for n in self.out_names if n not in DIAGNOSTIC]
        self.emb_dim = emb_dim
        b = base
        widths = [b, 2 * b, 4 * b]
        self.register_buffer("land", torch.as_tensor(land_mask, dtype=torch.float32)[None, None])

        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.grp_in, self.grp_out, self.grp_res = {}, {}, {}
        for g, names in self.groups.items():
            ins = [n for n in names if n not in DIAGNOSTIC]
            self.grp_in[g] = [self.in_names.index(n) for n in ins]
            self.grp_out[g] = [self.out_names.index(n) for n in names]
            # (position in group output, position in global input) for residuals
            self.grp_res[g] = [(k, self.in_names.index(n)) for k, n in enumerate(names)
                               if n not in DIAGNOSTIC]
            self.encoders[g] = Encoder(len(ins), b, partial=g in LAND_GROUPS)
            self.decoders[g] = Decoder(b, len(names))
        self.soil_out = [i for i, n in enumerate(self.out_names) if n in SOIL]

        self.emb_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.GELU(), nn.Linear(emb_dim, emb_dim))
        mk = lambda: nn.ModuleList([StepFiLMFusion(w, emb_dim) for w in widths])  # noqa: E731
        if model_type == "coupled":
            self.fuse_a = mk()   # atm_total + land_total
            self.fuse_b = mk()   # atm_anom + land_anom
        self.fuse_c = mk()       # central fusion
        self.fuse_dec = nn.ModuleDict({g: mk() for g in self.groups})

    def forward(self, x, step):
        """x: (B, Cin, H, W) normalized inputs; step: (B,) lead time in days (1..7)."""
        B = x.shape[0]
        emb = self.emb_mlp(step_embedding(step, self.emb_dim))
        mask = self.land.expand(B, 1, -1, -1)
        feats = {}
        for g, enc in self.encoders.items():
            xg = x[:, self.grp_in[g]]
            feats[g] = enc(xg, mask) if g in LAND_GROUPS else enc(xg)

        shared = []
        for lvl in range(3):
            if self.model_type == "coupled":
                a = self.fuse_a[lvl](feats["atm_total"][lvl], feats["land_total"][lvl], emb)
                bb = self.fuse_b[lvl](feats["atm_anom"][lvl], feats["land_anom"][lvl], emb)
            else:
                a, bb = feats["atm_total"][lvl], feats["atm_anom"][lvl]
            shared.append(self.fuse_c[lvl](a, bb, emb))

        out = x.new_zeros(B, len(self.out_names), *x.shape[-2:])
        for g, dec in self.decoders.items():
            f = [self.fuse_dec[g][lvl](shared[lvl], feats[g][lvl], emb) for lvl in range(3)]
            y = dec(f)
            # residual connection, except for the diagnostic precipitation
            res = torch.zeros_like(y)
            for k, i_in in self.grp_res[g]:
                res[:, k] = x[:, i_in]
            out[:, self.grp_out[g]] = y + res
        if self.soil_out:
            out[:, self.soil_out] = out[:, self.soil_out] * self.land[:, 0]
        return out

    def next_input(self, y):
        """Turn an output (all channels incl. precipitation) into the next input."""
        return y[:, [self.out_names.index(n) for n in self.in_names]]


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
