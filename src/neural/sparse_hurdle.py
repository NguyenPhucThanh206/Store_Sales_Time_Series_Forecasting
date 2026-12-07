import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .seasonal_hurdle import SeasonalHistory


class SparseHistory(SeasonalHistory):
    def __init__(self, panel, directory, cutoff, variant):
        super().__init__(panel, directory, cutoff, variant="recent")
        self.variant = variant
        # Tại mốc o, last[o - 1] chỉ tổng hợp doanh số trước o.
        day = np.arange(cutoff, dtype=np.int32)[:, None, None]
        self.last = np.maximum.accumulate(np.where((self.log > 0) & self.valid, day, -365), axis=0)
        hist = self.log[max(0, cutoff - 180) : cutoff]
        valid = self.valid[max(0, cutoff - 180) : cutoff]
        count = valid.sum((0, 1)).clip(min=1)
        mu = hist.sum((0, 1)) / count
        self.sparsity = 1 - (hist > 0).sum((0, 1)) / count
        self.volatility = np.sqrt(np.maximum((hist**2).sum((0, 1)) / count - mu**2, 0))

    def features(self, origin, target, store):
        x, cal, ids = super().features(origin, target, store)
        anchor = x[:, :, 0]
        last = self.last[origin - 1, store]
        age = np.minimum(origin[:, None] - last, 366)
        old = self.log[np.maximum(last, 0), store[:, None], np.arange(self.nfam)[None, :]]
        old = np.where(last >= 0, old, 0)
        extra = [np.log1p(age), old - anchor, (last >= 0).astype("float32")]
        # Tính tỷ lệ có bán và mức bán dương theo cùng thứ, kèm độ trễ cùng kỳ.
        for weeks in (4, 12):
            lag = origin[:, None] + ((target - origin) % 7)[:, None] - 7 * np.arange(1, weeks + 1)[None, :]
            zz = self.log[lag, store[:, None]]
            vv = self.valid[lag, store[:, None]]
            pp = (zz > 0) & vv
            extra.extend(
                (pp.sum(1) / np.maximum(vv.sum(1), 1), (zz * pp).sum(1) / np.maximum(pp.sum(1), 1) - anchor)
            )
        for back in (364, 728):
            lag = target - back
            valid = (lag >= 0)[:, None] & self.valid[np.maximum(lag, 0), store]
            zz = self.log[np.maximum(lag, 0), store]
            promo = self.schedule[np.maximum(lag, 0), store]
            extra.extend(
                (
                    np.where(valid, zz - anchor, 0),
                    valid.astype("float32"),
                    np.where(valid, promo - self.schedule[target, store], 0),
                )
            )
        # Lấy mức bán dương trong 56 ngày gần nhất làm mốc dự báo.
        left = origin - 56
        total = self.sales_totals[1][origin, store] - self.sales_totals[1][left, store]
        positive = self.positive[1][origin, store] - self.positive[1][left, store]
        observed = self.counts[1][origin, store] - self.counts[1][left, store]
        pa = (total + 2 * anchor) / (positive + 2)
        rate = (positive + 0.5) / (observed + 1)
        extra.extend((pa, np.clip(rate, 0.005, 0.995)))
        return np.concatenate([x, np.stack(extra, -1)], -1).astype("float32"), cal, ids

    def sampled_training(self, rng, n):
        earliest = max(200, self.cutoff - 1100)
        pool = np.arange(earliest, self.cutoff)
        distance = np.abs((pool - (self.cutoff + 7) + 182) % 365 - 182)
        season = pool[distance <= 55]
        u = rng.random(n)
        target = rng.choice(pool, n)
        recent = u < (0.65 if self.variant == "balanced" else 0.50)
        target[recent] = rng.integers(max(earliest, self.cutoff - 300), self.cutoff, recent.sum())
        near = (~recent) & (u < 0.88)
        if len(season):
            target[near] = rng.choice(season, near.sum())
        origin = target - rng.integers(self.horizon, size=n)
        store = rng.integers(self.nstore, size=n)
        keep = self.opened[target, store]
        target, origin, store = target[keep], origin[keep], store[keep]
        assert len(store) > 0 and (target < self.cutoff).all()
        first = self.features(origin[:1], target[:1], store[:1])
        out = [np.empty((len(store), *v.shape[1:]), v.dtype) for v in first]
        for i in range(0, len(store), 192):
            sl = slice(i, i + 192)
            for dest, val in zip(out, self.features(origin[sl], target[sl], store[sl])):
                dest[sl] = val
        return [torch.from_numpy(a) for a in (*out, self.log[target, store], self.valid[target, store])]


class DualHurdle(nn.Module):
    def __init__(self, hist, nfeat, ncal, mean, scale):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        width = 64
        self.register_buffer("family_ids", torch.arange(f))
        self.register_buffer("staple", torch.from_numpy(hist.staple))
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.family = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 8)
        self.store = nn.Embedding(s, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.kind = nn.Embedding(int(hist.store_kind.max() + 1), 4)
        self.local = nn.Sequential(nn.Linear(nfeat + 24, width), nn.SiLU(), nn.Linear(width, width))
        self.context = nn.Sequential(nn.Linear(ncal + 26 + 4 * f, 96), nn.SiLU(), nn.Linear(96, width))
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, 96),
                    nn.SiLU(),
                    nn.Dropout(0.055),
                    nn.Linear(96, width),
                )
                for _ in range(2)
            ]
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 3))
        self.read = nn.Parameter(torch.zeros(f, 3, width))
        self.traffic = nn.Linear(width, 1)
        self.mix = nn.Parameter(torch.zeros(f))
        self.linear = nn.Linear(nfeat, 3, bias=False)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, cal, ids):
        norm = ((x - self.mean) / self.scale).clamp(-8, 8)
        f = self.family_ids
        emb = self.family(f).expand(len(x), -1, -1)
        ser = self.series(ids[:, 0, None] * len(f) + f)
        ctx = self.context(
            torch.cat(
                [
                    cal,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
                    self.kind(ids[:, 3]),
                    norm[:, :, [0, 1, 10, 13]].flatten(1),
                ],
                -1,
            )
        )
        h = self.local(torch.cat([norm, emb, ser], -1)) + ctx[:, None, :]
        for block in self.blocks:
            h = h + block(h)
        d = self.output(h) + torch.einsum("bfh,fkh->bfk", h, self.read) + self.linear(norm)
        occ = torch.logit(x[:, :, -1].clamp(0.005, 0.995)) + d[:, :, 0]
        pos = (x[:, :, -2] + d[:, :, 1]).clamp(0, 18)
        direct = (x[:, :, 0] + d[:, :, 2]).clamp(0, 18)
        hurdle = occ.sigmoid() * pos
        alpha = 0.2 + 0.6 * self.mix.sigmoid()
        pred = alpha * direct + (1 - alpha) * hurdle
        return pred, occ, pos, direct, hurdle, self.traffic(ctx).squeeze(-1)


def train_sparse_hurdle(
    panel, directory, cutoff, variant, steps=4800, samples=90000, seed=1, threads=2, batch=96
):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = SparseHistory(panel, directory, cutoff, variant)
    x, cal, ids, y, valid = hist.sampled_training(rng, samples)
    xt = hist.test_features()
    # Chỉ lấy thống kê chuẩn hóa từ tập huấn luyện và giới hạn giá trị cực đoan.
    idx = rng.choice(len(x), size=min(4096, len(x)), replace=False)
    sub = x[idx]
    mean = sub.mean(0)
    scale = sub.std(0, unbiased=False).clamp_min(0.15)
    del sub
    model = DualHurdle(hist, x.shape[-1], cal.shape[-1], mean, scale)
    weights = np.ones(hist.nfam, dtype="float32")
    if variant == "sparse":
        weights = 1 + 0.65 * hist.sparsity + 0.30 * np.clip(hist.volatility, 0, 2)
        weights = (weights / weights.mean()).astype("float32")
    fw = torch.from_numpy(weights)[None, :]
    del hist
    opt = torch.optim.AdamW(model.parameters(), lr=0.0014, weight_decay=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00007)
    snapshots = []
    marks = {max(1, int(steps * 0.75)), max(1, int(steps * 0.875)), steps}
    for step in range(1, steps + 1):
        row = torch.randint(len(x), (batch,))
        xx = x[row]
        yy = y[row]
        vv = valid[row].float() * fw
        positive = (yy > 0).float()
        inc = positive * vv
        pred, occ, pos, direct, hurdle, traffic = model(xx, cal[row], ids[row])
        den = vv.sum().clamp_min(1)
        mse = ((pred - yy).square() * vv).sum() / den
        aux = (((direct - yy).square() + (hurdle - yy).square()) * vv).sum() / den
        ce = (F.binary_cross_entropy_with_logits(occ, positive, reduction="none") * vv).sum() / den
        pl = ((pos - yy).square() * inc).sum() / inc.sum().clamp_min(1)
        ty = (yy[:, model.staple] - xx[:, model.staple, 0]).mean(-1)
        loss = (
            mse
            + 0.10 * aux
            + (0.12 if variant == "sparse" else 0.07) * ce
            + 0.05 * pl
            + 0.04 * (traffic - ty).square().mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()
        if step in marks:
            model.eval()
            with torch.inference_mode():
                snapshots.append(
                    torch.cat(
                        [model(*(v[i : i + 96] for v in xt))[0] for i in range(0, len(xt[0]), 96)]
                    ).numpy()
                )
            model.train()
        if step % max(1, steps // 4) == 0:
            print(f"{variant} step {step}/{steps} weighted logMSE={mse.item():.5f}", flush=True)
    out = np.mean(snapshots, 0).reshape(panel.horizon, len(panel.stores), len(panel.families))
    assert np.isfinite(out).all() and (out >= 0).all()
    return out
