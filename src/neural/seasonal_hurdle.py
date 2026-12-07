import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .deep_panel_hurdle import RetailHistory, HurdleNet


class SeasonalHistory(RetailHistory):
    def __init__(self, panel, directory, cutoff, variant):
        super().__init__(panel, directory, cutoff, matched=True)
        self.variant = variant
        self.dates = panel.dates

    def features(self, origin, target, store):
        x, cal, ids = super().features(origin, target, store)
        mu = x[:, :, 0]
        p = self.schedule[target, store]
        extra = []
        # So khớp theo cường độ khuyến mãi thực tế; chỉ dùng doanh số trước mốc dự báo.

        for same_weekday in (False, True):
            if same_weekday:
                lag = origin[:, None] + ((target - origin) % 7)[:, None] - 7 * np.arange(1, 13)[None, :]
                age = origin[:, None] - lag
            else:
                lag = origin[:, None] - np.arange(1, 57)[None, :]
                age = origin[:, None] - lag
            assert np.all(lag < origin[:, None]) and np.all(lag >= 0)
            hist = self.log[lag, store[:, None]]
            valid = self.valid[lag, store[:, None]]
            oldpromo = self.schedule[lag, store[:, None]]
            w = np.exp(-np.abs(oldpromo - p[:, None, :]) * 1.1 - age[:, :, None] / 42) * valid
            den = w.sum(1)
            smooth = den + 2
            extra.extend(
                (
                    (w * hist).sum(1) / smooth + 2 * mu / smooth - mu,
                    (w * (hist > 0)).sum(1) / smooth,
                    np.log1p(den),
                    (w * (oldpromo - p[:, None, :])).sum(1) / smooth,
                )
            )
        # Ước lượng thay đổi so với cùng kỳ năm trước trên chính chuỗi đang xét.
        for width in (14, 42):
            for back in (364,):
                e = np.maximum(origin - back, 0)
                l = np.maximum(e - width, 0)
                old = self.sales_totals[1][e, store] - self.sales_totals[1][l, store]
                count = self.counts[1][e, store] - self.counts[1][l, store]
                recent = self.sales_totals[1][origin, store] - self.sales_totals[1][origin - width, store]
                nr = self.counts[1][origin, store] - self.counts[1][origin - width, store]
                extra.extend(
                    (
                        np.where(count >= 4, recent / np.maximum(nr, 1) - old / np.maximum(count, 1), 0),
                        count / width,
                    )
                )
        return np.concatenate([x, np.stack(extra, -1)], axis=-1).astype("float32"), cal, ids

    def sampled_training(self, rng, n):
        earliest = max(200, self.cutoff - 1100)
        pool = np.arange(earliest, self.cutoff)
        # Tính khoảng cách theo ngày trong năm, có tính các ngày qua giao thừa.
        center = self.cutoff + 7
        distance = np.abs((pool - center + 182) % 365 - 182)
        season = pool[distance <= 45]
        u = rng.random(n)
        target = rng.choice(pool, n)
        recent = u < (0.45 if self.variant == "seasonal" else 0.65)
        target[recent] = rng.integers(max(earliest, self.cutoff - 240), self.cutoff, recent.sum())
        near = (u >= (0.45 if self.variant == "seasonal" else 0.65)) & (u < 0.85)
        if len(season):
            target[near] = rng.choice(season, near.sum())
        origin = target - rng.integers(self.horizon, size=n)
        store = rng.integers(self.nstore, size=n)
        keep = self.opened[target, store]
        target, origin, store = target[keep], origin[keep], store[keep]
        assert len(target) > 0 and np.all(target < self.cutoff)
        first = self.features(origin[:1], target[:1], store[:1])
        out = [np.empty((len(store), *a.shape[1:]), dtype=a.dtype) for a in first]
        for left in range(0, len(store), 256):
            sl = slice(left, left + 256)
            for dst, val in zip(out, self.features(origin[sl], target[sl], store[sl])):
                dst[sl] = val
        return [torch.from_numpy(a) for a in (*out, self.log[target, store], self.valid[target, store])]


def train_seasonal_hurdle(
    panel, directory, cutoff, variant="seasonal", steps=3600, samples=65000, seed=411, threads=2, batch=96
):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    hist = SeasonalHistory(panel, directory, cutoff, variant)
    x, cal, ids, y, valid = hist.sampled_training(rng, samples)
    xt = hist.test_features()
    model = HurdleNet(hist, x.shape[-1], cal.shape[-1])
    del hist
    opt = torch.optim.AdamW(model.parameters(), lr=0.0016, weight_decay=0.007)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    # Đặt trọng số cao hơn cho sai số log doanh số dùng để tính RMSLE.
    occ_w, pos_w, traffic_w = (0.16, 0.09, 0.08) if variant == "seasonal" else (0.10, 0.05, 0.06)
    snapshots = []
    snapshot_steps = set([max(1, int(steps * 0.8)), max(1, int(steps * 0.9)), steps])
    for step in range(1, steps + 1):
        row = torch.randint(len(x), (batch,))
        xx = x[row]
        yy = y[row]
        vv = valid[row].float()
        incidence = (yy > 0).float() * vv
        occ, pos, traffic = model(xx, cal[row], ids[row])
        pred = torch.sigmoid(occ) * pos
        fit = ((pred - yy).square() * vv).sum() / vv.sum().clamp_min(1)
        ce = (
            F.binary_cross_entropy_with_logits(occ, (yy > 0).float(), reduction="none") * vv
        ).sum() / vv.sum().clamp_min(1)
        conditional = ((pos - yy).square() * incidence).sum() / incidence.sum().clamp_min(1)
        traffic_y = (yy[:, model.staple] - xx[:, model.staple, 0]).mean(-1)
        loss = fit + occ_w * ce + pos_w * conditional + traffic_w * (traffic - traffic_y).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        opt.step()
        sched.step()
        if step in snapshot_steps:
            model.eval()
            forecast = []
            with torch.inference_mode():
                for i in range(0, len(xt[0]), 96):
                    o, p, _ = model(*(v[i : i + 96] for v in xt))
                    forecast.append((o.sigmoid() * p).clamp(0, 18))
            snapshots.append(torch.cat(forecast).numpy())
            model.train()
        if step % max(1, steps // 4) == 0:
            print(f"{variant} step {step}/{steps} logMSE={fit.item():.5f}", flush=True)
    out = np.mean(snapshots, axis=0).reshape(panel.horizon, len(panel.stores), len(panel.families))
    assert np.isfinite(out).all() and (out >= 0).all()
    return out
