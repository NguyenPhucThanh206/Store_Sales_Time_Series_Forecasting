"""Fast GPU-native Pure TiDE benchmark and ablation runner (v2 with bf16 & advanced features)."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

CACHE_PATH = Path("data_cache.npz")
FOLDS = {
    "jun14_jun29": "2017-06-13",
    "jul05_jul20": "2017-07-04",
    "jul26_aug10": "2017-07-25",
    "jul31_aug15": "2017-07-30",
}
FINAL_ORIGIN = "2017-08-15"
H = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_data():
    d = np.load(CACHE_PATH, allow_pickle=True)
    dates = pd.DatetimeIndex(d["dates"])
    return {
        "dates": dates,
        "store_of": d["store_of"],
        "fam_of": d["fam_of"],
        "sales_raw": d["sales_raw"],
        "Y": d["Y"],
        "promo": d["promo"],
        "promo_raw": d["promo_raw"],
        "oil": d["oil"],
        "tx": d["tx"],
        "hol_arr": d["hol_arr"],
        "static": d["static"],
        "quake_mask": d["quake_mask"],
    }


def group_mean_np(a, keys, nan_aware=False):
    out = np.empty_like(a)
    for k in np.unique(keys):
        m = keys == k
        if nan_aware:
            out[:, m] = np.nanmean(a[:, m], axis=1, keepdims=True)
        else:
            out[:, m] = a[:, m].mean(axis=1, keepdims=True)
    return out


def build_features(data, rich_cov=False, lean_cov=False):
    dates = data["dates"]
    T, S = data["Y"].shape
    promo = data["promo"]
    promo_raw = data["promo_raw"]
    store_of = data["store_of"]
    fam_of = data["fam_of"]
    hol_arr = data["hol_arr"]

    promo_fam = group_mean_np(promo, fam_of)
    promo_store = group_mean_np(promo, store_of)

    two_pi = 2 * np.pi
    doy = dates.dayofyear.to_numpy(np.float32)
    dom = dates.day.to_numpy(np.float32)
    dow = dates.dayofweek.to_numpy()
    is_payday = ((dates.day == 15) | dates.is_month_end).astype(np.float32)
    since_payday = np.where(dates.day >= 15, dates.day - 15, dates.day).astype(np.float32)

    if lean_cov:
        is_payday_p1 = np.roll(is_payday, 1)
        is_payday_p1[0] = 0.0
        is_payday_m1 = np.roll(is_payday, -1)
        is_payday_m1[-1] = 0.0
        cal_x = np.concatenate(
            [
                np.eye(7, dtype=np.float32)[dow],
                np.stack(
                    [
                        is_payday,
                        is_payday_p1,
                        is_payday_m1,
                        since_payday / 16.0,
                        dom / 31.0,
                        np.sin(two_pi * doy / 365.25),
                        np.cos(two_pi * doy / 365.25),
                    ],
                    axis=1,
                ),
            ],
            axis=1,
        ).astype(np.float32)
        promo_nz = (promo_raw > 0).astype(np.float32)
        any_hol = (hol_arr.sum(axis=2) > 0).astype(np.float32)
        hol_m1 = np.vstack([any_hol[1:], np.zeros((1, S), np.float32)])
        ser_x = np.concatenate(
            [
                np.stack([promo, promo_fam, promo_store, promo_nz], axis=2),
                hol_arr,
                hol_m1[:, :, None],
            ],
            axis=2,
        ).astype(np.float32)
        return cal_x, ser_x

    if not rich_cov:
        cal_x = np.concatenate(
            [
                np.eye(7, dtype=np.float32)[dow],
                np.stack(
                    [
                        is_payday,
                        since_payday / 16.0,
                        dom / 31.0,
                        np.sin(two_pi * doy / 365.25),
                        np.cos(two_pi * doy / 365.25),
                    ],
                    axis=1,
                ),
            ],
            axis=1,
        ).astype(np.float32)
        ser_x = np.concatenate(
            [np.stack([promo, promo_fam, promo_store], axis=2), hol_arr[:, :, :5]],
            axis=2,
        ).astype(np.float32)
        return cal_x, ser_x

    is_payday_p1 = np.roll(is_payday, 1)
    is_payday_p1[0] = 0.0
    is_payday_p2 = np.roll(is_payday, 2)
    is_payday_p2[:2] = 0.0
    is_payday_m1 = np.roll(is_payday, -1)
    is_payday_m1[-1] = 0.0

    days_in_month = dates.days_in_month.to_numpy(np.float32)
    to_payday = np.where(dom <= 15, 15 - dom, days_in_month - dom)

    harmonics = []
    for k in [1, 2, 3, 4]:
        harmonics.append(np.sin(two_pi * k * doy / 365.25))
        harmonics.append(np.cos(two_pi * k * doy / 365.25))
    dom_phase = two_pi * (dom - 1.0) / days_in_month
    harmonics.extend([np.sin(dom_phase), np.cos(dom_phase), np.sin(2 * dom_phase), np.cos(2 * dom_phase)])

    oil = data["oil"]
    oil_norm = (oil - oil.mean()) / (oil.std() + 1e-6)
    oil_s = pd.Series(oil)
    oil_ma7 = oil_s.rolling(7, min_periods=1).mean().to_numpy(np.float32)
    oil_ma28 = oil_s.rolling(28, min_periods=1).mean().to_numpy(np.float32)
    oil_diff = (oil_ma7 - oil_ma28) / (oil.std() + 1e-6)

    cal_x = np.concatenate(
        [
            np.eye(7, dtype=np.float32)[dow],
            np.stack(
                [
                    is_payday,
                    is_payday_p1,
                    is_payday_p2,
                    is_payday_m1,
                    since_payday / 16.0,
                    to_payday / 16.0,
                    dom / 31.0,
                    oil_norm,
                    oil_diff,
                ]
                + harmonics,
                axis=1,
            ),
        ],
        axis=1,
    ).astype(np.float32)

    promo_nz = (promo_raw > 0).astype(np.float32)
    promo_df = pd.DataFrame(promo)
    promo_ma7 = promo_df.rolling(7, min_periods=1).mean().to_numpy(np.float32)
    promo_diff1 = promo - np.vstack([promo[:1], promo[:-1]])

    any_hol = (hol_arr.sum(axis=2) > 0).astype(np.float32)
    hol_m1 = np.vstack([any_hol[1:], np.zeros((1, S), np.float32)])
    hol_m2 = np.vstack([any_hol[2:], np.zeros((2, S), np.float32)])
    hol_p1 = np.vstack([np.zeros((1, S), np.float32), any_hol[:-1]])

    ser_x = np.concatenate(
        [
            np.stack([promo, promo_fam, promo_store, promo_nz, promo_ma7, promo_diff1], axis=2),
            hol_arr,
            np.stack([hol_m1, hol_m2, hol_p1], axis=2),
        ],
        axis=2,
    ).astype(np.float32)
    return cal_x, ser_x


class ResBlock(nn.Module):
    def __init__(self, n_in, n_hidden, n_out, dropout, norm=True, act="relu"):
        super().__init__()
        act_fn = nn.GELU() if act == "gelu" else (nn.SiLU() if act == "silu" else nn.ReLU())
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            act_fn,
            nn.Linear(n_hidden, n_out),
            nn.Dropout(dropout),
        )
        self.skip = nn.Linear(n_in, n_out) if n_in != n_out else nn.Identity()
        self.norm = nn.LayerNorm(n_out) if norm else nn.Identity()

    def forward(self, x):
        return self.norm(self.net(x) + self.skip(x))


class TiDEModel(nn.Module):
    def __init__(
        self,
        L,
        n_cov,
        card,
        r=4,
        p=16,
        hidden=256,
        dropout=0.2,
        act="relu",
        n_extra_past=0,
        n_past_seq=0,
        static_in_temporal=False,
        horizon_emb=False,
    ):
        super().__init__()
        self.L = L
        self.p = p
        self.static_in_temporal = static_in_temporal
        self.horizon_emb = horizon_emb

        dims = [8, 8, 4, 4, 2, 4]
        self.emb = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(card, dims)])
        stat_dim = sum(dims)
        proj_h = max(64, r * 4)
        self.proj = ResBlock(n_cov, proj_h, r, dropout, act=act)
        enc_in = (2 + n_past_seq) * L + (L + H) * r + stat_dim + n_extra_past
        self.encoder = nn.Sequential(
            ResBlock(enc_in, hidden, hidden, dropout, act=act),
            ResBlock(hidden, hidden, hidden, dropout, act=act),
        )
        self.decoder = nn.Sequential(
            ResBlock(hidden, hidden, hidden, dropout, act=act),
            ResBlock(hidden, hidden, H * p, dropout, act=act),
        )
        temp_in = p + r + n_cov
        if static_in_temporal:
            temp_in += stat_dim
        if horizon_emb:
            self.h_emb = nn.Embedding(H, 8)
            temp_in += 8
        self.temporal = ResBlock(temp_in, max(64, p * 4), 1, 0.0, norm=False, act=act)
        self.linear_skip = nn.Linear(L, H)

    def forward(self, past_y, seen, cov, st, extra_past=None, past_seq=None):
        z = self.proj(cov)
        e = torch.cat([emb(st[:, i]) for i, emb in enumerate(self.emb)], dim=1)
        parts = [past_y, seen, z.flatten(1), e]
        if extra_past is not None:
            parts.append(extra_past)
        if past_seq is not None:
            parts.append(past_seq.flatten(1))
        x = torch.cat(parts, dim=1)
        d = self.decoder(self.encoder(x)).reshape(len(x), H, self.p)
        t_parts = [d, z[:, self.L :], cov[:, self.L :]]
        if self.static_in_temporal:
            t_parts.append(e.unsqueeze(1).expand(-1, H, -1))
        if self.horizon_emb:
            h_idx = torch.arange(H, device=d.device)
            t_parts.append(self.h_emb(h_idx).unsqueeze(0).expand(len(x), -1, -1))
        out = self.temporal(torch.cat(t_parts, dim=2)).squeeze(-1)
        return out + self.linear_skip(past_y)


class GPUBatchMaker:
    def __init__(
        self,
        data,
        cal_x,
        ser_x,
        L,
        dow_profile=False,
        weekday_base=False,
        yearly_promo=False,
        yearly_delta=False,
        mask_quake_past=False,
        fam_past=False,
        past_tx=False,
    ):
        self.L = L
        self.T, self.S = data["Y"].shape
        self.dow_profile = dow_profile
        self.weekday_base = weekday_base
        self.yearly_promo = yearly_promo
        self.yearly_delta = yearly_delta
        self.fam_past = fam_past
        self.past_tx = past_tx

        Y_np = data["Y"].copy()
        quake_np = data["quake_mask"]
        if mask_quake_past:
            Y_np[quake_np] = np.nan

        annual_smooth_np = pd.DataFrame(Y_np).rolling(15, center=True, min_periods=1).mean().to_numpy(np.float32)

        self.Y = torch.from_numpy(data["Y"]).to(DEVICE)
        self.Y_valid = torch.isfinite(self.Y)
        self.Y_zero = torch.nan_to_num(self.Y, 0.0)

        self.Y_clean = torch.from_numpy(Y_np).to(DEVICE)
        self.Y_clean_valid = torch.isfinite(self.Y_clean)
        self.Y_clean_zero = torch.nan_to_num(self.Y_clean, 0.0)

        self.annual_smooth = torch.from_numpy(annual_smooth_np).to(DEVICE)
        self.annual_valid = torch.isfinite(self.annual_smooth)
        self.annual_zero = torch.nan_to_num(self.annual_smooth, 0.0)

        self.promo = torch.from_numpy(data["promo"]).to(DEVICE)
        self.cal_x = torch.from_numpy(cal_x).to(DEVICE)
        self.ser_x = torch.from_numpy(ser_x).to(DEVICE)
        self.stat = torch.from_numpy(data["static"]).to(DEVICE)
        self.quake_mask = torch.from_numpy(quake_np).to(DEVICE)
        self.dow = torch.from_numpy(data["dates"].dayofweek.to_numpy(np.int64)).to(DEVICE)

        if fam_past:
            y_fam_np = group_mean_np(Y_np, data["fam_of"], nan_aware=True).astype(np.float32)
            self.Y_fam_zero = torch.from_numpy(np.nan_to_num(y_fam_np, 0.0)).to(DEVICE)
        if past_tx:
            # tx is (T, 54); map each series to its store index 0..53
            tx_series = data["tx"][:, data["static"][:, 0]]
            self.tx_valid = torch.from_numpy(np.isfinite(tx_series)).to(DEVICE)
            self.tx_zero = torch.from_numpy(np.nan_to_num(tx_series, 0.0)).to(DEVICE)

        # Last-year 28-day rolling level for yearly_delta
        if yearly_delta:
            ly_level_np = pd.DataFrame(Y_np).rolling(28, min_periods=1).mean().to_numpy(np.float32)
            self.ly_level_zero = torch.from_numpy(np.nan_to_num(ly_level_np, 0.0)).to(DEVICE)

        self.n_cov = cal_x.shape[1] + ser_x.shape[2] + 1 + 8 + (2 if yearly_promo else 0) + (2 if yearly_delta else 0)
        self.n_extra_past = (7 + 5) if (dow_profile or weekday_base) else 0
        self.n_past_seq = (1 if fam_past else 0) + (1 if past_tx else 0)
        self.offsets = torch.arange(-L + 1, H + 1, device=DEVICE)

    def make_batch(self, o_np, s_np, cut):
        o = torch.from_numpy(o_np).to(DEVICE)
        s = torch.from_numpy(s_np).to(DEVICE)
        t = o[:, None] + self.offsets[None, :]  # (B, L+H)
        col = s[:, None]
        t_past = t[:, : self.L]

        past_z = self.Y_zero[t_past, col]
        seen = self.Y_valid[t_past, col]

        cnt28 = seen[:, -28:].sum(dim=1)
        sum28 = past_z[:, -28:].sum(dim=1)
        cntL = seen.sum(dim=1)
        sumL = past_z.sum(dim=1)
        level = torch.where(cnt28 > 0, sum28 / cnt28.clamp(min=1), sumL / cntL.clamp(min=1))
        past_y_raw = torch.where(seen, past_z - level[:, None], 0.0)

        # Per-series DOW offsets from past L days (shrunk toward 0 with prior strength 4)
        dow_means = []
        if self.dow_profile or self.weekday_base:
            past_dow = self.dow[t_past]  # (B, L)
            for d in range(7):
                m = seen & (past_dow == d)
                c = m.sum(dim=1)
                dow_means.append(torch.where(m, past_y_raw, 0.0).sum(dim=1) / (c.float() + 4.0))
            dow_table = torch.stack(dow_means, dim=1)  # (B, 7)

        if self.weekday_base:
            all_dow = self.dow[t.clamp(max=self.T - 1)]  # (B, L+H)
            dow_off = dow_table.gather(1, all_dow)  # (B, L+H)
            base = level[:, None] + dow_off  # (B, L+H)
            past_y = torch.where(seen, past_z - base[:, : self.L], 0.0)
        else:
            base = level[:, None].expand(-1, self.L + H)
            past_y = past_y_raw

        p = self.promo[t.clamp(max=self.T - 1), col]
        rel = p - p[:, self.L - 28 : self.L].mean(dim=1, keepdim=True)

        extras = []
        for lag, (zmat, vmat) in [
            (364, (self.Y_clean_zero, self.Y_clean_valid)),
            (365, (self.Y_clean_zero, self.Y_clean_valid)),
            (728, (self.Y_clean_zero, self.Y_clean_valid)),
            (364, (self.annual_zero, self.annual_valid)),
        ]:
            raw_t = t - lag
            t_idx = raw_t.clamp(0, self.T - 1)
            vals = zmat[t_idx, col]
            ok = (raw_t >= 0) & vmat[t_idx, col]
            extras.append(torch.where(ok, vals - level[:, None], 0.0))
            extras.append(ok.float())

        if self.yearly_promo:
            for lag in [364, 365]:
                t_idx = (t - lag).clamp(0, self.T - 1)
                extras.append(self.promo[t_idx, col])

        if self.yearly_delta:
            # Seasonal shape last year relative to last year's 28-day level at origin-364
            ly_o = (o - 364).clamp(0, self.T - 1)
            ly_lvl = self.ly_level_zero[ly_o, s]
            for lag, (zmat, vmat) in [
                (364, (self.Y_clean_zero, self.Y_clean_valid)),
                (364, (self.annual_zero, self.annual_valid)),
            ]:
                raw_t = t - lag
                t_idx = raw_t.clamp(0, self.T - 1)
                vals = zmat[t_idx, col]
                ok = (raw_t >= 0) & vmat[t_idx, col] & (ly_lvl > 0)[:, None]
                extras.append(torch.where(ok, vals - ly_lvl[:, None], 0.0))

        cov = torch.cat(
            [self.cal_x[t.clamp(max=self.T - 1)], self.ser_x[t.clamp(max=self.T - 1), col], rel[:, :, None], torch.stack(extras, dim=-1)],
            dim=2,
        )

        extra_past = None
        if self.dow_profile or self.weekday_base:
            m7 = past_y_raw[:, -7:].sum(dim=1) / seen[:, -7:].sum(dim=1).clamp(min=1)
            m14 = past_y_raw[:, -14:].sum(dim=1) / seen[:, -14:].sum(dim=1).clamp(min=1)
            m56 = past_y_raw[:, -56:].sum(dim=1) / seen[:, -56:].sum(dim=1).clamp(min=1)
            mL = past_y_raw.sum(dim=1) / cntL.clamp(min=1)
            std28 = torch.sqrt(
                (torch.where(seen[:, -28:], (past_z[:, -28:] - level[:, None]) ** 2, 0.0).sum(dim=1) / cnt28.clamp(min=1)) + 1e-6
            )
            extra_past = torch.stack(dow_means + [m7, m14, m56, mL, std28], dim=1)

        past_seq = None
        if self.fam_past or self.past_tx:
            pseq = []
            if self.fam_past:
                fy = self.Y_fam_zero[t_past, col]
                pseq.append(fy - fy[:, -28:].mean(dim=1, keepdim=True))
            if self.past_tx:
                tx_v = self.tx_valid[t_past, col]
                tx_z = self.tx_zero[t_past, col]
                tx_lvl = tx_z[:, -28:].sum(dim=1) / tx_v[:, -28:].sum(dim=1).clamp(min=1)
                pseq.append(torch.where(tx_v, tx_z - tx_lvl[:, None], 0.0))
            past_seq = torch.stack(pseq, dim=2)

        tf = t[:, self.L :]
        allowed = tf <= cut
        tf_clamped = tf.clamp(max=self.T - 1)
        fut_z = self.Y_zero[tf_clamped, col]
        fut_ok = self.Y_valid[tf_clamped, col]
        mask = allowed & fut_ok & (~self.quake_mask[tf_clamped])
        base_fut = base[:, self.L :]
        y = torch.where(mask, fut_z - base_fut, 0.0)
        return past_y, seen.float(), cov, self.stat[s], extra_past, past_seq, y, mask.float(), base_fut


def zero_rule(pred, sales_raw, origin, n=365):
    out = pred.copy()
    out[:, np.nan_to_num(sales_raw[origin - n + 1 : origin + 1]).sum(0) == 0] = 0
    return out


def rmsle_log(pred_log, sales_raw, origin):
    true = np.log1p(sales_raw[origin + 1 : origin + 1 + H])
    ok = ~np.isnan(true)
    return float(np.sqrt(np.mean((pred_log[ok] - true[ok]) ** 2)))


def train_and_eval_fold(
    data,
    bm: GPUBatchMaker,
    cut: int,
    seed: int,
    steps=12000,
    batch=1024,
    lr=1e-3,
    weight_decay=1e-4,
    hidden=256,
    r=4,
    p=16,
    dropout=0.2,
    act="relu",
    static_in_temporal=False,
    horizon_emb=False,
    recency_tau=0.0,
    seasonal_boost=1.0,
    bf16=False,
    train_start="2015-01-01",
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    card = (data["static"].max(axis=0) + 1).tolist()
    model = TiDEModel(
        L=bm.L,
        n_cov=bm.n_cov,
        card=card,
        r=r,
        p=p,
        hidden=hidden,
        dropout=dropout,
        act=act,
        n_extra_past=bm.n_extra_past,
        n_past_seq=bm.n_past_seq,
        static_in_temporal=static_in_temporal,
        horizon_emb=horizon_emb,
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    first = max(data["dates"].get_loc(pd.Timestamp(train_start)), bm.L)
    origins = np.arange(first, cut)
    weights = np.ones(len(origins), dtype=np.float64)
    if recency_tau > 0:
        age_years = (cut - origins) / 365.25
        weights *= np.exp(-age_years / recency_tau)
    if seasonal_boost > 1.0:
        doy = data["dates"].dayofyear.to_numpy()
        cut_doy = doy[cut]
        diff = np.abs(doy[origins] - cut_doy)
        diff = np.minimum(diff, 365 - diff)
        weights[diff <= 35] *= seasonal_boost
    probs = (weights / weights.sum()) if (recency_tau > 0 or seasonal_boost > 1.0) else None

    S = bm.S
    model.train()
    use_amp = bf16 and DEVICE == "cuda"
    for step in range(1, steps + 1):
        if probs is not None:
            o = rng.choice(origins, size=batch, p=probs)
        else:
            o = rng.integers(first, cut, batch)
        s = rng.integers(0, S, batch)
        past_y, seen, cov, st, extra_past, past_seq, y, mask, _ = bm.make_batch(o, s, cut)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred = model(past_y, seen, cov, st, extra_past, past_seq)
            loss = (((pred - y) ** 2) * mask).sum() / mask.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()

    model.eval()
    with torch.no_grad():
        o = np.full(S, cut, dtype=np.int64)
        s = np.arange(S, dtype=np.int64)
        past_y, seen, cov, st, extra_past, past_seq, _, _, base_fut = bm.make_batch(o, s, cut)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            res = model(past_y, seen, cov, st, extra_past, past_seq)
        pred_log = torch.clamp(res.float() + base_fut, min=0.0).cpu().numpy().T
    return pred_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="baseline")
    ap.add_argument("--L", type=int, default=112)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--act", default="relu")
    ap.add_argument("--rich_cov", action="store_true")
    ap.add_argument("--lean_cov", action="store_true")
    ap.add_argument("--dow_profile", action="store_true")
    ap.add_argument("--weekday_base", action="store_true")
    ap.add_argument("--yearly_promo", action="store_true")
    ap.add_argument("--yearly_delta", action="store_true")
    ap.add_argument("--mask_quake_past", action="store_true")
    ap.add_argument("--fam_past", action="store_true")
    ap.add_argument("--past_tx", action="store_true")
    ap.add_argument("--static_in_temporal", action="store_true")
    ap.add_argument("--horizon_emb", action="store_true")
    ap.add_argument("--recency_tau", type=float, default=0.0)
    ap.add_argument("--seasonal_boost", type=float, default=1.0)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--folds", nargs="+", default=list(FOLDS.keys()))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = ap.parse_args()

    t0 = time.time()
    data = load_data()
    cal_x, ser_x = build_features(data, rich_cov=args.rich_cov, lean_cov=args.lean_cov)
    bm = GPUBatchMaker(
        data,
        cal_x,
        ser_x,
        L=args.L,
        dow_profile=args.dow_profile,
        weekday_base=args.weekday_base,
        yearly_promo=args.yearly_promo,
        yearly_delta=args.yearly_delta,
        mask_quake_past=args.mask_quake_past,
        fam_past=args.fam_past,
        past_tx=args.past_tx,
    )
    print(
        f"[{args.exp}] DEVICE={DEVICE}, bf16={args.bf16}, L={args.L}, n_cov={bm.n_cov}, "
        f"extra_past={bm.n_extra_past}, past_seq={bm.n_past_seq}, hidden={args.hidden}, r={args.r}, p={args.p}",
        flush=True,
    )

    scores = {}
    for tag in args.folds:
        day = FOLDS[tag]
        cut = data["dates"].get_loc(pd.Timestamp(day))
        t_f = time.time()
        preds = []
        for seed in args.seeds:
            preds.append(
                train_and_eval_fold(
                    data,
                    bm,
                    cut=cut,
                    seed=seed,
                    steps=args.steps,
                    batch=args.batch,
                    lr=args.lr,
                    weight_decay=args.wd,
                    hidden=args.hidden,
                    r=args.r,
                    p=args.p,
                    dropout=args.dropout,
                    act=args.act,
                    static_in_temporal=args.static_in_temporal,
                    horizon_emb=args.horizon_emb,
                    recency_tau=args.recency_tau,
                    seasonal_boost=args.seasonal_boost,
                    bf16=args.bf16,
                )
            )
        pred_mean = zero_rule(np.mean(preds, axis=0), data["sales_raw"], cut)
        sc = rmsle_log(pred_mean, data["sales_raw"], cut)
        scores[tag] = sc
        print(f"  {tag}: {sc:.5f} ({time.time() - t_f:.1f}s)", flush=True)

    mean_sc = float(np.mean(list(scores.values())))
    print(f"==> [{args.exp}] MEAN 4-FOLD CV: {mean_sc:.5f} | total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
