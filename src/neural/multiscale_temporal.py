"""Dự báo doanh số trực tiếp 16 ngày bằng mạng thời gian đa thang."""

import math, time, os, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from .forecast import load_panel, write_submission
from .deep_schedule import neural_schedule

H = 16
RUN_SUMMARY_FILE = "v10_run_summary.json"
TRAINING_LOG_FILE = "v10_training_log.csv"
SMOKE_DIR = "v10_smoke"

L = 196
CONFIGS = {
    "multiscale": dict(kind="basis", width=192, dropout=0.08, lr=0.0012, wd=0.006, aux=0.10),
    "multiscale_wide": dict(kind="basis", width=256, dropout=0.13, lr=0.0008, wd=0.01, aux=0.06),
    "tcn": dict(kind="tcn", width=128, dropout=0.10, lr=0.0010, wd=0.008, aux=0.10),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for a in iter(lambda: f.read(1 << 20), b""):
            h.update(a)
    return h.hexdigest()


def atomic_npz(path, **kw):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, path)


def atomic_torch(path, obj):
    tmp = path.with_suffix(".tmp.pt")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rms(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, dtype=np.float64) - p) ** 2)))


class WindowData:
    def __init__(self, panel, directory, device):
        self.panel = panel
        self.device = device
        self.ns = len(panel.stores)
        self.nf = len(panel.families)
        self.n = self.ns * self.nf
        D = len(panel.dates)
        dates = pd.DatetimeIndex(panel.dates)
        sales = panel.sales
        valid = np.isfinite(sales)
        z = np.log1p(np.where(valid, sales, 0)).astype("float32")
        store_open = (z.reshape(D, self.ns, self.nf).sum(-1) > 0).astype("float32")
        p = np.log1p(panel.promos).astype("float32")
        p3 = p.reshape(D, self.ns, self.nf)
        # Tính đặc trưng liên chuỗi theo từng ngày và chỉ đọc doanh số trước mốc dự báo.
        z3 = z.reshape(D, self.ns, self.nf)
        fam_mean = np.broadcast_to(z3.mean(1, keepdims=True), z3.shape).reshape(D, self.n)
        store_mean = np.broadcast_to(z3.mean(2, keepdims=True), z3.shape).reshape(D, self.n)
        meta = pd.read_csv(directory / "stores.csv").set_index("store_nbr").loc[panel.stores]
        cluster = pd.Categorical(meta.cluster).codes
        city = pd.Categorical(meta.city).codes
        kind = pd.Categorical(meta.type).codes
        self.static_sizes = [
            self.ns,
            self.nf,
            int(cluster.max() + 1),
            int(city.max() + 1),
            int(kind.max() + 1),
        ]
        static = np.column_stack(
            [
                np.repeat(np.arange(self.ns), self.nf),
                np.tile(np.arange(self.nf), self.ns),
                np.repeat(cluster, self.nf),
                np.repeat(city, self.nf),
                np.repeat(kind, self.nf),
            ]
        )
        region = np.empty_like(z3)
        for g in np.unique(cluster):
            region[:, cluster == g] = z3[:, cluster == g].mean(1, keepdims=True)
        transactions = pd.read_csv(directory / "transactions.csv", parse_dates=["date"])
        tr = (
            transactions.pivot(index="date", columns="store_nbr", values="transactions")
            .reindex(index=dates, columns=panel.stores)
            .fillna(0)
            .to_numpy("float32")
        )
        traffic = np.repeat(np.log1p(tr) / 8, self.nf, axis=1)
        flags = np.zeros((D, self.ns, 6), np.float32)
        holidays = pd.read_csv(directory / "holidays_events.csv", parse_dates=["date"])
        for e in holidays.itertuples():
            d = dates.get_indexer([e.date])[0]
            if d < 0 or e.transferred:
                continue
            relevant = np.ones(self.ns, bool)
            if e.locale == "Local":
                relevant = meta.city.to_numpy() == e.locale_name
            elif e.locale == "Regional":
                relevant = meta.state.to_numpy() == e.locale_name
            j = 2 if e.type == "Work Day" else 3 if e.type == "Event" else 0 if e.locale == "National" else 1
            flags[d, relevant, j] = 1
        flags[1:, :, 4] = flags[:-1, :, 0]
        flags[:-1, :, 5] = flags[1:, :, 0]
        day = dates.day.to_numpy()
        dow = dates.dayofweek.to_numpy()
        theta = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
        cal = np.column_stack(
            [
                np.eye(7)[dow],
                np.sin(theta),
                np.cos(theta),
                np.sin(2 * theta),
                np.cos(2 * theta),
                day / 31,
                (day == 15),
                (day == dates.days_in_month),
                (day <= 3),
                (day >= dates.days_in_month - 2),
                ((dates.month == 12) & (day == 25)),
                ((dates.month == 1) & (day == 1)),
            ]
        ).astype("float32")
        # Lịch sử gồm doanh số, khuyến mãi, trạng thái mở cửa, ngữ cảnh và giao dịch.
        hist = np.stack(
            [
                z / 5,
                p / 4,
                valid.astype("float32"),
                (z > 0).astype("float32"),
                np.repeat(store_open, self.nf, axis=1),
                fam_mean / 5,
                store_mean / 5,
                region.reshape(D, self.n) / 5,
                traffic,
            ],
            axis=-1,
        ).astype("float32")
        # Tóm tắt khuyến mãi đã biết cho các ngày dự báo.
        pf = np.stack(
            [
                p / 4,
                np.broadcast_to(p3.mean(1, keepdims=True), p3.shape).reshape(D, self.n) / 4,
                np.broadcast_to(p3.mean(2, keepdims=True), p3.shape).reshape(D, self.n) / 4,
            ],
            axis=-1,
        ).astype("float32")

        def t(x, dtype=None):
            return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=dtype)

        self.z = t(z)
        self.valid = t(valid)
        self.hist = t(hist)
        self.prom = t(pf)
        self.calendar = t(cal)
        self.flags = t(flags)
        self.static = t(static, torch.long)
        self.opens = t(store_open)
        self.hist_dim = hist.shape[-1] + 1
        # Ghép lịch khuyến mãi, độ trễ cùng kỳ, ngày lễ và mốc doanh số theo mùa.
        self.future_dim = 5 + 6 + 1 + cal.shape[-1] + flags.shape[-1]
        self.dates = dates
        self.dow = dow
        self.hr = torch.arange(-L, 0, device=device)
        self.fr = torch.arange(H, device=device)
        self.repairs = {}
        self.directory = directory

    def repair(self, cut):
        if cut not in self.repairs:
            old_threads = torch.get_num_threads()
            try:
                adj, jobs = neural_schedule(self.panel, self.directory, cut)
            finally:
                torch.set_num_threads(old_threads)
            corrected = np.log1p(adj.promos[cut : cut + H]) / 4
            mask = (adj.promos[cut : cut + H] != self.panel.promos[cut : cut + H]).astype("float32")
            self.repairs[cut] = (
                torch.as_tensor(corrected, device=self.device),
                torch.as_tensor(mask, device=self.device),
            )
            print("promotion repair", str(self.panel.dates[cut]), jobs, flush=True)
        return self.repairs[cut]

    def batch(self, o, s, training=False, repair=None):
        # o là mốc dự báo của từng mẫu, s là chỉ số chuỗi cửa hàng–nhóm hàng.
        h = o[:, None] + self.hr
        f = o[:, None] + self.fr
        ss = s[:, None]
        st = self.static[s]
        store = st[:, 0, None]
        hx = self.hist[h, ss]
        yhist = self.z[h, ss]
        m = self.valid[h, ss].float()
        mu = (yhist[:, -56:] * m[:, -56:]).sum(1) / m[:, -56:].sum(1).clamp_min(1)
        hx = torch.cat([hx, (yhist - mu[:, None]).unsqueeze(-1) / 2], -1)
        # Tính mức bán theo cùng thứ trong tám tuần hoàn chỉnh trước mốc dự báo.
        yy = yhist[:, -56:].reshape(-1, 8, 7)
        mm = m[:, -56:].reshape(-1, 8, 7)
        w = torch.linspace(0.45, 1, 8, device=self.device)[None, :, None]
        wd = (yy * mm * w).sum(1) / (mm * w).sum(1).clamp_min(0.1)
        base = wd[:, self.fr % 7]
        raw = self.prom[f, ss]
        corrected = raw[:, :, 0]
        anomaly = torch.zeros_like(corrected)
        if repair is not None:
            corrected, anomaly = repair[0][:, s].T, repair[1][:, s].T
        elif training:
            # Tạo lịch khuyến mãi thiếu giả lập để mạng học cách dùng lịch đã hiệu chỉnh.
            corrupt = torch.rand_like(corrected) < 0.035
            anomaly = corrupt.float()
            alt = torch.where(
                torch.rand_like(corrected) < 0.5,
                torch.zeros_like(corrected),
                corrected + torch.rand_like(corrected) * 0.9,
            )
            raw = raw.clone()
            raw[:, :, 0] = torch.where(corrupt, alt, raw[:, :, 0])
        annual = []
        for lag in (364, 728):
            ai = f - lag
            ok = ai >= 0
            ai = ai.clamp_min(0)
            aok = (self.valid[ai, ss] & ok).float()
            annual += [
                (self.z[ai, ss] / 5 * aok).unsqueeze(-1),
                (self.prom[ai, ss, 0] * ok).unsqueeze(-1),
                aok.unsqueeze(-1),
            ]
        fx = torch.cat(
            [
                raw,
                corrected.unsqueeze(-1),
                anomaly.unsqueeze(-1),
                *annual,
                base.unsqueeze(-1) / 5,
                self.calendar[f],
                self.flags[f, store],
            ],
            -1,
        )
        y = self.z[f, ss]
        mask = self.valid[f, ss].float()
        op = self.opens[f, store]
        return hx, fx, st, base, mu, y, mask, op

    def origins(self, cut):
        # Nhãn của mọi mẫu nằm trước mốc cắt. Bắt đầu từ năm 2014 để đủ lịch sử.
        pool = np.arange(max(L, 365), cut - H + 1)
        recent = pool[pool >= cut - 300]
        season = pool[
            np.abs(((self.dates.dayofyear.to_numpy()[pool] - self.dates.dayofyear[cut] + 183) % 366) - 183)
            <= 42
        ]
        return [torch.as_tensor(x if len(x) else pool, device=self.device) for x in (pool, recent, season)]

    def sample(self, pools, batch):
        sizes = [batch // 4, batch // 2, batch - batch // 4 - batch // 2]
        o = torch.cat([p[torch.randint(len(p), (n,), device=self.device)] for p, n in zip(pools, sizes)])
        s = torch.randint(self.n, (batch,), device=self.device)
        return o, s


class Residual(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 2), nn.SiLU(), nn.Dropout(drop), nn.Linear(d * 2, d)
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return x + self.drop(self.block(x))


class ConvResidual(nn.Module):
    def __init__(self, d, dilation, drop):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, d),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Conv1d(d, d, 1),
        )

    def forward(self, x):
        return x + self.conv(x)


class TemporalNet(nn.Module):
    def __init__(self, hd, fd, sizes, cfg):
        super().__init__()
        d = cfg["width"]
        drop = cfg["dropout"]
        self.kind = cfg["kind"]
        self.aux = cfg["aux"]
        dims = [12, 16, 5, 6, 4]
        self.emb = nn.ModuleList([nn.Embedding(s, n) for s, n in zip(sizes, dims)])
        self.lead = nn.Embedding(H, 8)
        if self.kind == "basis":
            # Gom lịch sử và nội suy dự báo đa thang theo ý tưởng của N-HiTS.
            self.hist_enc = nn.Sequential(
                nn.Linear((28 + 28 + 7) * hd, d),
                nn.LayerNorm(d),
                nn.SiLU(),
                Residual(d, drop),
                Residual(d, drop),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv1d(hd, 64, 1), *[ConvResidual(64, k, drop) for k in (1, 2, 4, 8, 16)]
            )
            self.hist_enc = nn.Sequential(nn.Linear(64 * 9, d), nn.LayerNorm(d), nn.SiLU(), Residual(d, drop))
        self.future_enc = nn.Sequential(nn.Linear(fd * H, d // 2), nn.LayerNorm(d // 2), nn.SiLU())
        self.context = nn.Sequential(
            nn.Linear(d + d // 2 + sum(dims) + 1, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            Residual(d, drop),
            Residual(d, drop),
        )
        self.basis = nn.ModuleList([nn.Linear(d, k) for k in (4, 8, 16)])
        self.decoder = nn.Sequential(
            nn.Linear(d + fd + 8 + 1, d), nn.LayerNorm(d), nn.SiLU(), Residual(d, drop), nn.Linear(d, 4)
        )
        self.gate = nn.Embedding(sizes[1], 1)
        nn.init.constant_(self.gate.weight, 0.3)
        for layer in self.basis:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, h, f, st, base, mu):
        if self.kind == "basis":
            # Ghép 28 ngày gần nhất, 28 trung bình tuần và 7 trung bình bốn tuần.
            q = h.transpose(1, 2)
            x = torch.cat(
                [h[:, -28:].flatten(1), F.avg_pool1d(q, 7, 7).flatten(1), F.avg_pool1d(q, 28, 28).flatten(1)],
                1,
            )
        else:
            x = self.conv(F.avg_pool1d(h.transpose(1, 2), 2, 2))
            x = torch.cat([F.adaptive_avg_pool1d(x, 8).flatten(1), x[:, :, -1]], 1)
        x = self.hist_enc(x)
        emb = torch.cat([e(st[:, i]) for i, e in enumerate(self.emb)], -1)
        c = self.context(torch.cat([x, self.future_enc(f.flatten(1)), emb, mu[:, None] / 5], -1))
        b = sum(
            F.interpolate(k(c).unsqueeze(1), size=H, mode="linear", align_corners=False).squeeze(1)
            for k in self.basis
        )
        lead = self.lead.weight[None].expand(len(h), -1, -1)
        out = self.decoder(torch.cat([c[:, None].expand(-1, H, -1), f, lead, base.unsqueeze(-1) / 5], -1))
        direct = base + b + out[:, :, 0]
        occ = out[:, :, 1]
        positive = F.softplus(base + out[:, :, 2])
        opening = out[:, :, 3]
        hurdle = torch.sigmoid(opening) * torch.sigmoid(occ) * positive
        gate = torch.sigmoid(self.gate(st[:, 1]))
        pred = gate * direct + (1 - gate) * hurdle
        return pred, direct, occ, positive, opening

    def loss(self, outputs, y, m, op):
        pred, direct, occ, pos, opening = outputs
        positive = (y > 0).float()
        validpos = m * positive
        openmask = m * op
        avg = lambda x, w: (x * w).sum() / w.sum().clamp_min(1)
        return (
            avg((pred - y).square(), m)
            + 0.16 * avg((direct - y).square(), m)
            + self.aux
            * (
                avg(F.binary_cross_entropy_with_logits(occ, positive, reduction="none"), openmask)
                + 0.5 * avg(F.binary_cross_entropy_with_logits(opening, op, reduction="none"), m)
                + 0.25 * avg((pos - y).square(), validpos)
            )
        )


@torch.no_grad()
def forecast(model, data, cut, batch, repair):
    model.eval()
    out = []
    batch = max(batch, 256)
    for start in range(0, data.n, batch):
        s = torch.arange(start, min(start + batch, data.n), device=data.device)
        o = torch.full_like(s, cut)
        x = data.batch(o, s, repair=repair)
        p = model(*x[:5])[0].clamp(0, 15)
        out.append(p.float().cpu().numpy())
    return np.concatenate(out, 0).T.reshape(H, data.ns, data.nf)


def train(data, cut, name, seed, steps, batch, seconds, folder, keep_state=False, checkpoint_every=1000):
    cfg = CONFIGS[name]
    dev = data.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    stem = f"{cut}_{name}_{seed}_{steps}_{batch}"
    path = folder / (stem + ".npz")
    statepath = folder / (stem + ".pt")
    if path.exists():
        with np.load(path, allow_pickle=False) as q:
            p = q["pred"]
            done = int(q["steps"])
            secs = float(q["seconds"])
            assert (
                p.shape == (H, data.ns, data.nf)
                and np.isfinite(p).all()
                and (p >= 0).all()
                and 0 < done <= steps
            )
            print("cached", stem, done, flush=True)
            return p, done, secs
    start = time.monotonic()
    repair = data.repair(cut)
    pools = data.origins(cut)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    net = TemporalNet(data.hist_dim, data.future_dim, data.static_sizes, cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    # Giảm tốc độ học theo tiến độ bước hoặc thời gian chạy.
    progress = 0.0
    warmup = min(200, max(1, steps // 20))
    # Dùng float32 trên CPU và CUDA; GPU hỗ trợ có thể dùng TF32 cho phép nhân ma trận.
    first = 0
    snaps = []
    losses = []
    if statepath.exists():
        state = torch.load(statepath, map_location=dev, weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        progress = float(state["progress"])
        first = int(state["step"])
        snaps = [a.cpu().numpy() for a in state["snapshots"]]
        torch.set_rng_state(state["rng"].cpu())
        if dev.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), dev)

    def save(step):
        state = dict(
            model=net.state_dict(),
            optimizer=opt.state_dict(),
            progress=progress,
            step=step,
            snapshots=[torch.from_numpy(a) for a in snaps],
            rng=torch.get_rng_state(),
        )
        if dev.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(dev)
        atomic_torch(statepath, state)

    snapshots = {max(1, int(steps * k)) for k in (0.70, 0.80, 0.90, 1.0)}
    done = first
    time_marks = [0.75, 0.85, 0.95]
    time_index = 0
    last_snap = first if snaps else -1
    for i in range(first, steps):
        if i > first and time.monotonic() - start >= seconds:
            break
        progress = max(progress, (i + 1) / steps, min(1.0, (time.monotonic() - start) / max(1.0, seconds)))
        lr = cfg["lr"] * (0.06 + 0.94 * 0.5 * (1 + math.cos(math.pi * progress))) * min(1.0, (i + 1) / warmup)
        for group in opt.param_groups:
            group["lr"] = lr
        net.train()
        o, s = data.sample(pools, batch)
        x = data.batch(o, s, training=True)
        loss = net.loss(net(*x[:5]), *x[5:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        done = i + 1
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss: " + stem)
        losses.append(float(loss.detach()))
        timed_snapshot = (
            seconds >= 120
            and done >= 100
            and time_index < len(time_marks)
            and time.monotonic() - start >= seconds * time_marks[time_index]
        )
        if timed_snapshot:
            time_index += 1
        if done in snapshots or timed_snapshot:
            snaps.append(forecast(net, data, cut, batch, repair))
            snaps = snaps[-4:]
            last_snap = done
        if done % checkpoint_every == 0:
            save(done)
            print(
                stem,
                "step",
                done,
                "loss",
                round(float(np.mean(losses)), 6),
                "sec",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            losses = []
    if done <= 0:
        raise RuntimeError("No steps completed " + stem)
    if last_snap != done:
        snaps.append(forecast(net, data, cut, batch, repair))
    pred = np.mean(snaps[-4:], axis=0).astype("float32")
    assert np.isfinite(pred).all()
    elapsed = time.monotonic() - start
    # Lưu số bước và thời gian thực tế để nhận biết lượt dừng do hết ngân sách.
    if keep_state:
        save(done)
    atomic_npz(path, pred=pred, steps=done, seconds=elapsed)
    if not keep_state and statepath.exists():
        statepath.unlink()
    print("finished", stem, "actual steps", done, "/", steps, "seconds", round(elapsed, 1), flush=True)
    return pred, done, elapsed


def execute(
    directory,
    cache,
    out,
    mode="FULL",
    device="auto",
    threads=4,
    budget_hours=9.0,
    screen_steps=5000,
    full_steps=30000,
    seasonal_check=True,
    resume_dir=None,
):
    import io, shutil

    start = time.monotonic()
    directory, cache, out = map(Path, (directory, cache, out))
    assert mode in ("FULL", "SMOKE")
    assert (
        sha(cache) == "2881816e7c4591866dd2a2fd0e9b046529fd000a68f8e74516be54f121bc24b8"
    ), "SHA-256 của bộ dự báo tham chiếu không khớp."
    dev = torch.device(
        "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    )
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; set DEVICE=cpu")
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("high")
    if mode == "SMOKE":
        out = out / SMOKE_DIR
        screen_steps = 2
        full_steps = 3
        seasonal_check = True
        budget_hours = 0.25
    out.mkdir(parents=True, exist_ok=True)
    with np.load(cache, allow_pickle=False) as q:
        B, Y, dates, ids, stores, families = [
            q[k].copy() for k in ("B", "Y", "dates", "ids", "stores", "families")
        ]
        manifest = json.loads(q["manifest"].tobytes())
        reference = q["reference"].tobytes()
    for name, digest in manifest.items():
        assert sha(directory / name) == digest, "Competition file mismatch: " + name
    panel = load_panel(directory)
    assert (
        np.array_equal(panel.sample_ids, ids)
        and np.array_equal(panel.stores, stores)
        and np.array_equal(panel.families, families)
    )
    cuts = [int(np.searchsorted(panel.dates, np.datetime64(d))) for d in dates]
    assert cuts[-1] == panel.test_start and panel.horizon == H
    for j, cut in enumerate(cuts[:3]):
        assert np.allclose(Y[j], np.log1p(panel.sales[cut : cut + H]).reshape(Y[j].shape), atol=2e-6)
    df = pd.read_csv(io.BytesIO(reference))
    testref = (
        pd.Series(B[-1].reshape(H, -1)[panel.test_days, panel.test_series], index=panel.test_ids)
        .loc[ids]
        .values
    )
    assert np.array_equal(df.id.values, ids) and np.allclose(np.log1p(df.sales.values), testref, atol=2e-6)
    (out / "reference_036806.csv").write_bytes(reference)
    (out / "submission.csv").write_bytes(reference)
    print("Đã xác minh bộ dự báo tham chiếu. RMSLE gộp OOF:", rms(Y, B[:3]), "device", dev, flush=True)
    data = WindowData(panel, directory, dev)
    batch = (512 if dev.type == "cuda" else 128) if mode == "FULL" else 16
    fp = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        fp.update(p.name.encode())
        fp.update(p.read_bytes())
    fp.update(
        repr(
            (
                sha(cache),
                mode,
                str(dev),
                torch.__version__,
                threads,
                screen_steps,
                full_steps,
                batch,
                budget_hours,
                seasonal_check,
            )
        ).encode()
    )
    folder = out / ("v10_checkpoints_" + fp.hexdigest()[:16])
    folder.mkdir(exist_ok=True)
    if resume_dir:
        src = Path(resume_dir) / folder.name
        if src.is_dir():
            for p in src.iterdir():
                if p.suffix in (".npz", ".pt") and not (folder / p.name).exists():
                    shutil.copy2(p, folder / p.name)
    # Chia thời gian cho lượt sàng lọc, huấn luyện chính và kiểm tra theo mùa.
    remaining = 6 + 16 * 4 + (8 if seasonal_check else 0)
    deadline = start + budget_hours * 3600
    reserve = 600 if mode == "FULL" else 15
    logs = []

    def job(cut, name, seed, steps, unit, keep=False, stage="full"):
        nonlocal remaining
        sec = max(1, (deadline - time.monotonic() - reserve) * unit / max(remaining, 1))
        remaining -= unit
        pred, n, t = train(
            data,
            cut,
            name,
            seed,
            steps,
            batch,
            sec,
            folder,
            keep_state=keep,
            checkpoint_every=1000 if mode == "FULL" else 2,
        )
        logs.append(
            dict(
                stage=stage,
                origin=str(panel.dates[cut]),
                model=name,
                seed=seed,
                steps=n,
                target_steps=steps,
                batch=batch,
                seconds=t,
                budget_seconds=sec,
                complete=n == steps,
            )
        )
        pd.DataFrame(logs).to_csv(out / TRAINING_LOG_FILE, index=False)
        return pred, n

    screen = {}
    records = []
    for name in CONFIGS:
        pred = []
        for j in range(2):
            pred.append(job(cuts[j], name, 411, screen_steps, 1, stage="screen")[0])
        q = np.stack(pred)
        screen[name] = q
        records.append(dict(model=name, standalone=rms(Y[:2], q), blend20=rms(Y[:2], 0.8 * B[:2] + 0.2 * q)))
    scores = pd.DataFrame(records).sort_values("blend20")
    scores.to_csv(out / "v10_screening.csv", index=False)
    print(scores.to_string(index=False), flush=True)
    finalists = scores.model.iloc[:2].tolist()
    print("Finalists:", finalists, flush=True)
    full = {name: [] for name in finalists}
    for j in range(2):
        for name in finalists:
            ps = [job(cuts[j], name, seed, full_steps, 4)[0] for seed in (411, 892)]
            full[name].append(np.mean(ps, 0))
    D = {name: np.stack(full[name]) for name in finalists}
    D["average"] = (D[finalists[0]] + D[finalists[1]]) / 2
    options = []
    for name, q in D.items():
        for w in (0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0):
            p = B[:2] + w * (q - B[:2])
            options.append(dict(model=name, weight=w, development=rms(Y[:2], p)))
    recipes = pd.DataFrame(options).sort_values("development")
    recipes.to_csv(out / "v10_development_recipes.csv", index=False)
    best = recipes.iloc[0]
    chosen = str(best.model)
    weight = float(best.weight)
    d = D[chosen] - B[:2]
    e = Y[:2] - B[:2]
    num = (d * e).sum(axis=(0, 1, 2))
    den = (d * d).sum(axis=(0, 1, 2))
    prior = np.median(den) * 2 + 1e-6
    fw = np.clip((num + prior * weight) / (den + prior), 0, 0.65).astype("float32")
    pd.DataFrame({"family": families, "weight": fw}).to_csv(out / "v10_family_weights.csv", index=False)
    family_dev = B[:2] + fw * (D[chosen] - B[:2])
    global_dev = B[:2] + weight * (D[chosen] - B[:2])
    frozen_name = (
        "frozen_family"
        if rms(Y[:2], family_dev) + 0.00005 < rms(Y[:2], global_dev)
        and all(rms(Y[j], family_dev[j]) <= rms(Y[j], B[j]) for j in range(2))
        else "frozen_global"
    )
    print("Frozen development choice", chosen, weight, frozen_name, flush=True)
    for j in (2, 3):
        for name in finalists:
            ps = [job(cuts[j], name, seed, full_steps, 4, keep=j == 3)[0] for seed in (411, 892)]
            full[name].append(np.mean(ps, 0))
    P = {name: np.stack(full[name]) for name in finalists}
    P["average"] = (P[finalists[0]] + P[finalists[1]]) / 2
    q = P[chosen]
    candidates = {
        "reference": B,
        "frozen_global": B + weight * (q - B),
        "frozen_family": B + fw * (q - B),
        "temporal_average": P["average"],
    }
    for name in finalists:
        candidates[name] = P[name]
    for w in (0.05, 0.10, 0.20, 0.35, 0.50, 0.75):
        candidates[f"blend{int(w*100):02d}"] = B + w * (q - B)
    m = []
    for name, v in candidates.items():
        sc = [rms(Y[j], v[j]) for j in range(3)]
        m.append(
            dict(
                recipe=name,
                dev_0605=sc[0],
                dev_0703=sc[1],
                development=rms(Y[:2], v[:2]),
                holdout_0731=sc[2],
                pooled=rms(Y, v[:3]),
            )
        )
    metrics = pd.DataFrame(m)
    metrics.to_csv(out / "v10_validation_metrics.csv", index=False)
    frozen = candidates[frozen_name]
    sufficient = all(r["steps"] >= min(1000, r["target_steps"]) for r in logs if r["stage"] == "full")
    accepted = (
        mode == "FULL"
        and sufficient
        and rms(Y[:2], frozen[:2]) < rms(Y[:2], B[:2])
        and rms(Y[2], frozen[2]) < rms(Y[2], B[2])
        and rms(Y, frozen[:3]) < rms(Y, B[:3])
    )
    for name, v in candidates.items():
        if name != "reference":
            write_submission(
                panel, np.expm1(np.clip(v[-1].reshape(H, -1), 0, 15)), out / (name + "_submission.csv")
            )
    (out / "challenger_submission.csv").write_bytes((out / (frozen_name + "_submission.csv")).read_bytes())
    if accepted:
        (out / "submission.csv").write_bytes((out / "challenger_submission.csv").read_bytes())
    rank = metrics.sort_values("pooled").copy()
    rank["file"] = rank.recipe.map(
        lambda x: "reference_036806.csv" if x == "reference" else x + "_submission.csv"
    )
    rank["sha256"] = [sha(out / f) for f in rank.file]
    rank["already_scored"] = rank.recipe.eq("reference")
    rank["improves_dev_and_holdout"] = (rank.development < rms(Y[:2], B[:2])) & (
        rank.holdout_0731 < rms(Y[2], B[2])
    )
    rank["frozen_candidate"] = rank.recipe.eq(frozen_name)
    rank.drop_duplicates("sha256").to_csv(out / "submission_priority.csv", index=False)
    by = []
    parts = []
    for j in range(3):
        k = pd.MultiIndex.from_product(
            [panel.dates[cuts[j] : cuts[j] + H], stores, families], names=["date", "store_nbr", "family"]
        ).to_frame(index=False)
        k.insert(0, "origin", str(dates[j]))
        k["actual_sales"] = np.expm1(Y[j].ravel())
        for name, v in candidates.items():
            k[name + "_sales"] = np.expm1(v[j].ravel())
            for f, fn in enumerate(families):
                by.append(
                    dict(
                        origin=str(dates[j]), recipe=name, family=fn, rmsle=rms(Y[j, :, :, f], v[j, :, :, f])
                    )
                )
        k["selected_sales"] = np.expm1((frozen if accepted else B)[j].ravel())
        parts.append(k)
    pd.concat(parts, ignore_index=True).to_csv(out / "neural_oof_predictions.csv", index=False)
    pd.DataFrame(by).to_csv(out / "v10_validation_by_family.csv", index=False)
    atomic_npz(
        out / "v10_predictions.npz",
        B=B,
        Y=Y,
        dates=dates,
        **P,
        global_frozen=candidates["frozen_global"],
        family_frozen=candidates["frozen_family"],
    )
    summary = dict(
        mode=mode,
        reference_public_rmsle=0.36806,
        new_public_rmsle=None,
        finalists=finalists,
        chosen=chosen,
        weight=weight,
        frozen_recipe=frozen_name,
        accepted=bool(accepted),
        final="challenger" if accepted else "reference",
        training_steps=sum(x["steps"] for x in logs),
        budget_hours=budget_hours,
        elapsed_hours=(time.monotonic() - start) / 3600,
        all_full_steps=all(x["complete"] for x in logs),
        holdout_is_reused_from_prior_versions=True,
    )
    (out / RUN_SUMMARY_FILE).write_text(json.dumps(summary, indent=2))
    print(metrics.to_string(index=False), flush=True)
    print(summary, flush=True)
    if seasonal_check:
        d2016 = "2016-08-16"
        cut = int(np.searchsorted(panel.dates, np.datetime64(d2016)))
        y = np.log1p(panel.sales[cut : cut + H]).reshape(H, len(stores), len(families))
        ps = []
        diag = []
        for name in finalists:
            p, n = job(cut, name, 411, full_steps, 4, stage="seasonal_diagnostic")
            ps.append(p)
            diag.append(dict(origin=d2016, model=name, steps=n, rmsle=rms(y, p)))
        diag.append(
            dict(
                origin=d2016,
                model="average",
                steps=sum(x["steps"] for x in diag),
                rmsle=rms(y, np.mean(ps, 0)),
            )
        )
        pd.DataFrame(diag).to_csv(out / "v10_seasonal_diagnostics.csv", index=False)
        summary.update(
            training_steps=sum(x["steps"] for x in logs),
            elapsed_hours=(time.monotonic() - start) / 3600,
            all_full_steps=all(x["complete"] for x in logs),
        )
        (out / RUN_SUMMARY_FILE).write_text(json.dumps(summary, indent=2))
    return metrics
