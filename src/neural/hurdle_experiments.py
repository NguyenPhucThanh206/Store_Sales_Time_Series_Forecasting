"""Huấn luyện, kiểm định theo thời gian và xuất dự báo từ các mạng Hurdle."""

import gc
import hashlib
import io
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .deep_panel_open import predict_open_probability
from .deep_schedule import neural_schedule
from .forecast import load_panel, write_submission
from .paths import DATA_FILES
from .promotion_schedule import checked_panel
from .seasonal_hurdle import train_seasonal_hurdle
from .sparse_hurdle import train_sparse_hurdle


@dataclass(frozen=True)
class HurdleExperiment:
    """Cấu hình huấn luyện và thông tin bộ dự báo tham chiếu của một thí nghiệm."""

    name: str
    archive_tag: str
    cache_file: str
    cache_env: str
    cache_sha256: str
    reference_score: float
    variants: tuple[str, str]
    seeds: tuple[int, int]
    steps: int
    samples: int
    last_fold_tolerance: float

    @property
    def reference_file(self):
        score = f"{self.reference_score:.5f}".replace(".", "")
        return f"reference_{score}.csv"


SEASONAL = HurdleExperiment(
    "seasonal_hurdle",
    "v4",
    "pure_neural_v4_cache.npz",
    "PURE_NEURAL_V4_CACHE_PATH",
    "167a4520feb83391da621e779b3440ceed09ca1bee46e478cb4b83c24f3e53ef",
    0.36946,
    ("seasonal", "recent"),
    (411, 892),
    3600,
    65000,
    0.0003,
)
SPARSE = HurdleExperiment(
    "sparse_hurdle",
    "v5",
    "pure_neural_v5_cache.npz",
    "PURE_NEURAL_V5_CACHE_PATH",
    "ec76110fd53536e26cd0d6551420df14b787eb717a3dfad5bed34f13cc17bd76",
    0.36897,
    ("balanced", "sparse"),
    (1411, 1892),
    4800,
    90000,
    0.0002,
)


def load_reference(experiment, data_dir, cache_path):
    """Kiểm tra dự báo tham chiếu, nhãn lịch sử và thứ tự ID của tập test."""
    digest = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    if digest != experiment.cache_sha256:
        raise ValueError(f"SHA-256 của bộ dự báo tham chiếu không khớp: {cache_path}")

    panel = load_panel(data_dir)
    shape = (panel.horizon, len(panel.stores), len(panel.families))
    assert shape == (16, 54, 33), f"Kích thước dữ liệu ngoài dự kiến: {shape}"
    with np.load(cache_path, allow_pickle=False) as cache:
        dates = cache["dates"]
        truth = cache["Y"].astype("float64")
        reference_bytes = cache["reference"].tobytes()
        assert np.array_equal(cache["ids"], panel.sample_ids), "ID của tập test không khớp."
        assert np.array_equal(cache["stores"], panel.stores), "Thứ tự cửa hàng không khớp."
        assert np.array_equal(cache["families"], panel.families), "Thứ tự nhóm hàng không khớp."
        if experiment == SEASONAL:
            anchor = cache["A"].astype("float64")
            predictions = cache["P"].astype("float32")
            assert predictions.shape == (4, *shape, 14)
            assert np.isfinite(predictions).all() and (predictions >= 0).all()
            original, residual = predictions[..., 12], predictions[..., 7]
        else:
            anchor = cache["B"].astype("float64")
            original = cache["O"].astype("float64")
            residual = cache["R"].astype("float64")

    assert truth.shape == (3, *shape)
    assert all(values.shape == (4, *shape) for values in (anchor, original, residual))
    assert all(np.isfinite(values).all() and (values >= 0).all() for values in (anchor, original, residual))
    cuts = np.searchsorted(panel.dates, dates.astype("datetime64[D]"))
    assert np.array_equal(panel.dates[cuts], dates.astype("datetime64[D]")) and cuts[-1] == panel.test_start
    for fold, cut in enumerate(cuts[:-1]):
        observed = np.log1p(panel.sales[cut : cut + panel.horizon].astype("float64")).reshape(shape)
        assert np.allclose(
            observed, truth[fold], atol=2e-6, rtol=1e-6, equal_nan=True
        ), "Nhãn OOF không khớp."
        truth[fold] = observed

    reference = pd.read_csv(io.BytesIO(reference_bytes))
    test_sales = np.expm1(anchor[-1].reshape(panel.horizon, -1)[panel.test_days, panel.test_series])
    expected = pd.Series(test_sales, index=panel.test_ids).loc[panel.sample_ids].to_numpy()
    assert np.array_equal(reference.id.to_numpy(), panel.sample_ids), "ID của CSV tham chiếu không khớp."
    assert np.allclose(
        np.log1p(expected), np.log1p(reference.sales), atol=2e-6, rtol=1e-6
    ), "Dự báo test không khớp."
    return panel, dates, cuts, truth, anchor, original, residual, reference_bytes


def training_cache(experiment, mode, threads, data_dir, out):
    """Chỉ dùng lại dự báo huấn luyện khi mã, dữ liệu và cấu hình cùng khớp."""
    full = mode == "FULL"
    steps, samples, batch = (experiment.steps, experiment.samples, 96) if full else (3, 500, 16)
    fingerprint = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        fingerprint.update(path.name.encode())
        fingerprint.update(path.read_bytes())
    for name in DATA_FILES:
        with (data_dir / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                fingerprint.update(chunk)
    fingerprint.update(repr((experiment.name, mode, steps, samples, batch, threads)).encode())
    cache_dir = out / f"{experiment.archive_tag}_hurdle_cache_{mode.lower()}"
    cache_dir.mkdir(exist_ok=True)
    return cache_dir, fingerprint.hexdigest()[:16], steps, samples, batch


def train_forecasts(experiment, panel, cuts, data_dir, out, mode, threads):
    """Huấn luyện hai biến thể tại từng mốc và nhân với xác suất cửa hàng mở."""
    cache_dir, fingerprint, steps, samples, batch = training_cache(experiment, mode, threads, data_dir, out)
    train_model = train_seasonal_hurdle if experiment == SEASONAL else train_sparse_hurdle
    horizon = panel.horizon
    shape = (horizon, len(panel.stores), len(panel.families), 2)
    full = mode == "FULL"
    forecasts = []
    for cut in cuts:
        path = cache_dir / f"{fingerprint}_{cut}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as cached:
                saved = cached["pred"]
            if saved.shape == shape and np.isfinite(saved).all() and (saved >= 0).all():
                forecasts.append(saved)
                continue

        # Che doanh số từ mốc dự báo để các bước tạo đặc trưng chỉ thấy lịch sử.
        stop = cut + horizon
        sales = panel.sales[:stop].copy()
        sales[cut:] = np.nan
        forecast_panel = replace(
            panel,
            dates=panel.dates[:stop].copy(),
            sales=sales,
            promos=panel.promos[:stop].copy(),
            test_start=cut,
        )
        print(f"Mốc dự báo: {panel.dates[cut]}", flush=True)
        probability = predict_open_probability(
            forecast_panel, cut, steps=720 if full else 3, threads=threads, run_lengths=True
        )
        adjusted, repair = (
            neural_schedule(forecast_panel, data_dir, cut) if full else checked_panel(forecast_panel, cut)
        )
        print(f"Điều chỉnh lịch khuyến mãi: {repair}", flush=True)
        variants = []
        for variant, seed in zip(experiment.variants, experiment.seeds):
            raw = train_model(
                adjusted,
                data_dir,
                cut,
                variant=variant,
                steps=steps,
                samples=samples,
                seed=seed,
                threads=threads,
                batch=batch,
            )
            variants.append(raw * probability[:, :, None])
            gc.collect()
        prediction = np.stack(variants, axis=-1).astype("float32")
        assert np.isfinite(prediction).all() and (prediction >= 0).all()
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, pred=prediction)
        os.replace(temp, path)
        forecasts.append(prediction)
    return np.stack(forecasts).astype("float64")


def make_recipes(experiment, forecasts, anchor, original, residual, truth):
    """Tạo các công thức trộn trên thang log1p. Chỉ dùng fold trước để tính trọng số."""
    first, second = experiment.variants
    average = forecasts.mean(axis=-1)

    def family_weights(fold):
        if fold == 0:
            return np.full(anchor.shape[-1], 0.10)
        delta = average[:fold] - anchor[:fold]
        error = truth[:fold] - anchor[:fold]
        cross = np.nanmean(delta * error, axis=(0, 1, 2))
        variance = np.nanmean(delta**2, axis=(0, 1, 2))
        if experiment == SEASONAL:
            return np.clip(cross / (variance + 0.04), 0, 0.35)
        return np.clip((cross + 0.025 * 0.10) / (variance + 0.025), 0, 0.30)

    weights = np.stack([family_weights(fold) for fold in range(len(anchor))])
    recipes = {
        "reference": anchor,
        "original_baseline": original,
        first: forecasts[..., 0],
        second: forecasts[..., 1],
        "average": average,
    }
    for percent in (5, 10, 20, 35):
        recipes[f"blend{percent:02d}"] = anchor + (percent / 100) * (average - anchor)
    for variant in experiment.variants:
        recipes[f"{variant}20"] = anchor + 0.2 * (recipes[variant] - anchor)
    if experiment == SEASONAL:
        recipes["family_shrunk"] = anchor + weights[:, None, None, :] * (average - anchor)
        recipes["cached_residual15"] = anchor + 0.15 * (residual - anchor)
    else:
        recipes["residual10"] = 0.90 * anchor + 0.10 * residual
        recipes["residual15"] = 0.85 * anchor + 0.15 * residual
        recipes["dual_residual"] = 0.80 * anchor + 0.10 * residual + 0.10 * average
        recipes["family_gate"] = anchor + weights[:, None, None, :] * (average - anchor)
    return recipes, weights


def validate(experiment, panel, dates, cuts, truth, recipes):
    """Đo RMSLE theo fold và nhóm hàng, sau đó chọn ứng viên dựa trên validation."""
    fold_rows, family_rows, oof_frames = [], [], []
    for fold, cut in enumerate(cuts[:-1]):
        horizon = panel.horizon
        keys = pd.MultiIndex.from_product(
            [panel.dates[cut : cut + horizon], panel.stores, panel.families],
            names=["date", "store_nbr", "family"],
        )
        frame = keys.to_frame(index=False)
        frame.insert(0, "origin", str(dates[fold]))
        frame["sales"] = np.expm1(truth[fold]).ravel()
        for name, predictions in recipes.items():
            pred = np.maximum(predictions[fold], 0)
            error = (pred - truth[fold]) ** 2
            mse = float(np.nanmean(error))
            fold_rows.append(
                dict(
                    origin=str(dates[fold]),
                    recipe=name,
                    mse=mse,
                    rmsle=np.sqrt(mse),
                    n=np.isfinite(error).sum(),
                )
            )
            for index, family in enumerate(panel.families):
                family_error = error[:, :, index]
                family_rows.append(
                    dict(
                        origin=str(dates[fold]),
                        family=family,
                        recipe=name,
                        rmsle=np.sqrt(np.nanmean(family_error)),
                        n=np.isfinite(family_error).sum(),
                    )
                )
            frame[name] = np.expm1(pred).ravel()
        oof_frames.append(frame)
    by_fold, by_family = pd.DataFrame(fold_rows), pd.DataFrame(family_rows)
    rows = []
    for name, group in by_fold.groupby("recipe", sort=False):
        group = group.sort_values("origin")
        rows.append(
            dict(
                recipe=name,
                pooled_rmsle=np.sqrt(np.average(group.mse, weights=group.n)),
                weighted_rmsle=np.sqrt(np.average(group.mse, weights=group.n * np.array([1, 1.25, 1.5]))),
                last_fold=group.rmsle.iloc[-1],
            )
        )
    metrics = pd.DataFrame(rows).sort_values("weighted_rmsle").reset_index(drop=True)
    baseline = metrics[metrics.recipe == "reference"].iloc[0]
    metrics["gain_vs_reference"] = baseline.weighted_rmsle - metrics.weighted_rmsle
    candidates = metrics[~metrics.recipe.isin(["reference", "original_baseline"])]
    challenger = candidates.iloc[0].recipe
    eligible = candidates[
        (candidates.gain_vs_reference >= 0.00015)
        & (candidates.last_fold <= baseline.last_fold + experiment.last_fold_tolerance)
    ]
    selected = eligible.iloc[0].recipe if len(eligible) else "reference"
    oof = pd.concat(oof_frames, ignore_index=True)
    oof["selected_neural"] = oof[selected]
    oof["challenger_neural"] = oof[challenger]
    return metrics, by_fold, by_family, oof, selected, challenger


def run_hurdle(experiment, data_dir, cache_path, out, *, mode="FULL", threads=2):
    """Chạy một thí nghiệm và xuất bảng điểm, dự báo test và OOF theo bộ khóa chung."""
    if mode not in ("FULL", "SMOKE"):
        raise ValueError("MODE phải là FULL hoặc SMOKE.")
    if mode == "SMOKE":
        out = out / "smoke"
    torch.set_num_threads(threads)
    panel, dates, cuts, truth, anchor, original, residual, reference = load_reference(
        experiment, data_dir, cache_path
    )
    out.mkdir(parents=True, exist_ok=True)
    if mode == "FULL":
        (out / experiment.reference_file).write_bytes(reference)
    forecasts = train_forecasts(experiment, panel, cuts, data_dir, out, mode, threads)
    recipes, weights = make_recipes(experiment, forecasts, anchor, original, residual, truth)
    metrics, by_fold, by_family, oof, selected, challenger = validate(
        experiment, panel, dates, cuts, truth, recipes
    )

    paths = {}
    for name, values in recipes.items():
        if name == "reference" and mode == "FULL":
            paths[name] = out / experiment.reference_file
            continue
        path = out / f"{name}_submission.csv"
        sales = np.expm1(np.clip(values[-1], 0, 18)).reshape(panel.horizon, -1)
        write_submission(panel, sales, path)
        check = pd.read_csv(path)
        assert list(check.columns) == ["id", "sales"] and len(check) == 28512
        assert np.array_equal(check.id.to_numpy(), panel.sample_ids)
        assert np.isfinite(check.sales).all() and (check.sales >= 0).all()
        paths[name] = path
    (out / "submission.csv").write_bytes(paths[selected].read_bytes())
    (out / "challenger_submission.csv").write_bytes(paths[challenger].read_bytes())

    ranks = []
    seen = set()
    for row in metrics.itertuples(index=False):
        if row.recipe in ("reference", "original_baseline"):
            continue
        path = paths[row.recipe]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        ranks.append(
            dict(
                recipe=row.recipe,
                file=path.name,
                validation_rmsle=row.weighted_rmsle,
                last_fold=row.last_fold,
                gain_vs_reference=row.gain_vs_reference,
            )
        )
    pd.DataFrame(ranks).to_csv(out / "submission_priority.csv", index=False)
    oof.to_csv(out / "neural_oof_predictions.csv", index=False)
    stem = experiment.archive_tag
    metrics.to_csv(out / f"{stem}_validation_metrics.csv", index=False)
    by_fold.to_csv(out / f"{stem}_validation_by_fold.csv", index=False)
    by_family.to_csv(out / f"{stem}_validation_by_family.csv", index=False)
    pd.DataFrame({"family": panel.families, "new_network_weight": weights[-1]}).to_csv(
        out / "family_weights.csv", index=False
    )
    np.savez_compressed(
        out / f"{stem}_neural_predictions.npz",
        pred=forecasts,
        anchor=anchor,
        dates=dates,
        selected=recipes[selected][-1],
        challenger=recipes[challenger][-1],
    )
    summary = dict(
        mode=mode,
        reference_public_score=experiment.reference_score,
        selected=selected,
        challenger=challenger,
        validation=metrics.to_dict("records"),
    )
    (out / f"{stem}_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return metrics
