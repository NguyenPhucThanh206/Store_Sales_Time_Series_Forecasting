"""Train and evaluate Pure TiDE-Pro (Weekday-Aligned Residual Baseline + Multi-Scale Past) and generate Kaggle submission."""
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd

from tide_bench import (
    DEVICE,
    FINAL_ORIGIN,
    FOLDS,
    H,
    build_features,
    GPUBatchMaker,
    load_data,
    rmsle_log,
    train_and_eval_fold,
    zero_rule,
)

OUT_DIR = Path("pure_tide_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_TEST = Path(r"..\Store-Sales-Time-Series-Forecasting\data\raw\test.csv")

VAL_SEEDS = [42, 123]
FINAL_SEEDS = [42, 123, 7, 2024]


def save_npy_atomic(arr: np.ndarray, path: Path):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def write_submission(pred_log: np.ndarray, data: dict, cut: int, out_path: Path):
    test = pd.read_csv(RAW_TEST, parse_dates=["date"])
    dates = data["dates"]
    cols = pd.MultiIndex.from_arrays([data["store_of"], data["fam_of"]], names=["store_nbr", "family"])
    vals = np.expm1(np.maximum(pred_log, 0.0)).astype(np.float64)
    frame = pd.DataFrame(vals, index=dates[cut + 1 : cut + 1 + H], columns=cols)
    frame.index.name = "date"
    long = frame.stack(["store_nbr", "family"], future_stack=True).rename("sales").reset_index()
    sub = test[["id", "date", "store_nbr", "family"]].merge(
        long, on=["date", "store_nbr", "family"], how="left", validate="one_to_one"
    )[["id", "sales"]]
    assert len(sub) == len(test) and sub["id"].equals(test["id"])
    assert np.isfinite(sub["sales"]).all() and (sub["sales"] >= 0).all()
    sub.to_csv(out_path, index=False)
    print(f"Saved submission: {out_path} | shape={sub.shape} | mean={sub['sales'].mean():.2f}", flush=True)


def main():
    t0 = time.time()
    data = load_data()
    cal_x, ser_x = build_features(data, rich_cov=False, lean_cov=False)
    bm = GPUBatchMaker(data, cal_x, ser_x, L=112, weekday_base=True)
    print(f"Pure TiDE-Pro | DEVICE={DEVICE} | L=112 | n_cov={bm.n_cov} | extra_past={bm.n_extra_past}", flush=True)

    # 1. Train / load 4-fold CV predictions
    wk_preds = {}
    val_rows = []
    for tag, day in FOLDS.items():
        cut = data["dates"].get_loc(pd.Timestamp(day))
        seed_preds = []
        for seed in VAL_SEEDS:
            p_path = OUT_DIR / f"tide_wk_{tag}_seed{seed}.npy"
            if p_path.exists():
                pred = np.load(p_path)
            else:
                tf = time.time()
                pred = train_and_eval_fold(
                    data, bm, cut=cut, seed=seed, steps=12000, batch=1024, lr=1e-3, bf16=True
                )
                save_npy_atomic(pred, p_path)
                print(f"  [{tag} seed={seed}] done in {time.time() - tf:.1f}s", flush=True)
            seed_preds.append(pred)
        ens = zero_rule(np.mean(seed_preds, axis=0), data["sales_raw"], cut)
        wk_preds[tag] = ens
        sc = rmsle_log(ens, data["sales_raw"], cut)
        val_rows.append({"fold": tag, "tide_weekday": sc})
        print(f"Fold {tag} (2-seed): {sc:.5f}", flush=True)

    # 2. Train / load final predictions (4 seeds)
    cut_final = data["dates"].get_loc(pd.Timestamp(FINAL_ORIGIN))
    final_preds = []
    for seed in FINAL_SEEDS:
        p_path = OUT_DIR / f"tide_wk_final_seed{seed}.npy"
        if p_path.exists():
            pred = np.load(p_path)
        else:
            tf = time.time()
            pred = train_and_eval_fold(
                data, bm, cut=cut_final, seed=seed, steps=12000, batch=1024, lr=1e-3, bf16=True
            )
            save_npy_atomic(pred, p_path)
            print(f"  [final seed={seed}] done in {time.time() - tf:.1f}s", flush=True)
        final_preds.append(pred)
    wk_final = zero_rule(np.mean(final_preds, axis=0), data["sales_raw"], cut_final)

    # 3. Evaluate pure TiDE-Weekday vs LOO-blend with existing pure TiDE-Yearly (if present)
    yearly_dir = Path("results/tide_models")
    has_yearly = all((yearly_dir / f"tide_yearly_{tag}_seed42.npy").exists() for tag in list(FOLDS) + ["final"])
    if has_yearly:
        yr_preds = {}
        for tag, day in FOLDS.items():
            cut = data["dates"].get_loc(pd.Timestamp(day))
            arrs = [np.load(yearly_dir / f"tide_yearly_{tag}_seed{s}.npy") for s in [42, 123, 456] if (yearly_dir / f"tide_yearly_{tag}_seed{s}.npy").exists()]
            yr_preds[tag] = zero_rule(np.mean(arrs, axis=0), data["sales_raw"], cut)
        yr_final_arrs = [np.load(yearly_dir / f"tide_yearly_final_seed{s}.npy") for s in [42, 123, 456] if (yearly_dir / f"tide_yearly_final_seed{s}.npy").exists()]
        yr_final = zero_rule(np.mean(yr_final_arrs, axis=0), data["sales_raw"], cut_final)

        weights = np.linspace(0.0, 1.0, 41)
        for row in val_rows:
            tag = row["fold"]
            cut = data["dates"].get_loc(pd.Timestamp(FOLDS[tag]))
            row["tide_yearly"] = rmsle_log(yr_preds[tag], data["sales_raw"], cut)

        # Global grid search + LOO check
        best_w, best_mean = 1.0, 999.0
        for w in weights:
            m = np.mean([rmsle_log(w * wk_preds[t] + (1 - w) * yr_preds[t], data["sales_raw"], data["dates"].get_loc(pd.Timestamp(FOLDS[t]))) for t in FOLDS])
            if m < best_mean:
                best_mean, best_w = m, float(w)
        for row in val_rows:
            tag = row["fold"]
            cut = data["dates"].get_loc(pd.Timestamp(FOLDS[tag]))
            row["pure_tide_blend"] = rmsle_log(best_w * wk_preds[tag] + (1 - best_w) * yr_preds[tag], data["sales_raw"], cut)
        print(f"Pure TiDE blend weight (weekday={best_w:.3f}, yearly={1-best_w:.3f}) -> MEAN CV={best_mean:.5f}", flush=True)
    else:
        best_w = 1.0

    df_val = pd.DataFrame(val_rows)
    df_val.to_csv(OUT_DIR / "validation_results.csv", index=False)
    print("\n=== 4-FOLD VALIDATION SUMMARY ===")
    print(df_val.to_string(index=False))
    print("Mean:", df_val.drop(columns=["fold"]).mean().to_dict(), flush=True)

    write_submission(wk_final, data, cut_final, Path("submission_pure_tide_weekday.csv"))
    if has_yearly and best_w < 1.0:
        blend_final = best_w * wk_final + (1 - best_w) * yr_final
        write_submission(blend_final, data, cut_final, Path("submission_pure_tide_optimized.csv"))
    else:
        write_submission(wk_final, data, cut_final, Path("submission_pure_tide_optimized.csv"))

    (OUT_DIR / "config.json").write_text(
        json.dumps(
            {
                "model": "Pure TiDE-Pro (Weekday-Aligned Residual Baseline)",
                "L": 112,
                "steps": 12000,
                "batch": 1024,
                "lr": 1e-3,
                "hidden": 256,
                "r": 4,
                "p": 16,
                "dropout": 0.2,
                "val_seeds": VAL_SEEDS,
                "final_seeds": FINAL_SEEDS,
                "blend_weight_weekday": best_w,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"All done in {(time.time() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
