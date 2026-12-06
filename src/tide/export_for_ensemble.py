"""Export Pure TiDE-Pro predictions (0.37610 LB) in the exact (series_id, date) 1D format for Store-Sales ensemble."""
import shutil
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(r"..\Store-Sales-Time-Series-Forecasting")
PROC = REPO / "data" / "processed"
OUT_SEND = Path("for_member4_ensemble")
OUT_SEND.mkdir(parents=True, exist_ok=True)


def main():
    d = np.load("data_cache.npz", allow_pickle=True)
    dates = pd.DatetimeIndex(d["dates"])
    sales_raw = d["sales_raw"]
    store_of = d["store_of"]
    fam_of = d["fam_of"]
    cols = pd.MultiIndex.from_arrays([store_of, fam_of], names=["store_nbr", "family"])

    def zero_rule(pred, origin, n=365):
        out = pred.copy()
        out[:, np.nan_to_num(sales_raw[origin - n + 1 : origin + 1]).sum(0) == 0] = 0
        return out

    # 1. Load Pure TiDE-Weekday (2-seed val jul31_aug15, 4-seed final)
    wk_val = np.mean([np.load(f"pure_tide_out/tide_wk_jul31_aug15_seed{s}.npy") for s in [42, 123]], axis=0)
    wk_test = np.mean([np.load(f"pure_tide_out/tide_wk_final_seed{s}.npy") for s in [42, 123, 7, 2024]], axis=0)

    o_val = dates.get_loc(pd.Timestamp("2017-07-30"))
    o_test = dates.get_loc(pd.Timestamp("2017-08-15"))
    wk_val = zero_rule(wk_val, o_val)
    wk_test = zero_rule(wk_test, o_test)

    # 2. Load Pure TiDE-Yearly (3-seed) and blend with 0.675 / 0.325 (exact 0.37610 LB)
    yr_val = np.mean([np.load(f"results/tide_models/tide_yearly_jul31_aug15_seed{s}.npy") for s in [42, 123, 456]], axis=0)
    yr_test = np.mean([np.load(f"results/tide_models/tide_yearly_final_seed{s}.npy") for s in [42, 123, 456]], axis=0)
    yr_val = zero_rule(yr_val, o_val)
    yr_test = zero_rule(yr_test, o_test)

    w = 0.675
    opt_val = np.clip(w * wk_val + (1 - w) * yr_val, 0.0, None)   # (16, 1782)
    opt_test = np.clip(w * wk_test + (1 - w) * yr_test, 0.0, None) # (16, 1782)

    # 3. Align to train_clean.parquet (is_val == 1) and test_clean.parquet sorted by (series_id, date)
    tr = pd.read_parquet(PROC / "train_clean.parquet")
    te = pd.read_parquet(PROC / "test_clean.parquet")

    val_df = tr[tr["is_val"] == 1].sort_values(["series_id", "date"]).copy()
    test_df = te.sort_values(["series_id", "date"]).copy()

    val_frame = pd.DataFrame(opt_val, index=dates[o_val + 1 : o_val + 17], columns=cols)
    val_frame.index.name = "date"
    val_long = val_frame.stack(["store_nbr", "family"], future_stack=True).rename("pred").reset_index()
    val_merged = val_df[["series_id", "date", "store_nbr", "family", "sales"]].merge(
        val_long, on=["date", "store_nbr", "family"], how="left", validate="one_to_one"
    )
    assert val_merged["pred"].notna().all() and len(val_merged) == 27664
    val_arr = val_merged["pred"].to_numpy(np.float32)

    # Verify RMSLE on kept 27,664 val rows
    y_val_true = np.log1p(val_merged["sales"].to_numpy(np.float64))
    val_rmsle = float(np.sqrt(np.mean((val_arr.astype(np.float64) - y_val_true) ** 2)))
    print(f"Aligned VAL shape={val_arr.shape}, dtype={val_arr.dtype}, RMSLE(27664)={val_rmsle:.5f}")

    test_frame = pd.DataFrame(opt_test, index=dates[o_test + 1 : o_test + 17], columns=cols)
    test_frame.index.name = "date"
    test_long = test_frame.stack(["store_nbr", "family"], future_stack=True).rename("pred").reset_index()
    test_merged = test_df[["series_id", "date", "store_nbr", "family"]].merge(
        test_long, on=["date", "store_nbr", "family"], how="left", validate="one_to_one"
    )
    assert test_merged["pred"].notna().all() and len(test_merged) == 28512
    test_arr = test_merged["pred"].to_numpy(np.float32)
    print(f"Aligned TEST shape={test_arr.shape}, dtype={test_arr.dtype}, mean(log1p)={test_arr.mean():.4f}")

    # Save to for_member4_ensemble/ AND repo predictions/
    np.save(OUT_SEND / "val_pred_tide.npy", val_arr)
    np.save(OUT_SEND / "test_pred_tide.npy", test_arr)

    (REPO / "predictions" / "val").mkdir(parents=True, exist_ok=True)
    (REPO / "predictions" / "test").mkdir(parents=True, exist_ok=True)
    np.save(REPO / "predictions" / "val" / "val_pred_tide.npy", val_arr)
    np.save(REPO / "predictions" / "test" / "test_pred_tide.npy", test_arr)

    # Zip for easy sharing
    zip_path = Path("for_member4_ensemble.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT_SEND / "val_pred_tide.npy", arcname="predictions/val/val_pred_tide.npy")
        zf.write(OUT_SEND / "test_pred_tide.npy", arcname="predictions/test/test_pred_tide.npy")
    print(f"Created {OUT_SEND}/ and {zip_path} ({zip_path.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
