"""Xuất dự báo của ba mô hình nền sang định dạng dùng chung cho ensemble v011.

Mỗi mô hình có một cặp mảng trong `predictions/`:
    predictions/val/val_pred_<ten>.npy    (27664,) float32, fold 2017-07-31..2017-08-15
    predictions/test/test_pred_<ten>.npy  (28512,) float32, 2017-08-16..2017-08-31
Cả hai mảng ở thang log1p, sắp theo (series_id, date). `series_id` là thứ tự
(store_nbr, family) tăng dần. Mảng val bỏ 53 chuỗi không có doanh số nào trong
train, giống `predictions/val/val_pred_tide.npy`.

Nguồn đầu vào là output Kaggle của từng mô hình (không nằm trong repo):
    neural_v10 : v006 FrozenFamily, `pure_neural_best_036765_oof.csv` và
                 `pure_neural_best_036765_submission.csv`
    tide10h    : v010 cấu hình E, `seeds/tide_E_jul31_aug15_seed42.npy` và `tide_E.csv`
    darts_v3   : v009 `submission_rule_promofix.csv` và cache fold `jul31`
                 của 18 model trong tổ hợp `rule` (= chosen + cat2)

Ví dụ:
    python src/ensemble/export_predictions.py --data-dir data/raw \
        --v10-oof ".../pure_neural_best_036765_oof.csv" \
        --v10-test ".../pure_neural_best_036765_submission.csv" \
        --tide-val ".../tide10h/seeds/tide_E_jul31_aug15_seed42.npy" \
        --tide-test ".../tide10h/tide_E.csv" \
        --darts-test ".../submission_rule_promofix.csv" \
        --darts-fold-dirs ".../darts_cache_jul31" ".../Store Sales Darts v3_output/cache"
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
VAL_ORIGIN = pd.Timestamp("2017-07-30")
H = 16
N_VAL_ROWS = 27664
N_TEST_ROWS = 28512

# Tổ hợp `rule` của Darts v3: 16 model nền bỏ lags 7, thêm nhóm `cat` và `cat2`.
DARTS_RULE_MEMBERS = [
    f"{kind}_L{lag}_{hist}" for lag in (63, 365, 730) for hist in ("all", "2015") for kind in ("lgbm", "xgb")
] + ["cat_L63_2015", "cat_L365_2015", "cat_L182_2015", "cat_L730_2015", "cat_L63_all", "cat_L365_all"]
DARTS_ZERO_WINDOW = 21     # cửa sổ luật dự báo 0 của Darts v3
TIDE_ZERO_WINDOW = 365     # cửa sổ luật dự báo 0 của TiDE 10h


def load_frames(data_dir):
    train = pd.read_csv(Path(data_dir) / "train.csv", parse_dates=["date"],
                        usecols=["date", "store_nbr", "family", "sales"])
    test = pd.read_csv(Path(data_dir) / "test.csv", parse_dates=["date"])
    return train, test


def series_index(train):
    """Thứ tự series_id và mặt nạ các chuỗi được giữ trong tập val."""
    cols = pd.MultiIndex.from_product(
        [sorted(train.store_nbr.unique()), sorted(train.family.unique())], names=["store_nbr", "family"])
    total = train.groupby(["store_nbr", "family"])["sales"].sum().reindex(cols)
    keep = (total > 0).to_numpy()
    return cols, keep


def wide_actual(train, cols):
    act = train.pivot_table(index="date", columns=["store_nbr", "family"], values="sales")
    act = act.reindex(pd.date_range(act.index.min(), act.index.max())).fillna(0.0)
    return act.reindex(columns=cols).fillna(0.0)


def zero_series(actual, origin, window):
    return (actual.loc[:origin].iloc[-window:].sum(axis=0) == 0).to_numpy()


def to_val_vector(wide_log, keep):
    """(16, 1782) theo thứ tự cột series_id -> (27664,) theo (series_id, date)."""
    assert wide_log.shape == (H, len(keep))
    out = wide_log[:, keep].T.reshape(-1).astype(np.float32)
    assert out.shape == (N_VAL_ROWS,) and np.isfinite(out).all()
    return out


def submission_to_test_vector(path, test, cols):
    """CSV nộp Kaggle (id, sales) -> (28512,) log1p theo (series_id, date)."""
    sub = pd.read_csv(path)
    frame = test[["id", "date", "store_nbr", "family"]].merge(sub, on="id", how="left", validate="one_to_one")
    assert frame["sales"].notna().all(), path
    sid = pd.Series(np.arange(len(cols)), index=cols)
    frame["series_id"] = sid.reindex(pd.MultiIndex.from_frame(frame[["store_nbr", "family"]])).to_numpy()
    frame = frame.sort_values(["series_id", "date"])
    out = np.log1p(frame["sales"].clip(lower=0).to_numpy(np.float64)).astype(np.float32)
    assert out.shape == (N_TEST_ROWS,) and np.isfinite(out).all()
    return out


def neural_val(oof_path, cols):
    oof = pd.read_csv(oof_path, parse_dates=["origin", "date"])
    oof = oof[oof["origin"] == VAL_ORIGIN + pd.Timedelta(days=1)]
    days = pd.date_range(VAL_ORIGIN + pd.Timedelta(days=1), periods=H)
    wide = oof.pivot_table(index="date", columns=["store_nbr", "family"], values="predicted_sales")
    wide = wide.reindex(index=days, columns=cols)
    assert wide.notna().all().all(), "OOF V10 thiếu dòng ở fold 2017-07-31"
    return np.log1p(wide.clip(lower=0).to_numpy(np.float64))


def tide_val(npy_path, actual):
    pred = np.load(npy_path).astype(np.float64)          # (16, 1782) log1p, thứ tự series_id
    pred[:, zero_series(actual, VAL_ORIGIN, TIDE_ZERO_WINDOW)] = 0.0
    return pred


def darts_val(fold_dirs, actual):
    stack = []
    for name in DARTS_RULE_MEMBERS:
        hits = sorted({p for d in fold_dirs for p in glob.glob(os.path.join(d, f"{name}__jul31__full__*.npy"))})
        assert len(hits) == 1, f"{name}: cần đúng 1 file cache jul31, thấy {len(hits)}"
        stack.append(np.load(hits[0]).astype(np.float64))
    pred = np.stack(stack).mean(axis=0)                    # trung bình số học trên thang doanh số
    pred[:, zero_series(actual, VAL_ORIGIN, DARTS_ZERO_WINDOW)] = 0.0
    return np.log1p(np.clip(pred, 0, None))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(REPO / "data" / "raw"))
    ap.add_argument("--v10-oof", required=True)
    ap.add_argument("--v10-test", required=True)
    ap.add_argument("--tide-val", required=True)
    ap.add_argument("--tide-test", required=True)
    ap.add_argument("--darts-test", required=True)
    ap.add_argument("--darts-fold-dirs", nargs="+", required=True)
    ap.add_argument("--out-dir", default=str(REPO / "predictions"))
    args = ap.parse_args()

    train, test = load_frames(args.data_dir)
    cols, keep = series_index(train)
    assert keep.sum() * H == N_VAL_ROWS
    actual = wide_actual(train, cols)
    days = pd.date_range(VAL_ORIGIN + pd.Timedelta(days=1), periods=H)
    y_val = to_val_vector(np.log1p(actual.loc[days].to_numpy()), keep)

    models = {
        "neural_v10": (neural_val(args.v10_oof, cols), args.v10_test),
        "tide10h": (tide_val(args.tide_val, actual), args.tide_test),
        "darts_v3": (darts_val(args.darts_fold_dirs, actual), args.darts_test),
    }
    out = Path(args.out_dir)
    (out / "val").mkdir(parents=True, exist_ok=True)
    (out / "test").mkdir(parents=True, exist_ok=True)
    for name, (val_wide, test_csv) in models.items():
        val = to_val_vector(val_wide, keep)
        test_vec = submission_to_test_vector(test_csv, test, cols)
        np.save(out / "val" / f"val_pred_{name}.npy", val)
        np.save(out / "test" / f"test_pred_{name}.npy", test_vec)
        rmsle = float(np.sqrt(np.mean((val.astype(np.float64) - y_val) ** 2)))
        print(f"{name:11s} val {val.shape} test {test_vec.shape} | RMSLE val ({N_VAL_ROWS} dòng) = {rmsle:.5f}")


if __name__ == "__main__":
    main()
