# v003 — Pure TiDE-Pro (Weekday-Aligned Residual Baseline + Multi-Scale Past)

- Người thực hiện: Doãn Duy Lợi
- Ngày lưu (YYYY-MM-DD): 2026-12-06
- URL notebook Kaggle: (Chạy local GPU RTX 4050 & tương thích Kaggle/Colab)
- Số phiên bản Kaggle: v003
- Tên file notebook trong thư mục này: `tide_v3_weekday_pro.ipynb`
- URL Kaggle Output / kết quả submission (nếu có): `submission_pure_tide_weekday.csv` (LB: `0.37671`), `submission_pure_tide_optimized.csv` (LB: **`0.37610`**)

## Thay đổi chính

- Mô hình: 100% **thuần TiDE** (`L=112, H=16, hidden=256, r=4, p=16, dropout=0.2, ReLU`), bổ sung nhánh `extra_past` (12 chiều) vào Dense Encoder và dùng `bfloat16` autocast + GPU-native `GPUBatchMaker`.
- Đặc trưng / tiền xử lý:
  - **Weekday-Aligned Residual Baseline (`weekday_base`)**: Thay vì chỉ trừ `level` vô hướng (trung bình 28 ngày), mô hình ước lượng độ lệch theo 7 thứ trong tuần `dow_offset[0..6]` của **riêng từng chuỗi `(store, family)`** trên `L=112` ngày gần nhất (có Bayesian shrinkage `prior=4.0` để ổn định với chuỗi thưa), rồi chuẩn hóa cả `past_y` và `y` theo `base(t) = level + dow_offset[dow(t)]`.
  - **Multi-Scale Past Summary (`extra_past = 12` chiều)**: Truyền thêm `7` giá trị `dow_means` + `5` thống kê đa khung (`m7, m14, m56, mL, std28`) trực tiếp vào Encoder.
  - **Ablation loại bỏ overfit**: Đã kiểm chứng trên CV và loại bỏ các thay đổi gây overfit như tăng quá mức số chiều covariates (`n_cov=58`, `r=16`, `hidden=384`), đưa `static` vào `temporal` decoder, hay `recency_tau=1.25` (làm mất dữ liệu mùa hè các năm trước).
- Tham số đáng chú ý: `L=112`, `steps=12000`, `batch=1024`, `lr=1e-3`, `bf16=True`; `VAL_SEEDS=[42, 123]`, `FINAL_SEEDS=[42, 123, 7, 2024]`; blend thuần TiDE tối ưu trên 4-fold CV (`0.675 * tide_weekday + 0.325 * tide_yearly`).
- Khác biệt so với phiên bản trước (`v002`): Loại bỏ hoàn toàn mùa vụ tuần đặc thù của từng chuỗi trước khi đưa vào TiDE và `linear_skip`, giúp mô hình tập trung học phần dư (promo, payday, holiday, xu hướng).

## Đánh giá

- Cách chia tập train / validation và khoảng ngày: 4-fold rolling origin validation (`jun14_jun29`, `jul05_jul20`, `jul26_aug10`, `jul31_aug15`).
- Metric validation (ví dụ RMSLE): RMSLE trên thang `log1p`.
- Điểm validation:
  - **`tide_weekday` (thuần `v003`, 2 seeds)**:
    - `jun14_jun29`: `0.38548`
    - `jul05_jul20`: `0.37256`
    - `jul26_aug10`: `0.40118`
    - `jul31_aug15`: **`0.38971`** (giảm mạnh **`-0.01205`** so với `0.40176` của `v002` và **`-0.02289`** so với `v001`)
    - **Mean 4-fold CV**: **`0.38723`**
  - **`pure_tide_blend` (`0.675 * tide_weekday + 0.325 * tide_yearly`, 100% thuần TiDE)**:
    - `jun14_jun29`: **`0.38431`**
    - `jul05_jul20`: **`0.37199`**
    - `jul26_aug10`: `0.39862`
    - `jul31_aug15`: `0.39157`
    - **Mean 4-fold CV**: **`0.38662`**
- Điểm Kaggle public leaderboard (nếu đã nộp):
  - `submission_pure_tide_weekday.csv`: **`0.37671`**
  - `submission_pure_tide_optimized.csv`: **`0.37610`** (tốt nhất trong các bản thuần TiDE, cải thiện `-0.00227` so với `v001` và `-0.00165` so với `v002`).
- Tên file submission (nếu có): `submission_pure_tide_optimized.csv` (và đã xuất chuẩn `predictions/val/val_pred_tide.npy` `(27664,)`, `predictions/test/test_pred_tide.npy` `(28512,)` trên `main` cho thành viên 4 ensemble cùng Chronos và các mô hình khác).

## Cách chạy lại

- Nguồn dữ liệu / Kaggle Input: `store-sales-time-series-forecasting` (`train.csv`, `test.csv`, `stores.csv`, `holidays_events.csv`).
- Thư viện và phiên bản cần thiết: `torch>=2.0`, `numpy`, `pandas`.
- Thiết bị chạy (CPU / GPU): GPU CUDA (RTX 4050 / T4).
- Random seed: `VAL_SEEDS=[42, 123]`, `FINAL_SEEDS=[42, 123, 7, 2024]`.
- Thời gian chạy: ~40 phút trên RTX 4050 Laptop (30W) cho cả 4 fold CV + 4 seeds final.

## Nhận xét và hướng thử tiếp

- Kết quả quan sát được: `weekday_base` tạo bước nhảy lớn nhất ở fold `jul31_aug15` (sát tập test tháng 8 nhất), đưa điểm đơn mô hình thuần TiDE xuống **0.37671** và blend thuần TiDE xuống **0.37610** trên Public LB. Trên 27.664 dòng validation chuẩn của nhóm, `val_pred_tide.npy` đạt **0.39752** (tốt hơn cả CatBoost `0.39772`).
- Ý tưởng tiếp theo: Đưa `predictions/val/val_pred_tide.npy` và `predictions/test/test_pred_tide.npy` cho thành viên thứ 4 để ensemble cùng các mô hình cây (GBDT), GRU và pretrained Chronos.
