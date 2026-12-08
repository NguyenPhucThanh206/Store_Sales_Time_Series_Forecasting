# v011 — Ensemble V10 + TiDE 10 giờ + Darts v3, trọng số chọn trên validation

- Người thực hiện: An Đức Minh Trí
- Ngày lưu (YYYY-MM-DD): 2026-12-08
- URL notebook Kaggle: Không chạy trên Kaggle. Notebook chạy cục bộ từ các mảng dự báo trong `predictions/`.
- Số phiên bản Kaggle: Không áp dụng.
- Tên file notebook trong thư mục này: [ensemble_v10_tide_darts.ipynb](ensemble_v10_tide_darts.ipynb) (đã chạy, có output).
- URL Kaggle Output / kết quả submission (nếu có): Notebook ghi `submissions/v011_ensemble_submission.csv` (không đưa lên Git).

## Thay đổi chính

- Mô hình: Trung bình có trọng số trên thang `log1p` của ba mô hình nền, mỗi họ mô hình một đại diện:

  | Thành phần | Mốc | Public LB riêng |
  |---|---|---|
  | Neural V10 FrozenFamily | [v006](../v006/README.md) | 0.36765 |
  | TiDE 10 giờ, cấu hình E | [v010](../v010/README.md) | 0.37217 |
  | Darts v3 `rule_promofix` | [v009](../v009/README.md) | 0.37281 |

  `sales = clip(expm1(w_neural · p_neural + w_tide · p_tide + w_darts · p_darts), 0)`, với `p` là dự báo `log1p`. Trộn trên thang `log1p` vì RMSLE chính là RMSE trên thang này.
- Đặc trưng / tiền xử lý: Không có. Notebook chỉ đọc các mảng `predictions/{val,test}/*_pred_{neural_v10,tide10h,darts_v3}.npy`.
- Tham số đáng chú ý: Trọng số không âm, tổng bằng 1, tìm trên lưới bước 0.01 để tối thiểu RMSLE fold kiểm định. Trọng số chọn: **neural_v10 0.75, tide10h 0.00, darts_v3 0.25**.
- Khác biệt so với phiên bản trước: Mốc ensemble đầu tiên của nhóm. Điểm public leaderboard **không** dùng để chọn phiên bản trộn hay trọng số.

## Đánh giá

- Cách chia tập train / validation và khoảng ngày: Fold 31/07–15/08/2017, là mốc chung duy nhất của ba mô hình (neural kiểm định ở 05/06, 03/07, 31/07; TiDE ở 05/07, 31/07; Darts ở 14/06, 05/07, 26/07, 31/07). Tính trên 27.664 dòng, bỏ 53 chuỗi không có doanh số nào trong train.
- Metric validation (ví dụ RMSLE): RMSLE trên thang `log1p`.
- Điểm validation:

  | Dự báo | RMSLE fold 31/07 (27.664 dòng) |
  |---|---|
  | neural_v10 | 0.39189 |
  | tide10h (1 seed) | 0.40997 |
  | darts_v3 | 0.40613 |
  | **Ensemble 0.75 / 0 / 0.25** | **0.39017** |

  Trên toàn bộ 28.512 dòng của fold (53 chuỗi bỏ ra đều dự báo 0, không có sai số), các số tương ứng là 0.38602, 0.40383, 0.40005 và 0.38432, cùng cách tính với README của từng mô hình.

  Tương quan phần dư trên fold: neural–TiDE 0.949, neural–Darts 0.932, TiDE–Darts 0.919.

  Độ nhạy khi cố định trọng số TiDE: 0.05 → 0.39025; 0.10 → 0.39044; 0.15 → 0.39072; 0.20 → 0.39110.
- Điểm Kaggle public leaderboard (nếu đã nộp): *(chưa nộp)*
- Tên file submission (nếu có): `v011_ensemble_submission.csv`

## Cách chạy lại

- Nguồn dữ liệu / Kaggle Input: `train.csv` và `test.csv` của cuộc thi trong `data/raw/` (hoặc đặt biến môi trường `STORE_SALES_DATA_DIR`). Các mảng dự báo đã có trong `predictions/`. Muốn tạo lại các mảng từ output Kaggle, chạy [export_predictions.py](../../../src/ensemble/export_predictions.py) với:
  - V10: `pure_neural_best_036765_oof.csv` và `pure_neural_best_036765_submission.csv` (Output của v006);
  - TiDE: `tide10h/seeds/tide_E_jul31_aug15_seed42.npy` và `tide10h/tide_E.csv` (Output của v010);
  - Darts: `submission_rule_promofix.csv` (Output của v009), cache fold `jul31` của 12 model LightGBM/XGBoost và 2 CatBoost nhóm `cat` (bộ cache fold dùng làm Input của v009), cùng 4 CatBoost nhóm `cat2` (thư mục `cache/` trong Output của v009).
- Thư viện và phiên bản cần thiết: NumPy, pandas.
- Thiết bị chạy (CPU / GPU): CPU.
- Random seed: Không có bước ngẫu nhiên.
- Thời gian chạy: Dưới 1 phút.

## Nhận xét và hướng thử tiếp

- Kết quả quan sát được: Darts sai khác nhiều nhất so với neural nên nhận 25% trọng số dù kém hơn khi đứng riêng. TiDE nhận trọng số 0: mảng val của TiDE chỉ có 1 seed trong khi file nộp là trung bình 30 seed, và TiDE yếu ở fold này. V10 tốt nhất trên public nhưng ở fold 31/07 kém hơn V5 DualResidual (0.38134 so với 0.38602 trên 28.512 dòng); validation và public không luôn đồng thuận.
- Ý tưởng tiếp theo: Chạy lại TiDE cấu hình E ở fold 31/07 với 5–10 seed rồi chọn lại trọng số. Bổ sung mốc kiểm định chung thứ hai cho cả ba mô hình để trọng số bớt phụ thuộc vào một fold.
