# v009 — Darts v3: sửa lịch khuyến mãi ở ngày test và thêm nhóm CatBoost

- Người thực hiện: Nguyễn Phúc Thành
- Ngày lưu (YYYY-MM-DD): 2026-12-08
- URL notebook Kaggle: *(cần bổ sung)*
- Số phiên bản Kaggle: *(cần bổ sung)*
- Tên file notebook trong thư mục này: [darts_v3_promofix.ipynb](darts_v3_promofix.ipynb). Bản lưu là mã nguồn đã chạy, không kèm output của cell; kết quả chạy nằm trong Kaggle Output.
- URL Kaggle Output / kết quả submission (nếu có): *(cần bổ sung link Output)*. Output gồm `submission_rule_promofix.csv`, `submission_chosen_cat2_promofix.csv`, `submission_chosen_promofix.csv`, `submission_baseline_promofix.csv`, `cat2_folds.csv`, `run_v3.json` và `darts_cache_v3.zip`.

## Thay đổi chính

- Mô hình: Các model hồi quy toàn cục của thư viện Darts (`LightGBMModel`, `XGBModel`, `CatBoostModel`), mỗi nhóm hàng một bộ chuỗi gồm 54 cửa hàng. File nộp là trung bình số học của 18 model, sau đó đặt 0 cho các chuỗi không bán gì trong 21 ngày trước mốc dự báo.
- Đặc trưng / tiền xử lý: Doanh số qua `log1p` và chuẩn hóa. Biến quá khứ là `transactions` (lag 16–22 ngày). Biến tương lai là giá dầu, `onpromotion`, biến lịch (ngày, tháng, năm, thứ, ngày và tuần trong năm, chỉ số ngày), ngày làm bù và 7 ngày lễ quốc gia được chọn (động đất, Giáng sinh, Ngày của Mẹ, Quốc tế Lao động, Năm mới, bóng đá, Lễ các Đẳng), cùng trung bình trượt 7 và 28 ngày của giá dầu và khuyến mãi. Biến tĩnh là thành phố, bang, loại cửa hàng và cụm (mã hóa one-hot). Ngày 16/08/2017 cả 54 cửa hàng có `onpromotion` bất thường và một cửa hàng có lịch trống ngày 29/08/2017; hai lịch này được thay bằng trung vị cùng thứ ±1, ±2 tuần **trước khi** dựng biến tương lai. Lịch sử train không có ngày lỗi nên các fold không đổi.
- Tham số đáng chú ý: Tổ hợp `rule` gồm LightGBM và XGBoost với lags 63, 365, 730 trên lịch sử đầy đủ và từ 2015 (12 model), CatBoost lags 63, 365 từ 2015 (nhóm `cat`) và CatBoost lags 182, 730 từ 2015, lags 63, 365 trên lịch sử đầy đủ (nhóm `cat2`). `output_chunk_length=1`, `lags_future_covariates=(14, 1)`, CatBoost 300 cây.
- Khác biệt so với phiên bản trước: Bản Darts v2 `chosen` (bỏ lags 7, thêm nhóm `cat`) đạt 0.37924 public. Bản v3 thêm phần sửa lịch khuyến mãi và nhóm `cat2`. Nhóm `cat2` được nhận theo **quy tắc đặt trước**: tốt hơn ở ít nhất 3/4 fold và giảm RMSLE trung bình ít nhất 0.0003. Kết quả: tốt hơn ở 4/4 fold, trung bình giảm từ 0.38763 xuống 0.38705. Vì vậy `submission_rule_promofix.csv` trùng từng byte với `submission_chosen_cat2_promofix.csv`.

## Đánh giá

- Cách chia tập train / validation và khoảng ngày: Bốn fold 16 ngày, ngày chốt 13/06, 04/07, 25/07 và 30/07/2017 (dự báo từ 14/06, 05/07, 26/07 và 31/07).
- Metric validation (ví dụ RMSLE): RMSLE gộp mọi dòng của fold.
- Điểm validation:

  | Tổ hợp | jun14 | jul05 | jul26 | jul31 | Trung bình |
  |---|---|---|---|---|---|
  | `chosen` (14 model) | 0.38194 | 0.37723 | 0.39081 | 0.40054 | 0.38763 |
  | `chosen_cat2` = `rule` (18 model) | 0.38153 | 0.37685 | 0.38978 | **0.40005** | **0.38705** |

- Điểm Kaggle public leaderboard (nếu đã nộp): `rule` và `chosen_cat2` **0.37281**; `chosen` 0.37318; `baseline` (16 model nền, có lags 7) 0.37375.
- Tên file submission (nếu có): `submission_rule_promofix.csv`. Cặp dự báo dùng cho ensemble: [val_pred_darts_v3.npy](../../../predictions/val/val_pred_darts_v3.npy) (fold 31/07) và [test_pred_darts_v3.npy](../../../predictions/test/test_pred_darts_v3.npy), xuất bằng [export_predictions.py](../../../src/ensemble/export_predictions.py).

## Cách chạy lại

- Nguồn dữ liệu / Kaggle Input: Dữ liệu cuộc thi `store-sales-time-series-forecasting` và bộ cache fold của các lần chạy Darts trước (`darts_cache_jun14`, `darts_cache_jul05`, `darts_cache_jul26`, `darts_cache_jul31`, `darts_cache_final`). Thiếu cache fold thì notebook bỏ qua bước kiểm định nhóm `cat2` và không ghi `submission_rule_promofix.csv`.
- Thư viện và phiên bản cần thiết: `darts==0.40.0` (notebook tự cài), NumPy, pandas, scikit-learn, LightGBM, XGBoost, CatBoost.
- Thiết bị chạy (CPU / GPU): CPU.
- Random seed: `random_state=0` cho mọi model.
- Thời gian chạy: 7,13 giờ trong ngân sách `BUDGET_HOURS = 9.5`. Model lâu nhất: LightGBM 11,2 phút, XGBoost 16,2 phút, CatBoost 20,8 phút.

## Nhận xét và hướng thử tiếp

- Kết quả quan sát được: Sửa lịch khuyến mãi ở ngày test giảm điểm public từ 0.37924 xuống 0.37318 với cùng tổ hợp model, mức cải thiện lớn nhất của dòng Darts. Nhóm `cat2` giảm thêm 0.00037 public.
- Ý tưởng tiếp theo: Kiểm định trên cùng các mốc với neural (05/06, 03/07) để so sánh trực tiếp khi ensemble.
