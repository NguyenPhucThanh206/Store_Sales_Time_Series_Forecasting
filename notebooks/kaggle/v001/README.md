# v001 — Pure TiDE Baseline (Multivariate Dense Encoder)

- Người thực hiện: Doãn Duy Lợi
- Ngày lưu (YYYY-MM-DD): 2026-12-03
- URL notebook Kaggle: (Chạy trên Google Colab GPU T4)
- Số phiên bản Kaggle: v001
- Tên file notebook trong thư mục này: `tide_v1_baseline.ipynb`
- URL Kaggle Output / kết quả submission (nếu có): `submission_tide.csv` (Public LB: `0.37837`)

## Thay đổi chính

- Mô hình: Kiến trúc **TiDE** (Time-series Dense Encoder, Das et al., 2023) thuần PyTorch với Feature Projection (`r=4`), Dense Encoder/Decoder (`hidden=256`, 2 ResBlocks), Temporal Decoder (`p=16`) và `linear_skip (L -> H)`.
- Đặc trưng / tiền xử lý:
  - Biến đổi mục tiêu `Y = log1p(sales)` để tối ưu trực tiếp RMSLE bằng MSE loss.
  - Chuẩn hóa từng cửa sổ bằng cách trừ `level` (trung bình 28 ngày gần nhất) để đưa mọi chuỗi về cùng thang đo quanh 0.
  - Che ngày đóng cửa (`sum(sales) == 0` theo cửa hàng -> `NaN`) và che giai đoạn động đất Ecuador (`2016-04-16` đến `2016-05-31`) khỏi hàm loss.
  - Covariates (21 chiều): `dow` one-hot (7), `is_payday`, `since_payday/16`, `day/31`, `sin/cos(dayofyear)`, `promo`, `promo_fam`, `promo_store`, `rel_promo_28`, và 5 kênh ngày lễ (`National, Regional, Local, Work Day, Event`).
  - Static embeddings (6 đặc trưng): `store, family, city, state, store_type, cluster`.
  - Hậu xử lý: `zero_rule(n=365)` (gán 0 cho các chuỗi không bán được đơn vị nào trong 365 ngày gần nhất).
- Tham số đáng chú ý: `L=112`, `H=16`, `steps=12000`, `batch=1024`, `lr=1e-3` (CosineAnnealingLR), `dropout=0.2`, `weight_decay=1e-4`, `train_start=2015-01-01`.
- Khác biệt so với phiên bản trước: Phiên bản nền tảng đầu tiên cho nhánh thuần TiDE.

## Đánh giá

- Cách chia tập train / validation và khoảng ngày: 4-fold rolling origin validation (`jun14_jun29`, `jul05_jul20`, `jul26_aug10`, `jul31_aug15`, mỗi fold 16 ngày).
- Metric validation (ví dụ RMSLE): RMSLE trên thang `log1p`.
- Điểm validation:
  - `jun14_jun29`: `0.38711`
  - `jul05_jul20`: `0.37204`
  - `jul26_aug10`: `0.42148`
  - `jul31_aug15`: `0.41260`
  - **Mean 4-fold CV**: **`0.39831`**
- Điểm Kaggle public leaderboard (nếu đã nộp): **`0.37837`**
- Tên file submission (nếu có): `submission_tide.csv`

## Cách chạy lại

- Nguồn dữ liệu / Kaggle Input: `store-sales-time-series-forecasting` (`train.csv`, `test.csv`, `stores.csv`, `holidays_events.csv`).
- Thư viện và phiên bản cần thiết: `torch`, `numpy`, `pandas`.
- Thiết bị chạy (CPU / GPU): GPU (Colab T4 / RTX 4050).
- Random seed: `[42, 123, 456]` (multi-seed ensemble).
- Thời gian chạy: ~15–20 phút cho 4 fold + final.

## Nhận xét và hướng thử tiếp

- Kết quả quan sát được: Mô hình học tốt ở tháng 6 và đầu tháng 7 (`0.372–0.387`), nhưng **lỗi tăng vọt ở cuối tháng 7 và tháng 8** (`jul26_aug10: 0.4215`, `jul31_aug15: 0.4126`). Phân tích lỗi theo `family` cho thấy riêng nhóm **`SCHOOL AND OFFICE SUPPLIES`** có RMSLE lên tới **`1.098`** (vì tại Ecuador, mùa tựu trường vùng Sierra/Amazonia bắt đầu vào tháng 9, khiến nhu cầu đồ dùng học tập tăng đột biến cuối tháng 7–8 hàng năm, trong khi cửa sổ `L=112` ngày không nhìn tới được năm trước).
- Ý tưởng tiếp theo: Bổ sung các đặc trưng mùa vụ cùng kỳ năm trước (`lag 364, 365, 728` và `annual_smooth` ở `lag 364`) trong phiên bản `v002`.
