# v002 — Pure TiDE + Yearly Seasonality Lags

- Người thực hiện: Doãn Duy Lợi
- Ngày lưu (YYYY-MM-DD): 2026-12-03
- URL notebook Kaggle: (Chạy trên Google Colab GPU T4)
- Số phiên bản Kaggle: v002
- Tên file notebook trong thư mục này: `tide_v2_yearly.ipynb`
- URL Kaggle Output / kết quả submission (nếu có): `submission_v2_selected.csv` (Public LB: `0.37775`)

## Thay đổi chính

- Mô hình: Giữ nguyên kiến trúc **Pure TiDE** (`L=112, H=16, hidden=256, r=4, p=16, dropout=0.2`).
- Đặc trưng / tiền xử lý:
  - Bổ sung **8 covariates mùa vụ hàng năm** (`21 -> 29` covariates): `Y[t-364] - level`, `Y[t-365] - level`, `Y[t-728] - level`, `annual_smooth[t-364] - level` (trung bình trượt 15 ngày quanh cùng kỳ năm trước) kèm 4 cờ hợp lệ (`ok` mask).
  - Kiểm tra chặt chẽ không rò rỉ dữ liệu (`raw_t + 7 <= origin`).
- Tham số đáng chú ý: `steps=12000`, `batch=1024`, `lr=1e-3`, blend chọn trọng số trên validation giữa `tide_base` và `tide_yearly`.
- Khác biệt so với phiên bản trước (`v001`): Thêm thông tin cùng kỳ 1–2 năm trước để giải quyết trực tiếp bài toán đột biến mùa vụ tháng 8 (đặc biệt là `SCHOOL AND OFFICE SUPPLIES` và `LADIESWEAR`).

## Đánh giá

- Cách chia tập train / validation và khoảng ngày: 4-fold rolling origin validation (`jun14_jun29`, `jul05_jul20`, `jul26_aug10`, `jul31_aug15`).
- Metric validation (ví dụ RMSLE): RMSLE trên thang `log1p`.
- Điểm validation (`tide_yearly`, 3 seeds):
  - `jun14_jun29`: `0.38473` (cải thiện `-0.00238` so với `v001`)
  - `jul05_jul20`: `0.37319`
  - `jul26_aug10`: **`0.39690`** (cải thiện mạnh **`-0.02458`** so với `0.42148` của `v001`)
  - `jul31_aug15`: **`0.40176`** (cải thiện **`-0.01084`** so với `0.41260` của `v001`)
  - **Mean 4-fold CV**: **`0.38915`** (giảm **`-0.00916`** so với `0.39831` của `v001`)
- Điểm Kaggle public leaderboard (nếu đã nộp): **`0.37775`** (`submission_v2_selected.csv`, cải thiện từ `0.37837`)
- Tên file submission (nếu có): `submission_v2_selected.csv`

## Cách chạy lại

- Nguồn dữ liệu / Kaggle Input: `store-sales-time-series-forecasting` (`train.csv`, `test.csv`, `stores.csv`, `holidays_events.csv`).
- Thư viện và phiên bản cần thiết: `torch`, `numpy`, `pandas`.
- Thiết bị chạy (CPU / GPU): GPU (Colab T4 / RTX 4050).
- Random seed: `[42, 123, 456]`.
- Thời gian chạy: ~20 phút cho 4 fold + final.

## Nhận xét và hướng thử tiếp

- Kết quả quan sát được: Việc thêm lag cùng kỳ năm trước giúp kéo lỗi của `SCHOOL AND OFFICE SUPPLIES` giảm mạnh (từ `1.098` xuống `0.764` ở `jul26_aug10`), nhờ đó 4-fold CV giảm gần `0.01` điểm. Tuy nhiên, chuẩn hóa hiện tại mới chỉ trừ `level` vô hướng (trung bình 28 ngày), khiến biên độ mùa vụ theo thứ trong tuần (cuối tuần vs ngày thường) của từng `(store, family)` vẫn còn lẫn trong `past_y` và `y`, làm `linear_skip` dùng chung bị hạn chế.
- Ý tưởng tiếp theo: Chuyển sang **Weekday-Aligned Residual Baseline** (ước lượng và trừ riêng độ lệch theo thứ cho từng chuỗi có shrinkage) + thống kê đa khung thời gian trong `v003`.
