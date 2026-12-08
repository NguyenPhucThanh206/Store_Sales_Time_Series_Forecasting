# v004 — Neural Hurdle theo mùa và xu hướng gần đây

- Người thực hiện: Nguyễn Mạnh Kiên
- Ngày lưu (YYYY-MM-DD): 2026-12-07
- URL notebook Kaggle: [Store Sales — V4 Pure Neural: Seasonal Hurdle](https://www.kaggle.com/code/kiennguyen1403/store-sales-v4-pure-neural-seasonal-hurdle) (riêng tư).
- Số phiên bản Kaggle: **Version 1**.
- Tên file notebook trong thư mục này: [seasonal_hurdle_kaggle.ipynb](seasonal_hurdle_kaggle.ipynb)
- URL Kaggle Output / kết quả submission (nếu có): `blend20_submission.csv` đạt **0.36897** public RMSLE theo ảnh kết quả nộp Kaggle. [Output trên Kaggle](https://www.kaggle.com/code/kiennguyen1403/store-sales-v4-pure-neural-seasonal-hurdle/output).

## Thay đổi chính

- Mô hình: Hai mạng Hurdle dự báo khả năng có bán và mức bán khi phát sinh giao dịch. Một mạng ưu tiên dữ liệu cùng kỳ và một mạng ưu tiên dữ liệu gần đây.
- Đặc trưng / tiền xử lý: Dùng mức khuyến mãi, lịch sử cùng thứ và biến động cùng kỳ năm trước. Nhân dự báo với xác suất cửa hàng mở.
- Tham số đáng chú ý: Kỳ dự báo 16 ngày, 3.600 bước trên 65.000 mẫu và batch 96 cho mỗi mạng. Blend20 dùng 80% dự báo tham chiếu và 20% trung bình hai mạng trên thang `log1p`.
- Khác biệt so với phiên bản trước: Blend20 cải thiện so với Neural Joint10, từ 0.36946 xuống 0.36897 trên public leaderboard.

## Đánh giá

- Cách chia tập train / validation và khoảng ngày: Ba cửa sổ 16 ngày bắt đầu ngày 05/06, 03/07 và 31/07/2017. Mỗi fold chỉ huấn luyện với dữ liệu trước cửa sổ dự báo.
- Metric validation (ví dụ RMSLE): RMSLE gộp các dòng OOF.
- Điểm validation: Blend20 đạt **0.37432339** trên ba fold và **0.38174864** ở fold cuối. Mốc Joint10 đạt 0.37438720 trên ba fold.
- Điểm Kaggle public leaderboard (nếu đã nộp): **0.36897**.
- Tên file submission (nếu có): `blend20_submission.csv`. Cột OOF tương ứng là `blend20` trong `neural_oof_predictions.csv`.

## Cách chạy lại

- Nguồn dữ liệu / Kaggle Input: Dữ liệu cuộc thi `store-sales-time-series-forecasting` và [cache tham chiếu](../../../data/external/pure_neural_v4_cache.npz). Khi dùng [notebook thực nghiệm tiếng Việt](../../experiments/neural/seasonal_hurdle.ipynb), đặt CSV cuộc thi trong `data/raw/`. Trên Kaggle, thêm dữ liệu cuộc thi và file NPZ làm Input.
- Thư viện và phiên bản cần thiết: Python 3, NumPy, pandas, PyTorch và SciPy cho notebook Kaggle.
- Thiết bị chạy (CPU / GPU): CPU, hai luồng theo cấu hình notebook.
- Random seed: 411 cho mạng cùng kỳ và 892 cho mạng gần đây.
- Thời gian chạy: **10 phút 57 giây** cho lần chạy `FULL` trên Kaggle ở Version 1. Notebook thực nghiệm đã chạy `SMOKE` với cache gốc.

## Nhận xét và hướng thử tiếp

- Kết quả quan sát được: Blend20 cải thiện nhẹ cả RMSLE OOF và điểm public. Đây là dự báo tham chiếu dùng cho [mạng Hurdle nhóm hàng bán thưa](../v005/README.md).
- Ý tưởng tiếp theo: Dùng Blend20 làm mốc đối chứng khi ghép TiDE và mô hình cây, trên cùng các khóa ngày, cửa hàng và nhóm hàng.
