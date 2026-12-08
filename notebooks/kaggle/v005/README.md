# v005 — Neural Hurdle cho nhóm hàng bán thưa

- Người thực hiện: Nguyễn Mạnh Kiên
- Ngày lưu (YYYY-MM-DD): 2026-12-07
- URL notebook Kaggle: [Store Sales V5PN — Sparse-demand Hurdle + Direct Head](https://www.kaggle.com/code/kiennguyen1403/store-sales-v5pn-sparse-demand-hurdle-direct-he) (riêng tư).
- Số phiên bản Kaggle: **Version 2**, chạy bằng **Save & Run All** ngày 04/12/2026.
- Tên file notebook trong thư mục này: [sparse_hurdle_kaggle.ipynb](sparse_hurdle_kaggle.ipynb)
- URL Kaggle Output / kết quả submission (nếu có): `dual_residual_submission.csv` đạt **0.36842** và `blend35_submission.csv` đạt **0.36826** public RMSLE. [Output của Version 2](https://www.kaggle.com/code/kiennguyen1403/store-sales-v5pn-sparse-demand-hurdle-direct-he/output?scriptVersionId=377961992).

## Thay đổi chính

- Mô hình: Hai mạng Hurdle Balanced và Sparse kết hợp dự báo trực tiếp với xác suất có bán và mức bán khi phát sinh giao dịch.
- Đặc trưng / tiền xử lý: Mạng Sparse tăng trọng số huấn luyện cho các nhóm hàng có nhiều ngày bán bằng 0 hoặc có doanh số biến động mạnh. Dùng tỷ lệ có bán theo cùng thứ, mức bán dương gần đây và thông tin cùng kỳ năm trước.
- Tham số đáng chú ý: 4.800 bước trên 90.000 mẫu và batch 96 cho mỗi mạng. DualResidual trộn 80% Blend20, 10% dự báo hiệu chỉnh đã lưu và 10% trung bình Balanced/Sparse. Blend35 trộn 65% Blend20 và 35% trung bình Balanced/Sparse. Hai công thức dùng thang `log1p`.
- Khác biệt so với phiên bản trước: Thay cặp mạng cùng kỳ/gần đây bằng cặp Balanced/Sparse và giữ [Blend20 của mốc trước](../v004/README.md) làm tham chiếu.

## Đánh giá

- Cách chia tập train / validation và khoảng ngày: Ba cửa sổ 16 ngày bắt đầu ngày 05/06, 03/07 và 31/07/2017, cùng các mốc với Blend20.
- Metric validation (ví dụ RMSLE): RMSLE gộp các dòng OOF.
- Điểm validation: DualResidual đạt **0.37408194** gộp và **0.38133729** ở fold cuối. Blend35 đạt **0.37473336** gộp và **0.38334444** ở fold cuối.
- Điểm Kaggle public leaderboard (nếu đã nộp): **0.36842** cho DualResidual và **0.36826** cho Blend35.
- Tên file submission (nếu có): `dual_residual_submission.csv` và `blend35_submission.csv`, đi cùng hai cột `dual_residual` và `blend35` trong `neural_oof_predictions.csv`. Trung bình Balanced/Sparse có file `average_submission.csv` và cột OOF `average`.

## Cách chạy lại

- Nguồn dữ liệu / Kaggle Input: Dữ liệu cuộc thi `store-sales-time-series-forecasting` và [cache tham chiếu](../../../data/external/pure_neural_v5_cache.npz). Khi dùng [notebook thực nghiệm tiếng Việt](../../experiments/neural/sparse_hurdle.ipynb), đặt CSV cuộc thi trong `data/raw/`. Trên Kaggle, thêm dữ liệu cuộc thi và file NPZ làm Input.
- Thư viện và phiên bản cần thiết: Python 3, NumPy, pandas, PyTorch và SciPy cho notebook Kaggle.
- Thiết bị chạy (CPU / GPU): CPU, hai luồng theo cấu hình notebook.
- Random seed: 1411 cho Balanced và 1892 cho Sparse.
- Thời gian chạy: **21 phút 13 giây** cho lần chạy `FULL` trên Kaggle ở Version 2. Notebook thực nghiệm đã chạy `SMOKE` với cache gốc.

## Nhận xét và hướng thử tiếp

- Kết quả quan sát được: DualResidual cải thiện cả validation và public so với Blend20. Blend35 có điểm public tốt hơn DualResidual nhưng RMSLE gộp và fold cuối cao hơn.
- Ý tưởng tiếp theo: Thử DualResidual trước khi ghép với TiDE và Darts. Giữ dự báo `average` để đo riêng đóng góp của cặp Balanced/Sparse.
