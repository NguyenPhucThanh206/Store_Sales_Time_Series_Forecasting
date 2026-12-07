# v007 — LightGBM + XGBoost cơ sở

- Người thực hiện: Nguyen Phuc Thanh.
- Ngày lưu vào repo: 2026-12-07.
- Lần chạy Kaggle kết thúc (UTC, theo metadata): 2026-12-03T07:44:27.676185+00:00.
- URL notebook Kaggle / số phiên bản Kaggle: chưa được cung cấp.
- Notebook gốc: [lgbm-xgboost (1).ipynb](<lgbm-xgboost (1).ipynb>), giữ nguyên nội dung và output.

## Thay đổi chính

- Ensemble LightGBM và XGBoost qua Darts, trộn hai loại mô hình theo tỷ lệ 50/50.
- Mỗi loại mô hình dùng các lag 63, 7, 365, 730; trộn dự báo từ toàn bộ lịch sử và dữ liệu từ 2015.
- Tiền xử lý: nội suy dữ liệu thiếu, log1p doanh số, scaler; đặc trưng lịch, dầu, khuyến mãi, giao dịch và ngày lễ quốc gia.
- Chưa thêm `local_holiday` và `regional_holiday` như v008.

## Đánh giá

- Kiểm tra nhanh với LightGBM, lag 7, chỉ nhóm hàng GROCERY I, dữ liệu huấn luyện từ 2015-01-01.
- Validation: 16 ngày cuối tập train, 2017-07-31 đến 2017-08-15.
- RMSLE trong output đã lưu: **0.18984**. Đây là kết quả kiểm tra nhanh, chưa phải điểm của ensemble đầy đủ trên tất cả nhóm hàng.
- Điểm Kaggle public leaderboard: chưa được cung cấp.
- File được sinh khi chạy: `lgbm_pred.csv`, `xgb_pred.csv`, `submission.csv`.

## Cách chạy lại

- Môi trường Kaggle CPU, Python 3.13.18; random seed 0.
- Dữ liệu: Store Sales - Time Series Forecasting tại `/kaggle/input/competitions/store-sales-time-series-forecasting`.
- Notebook cài `darts`; sử dụng LightGBM, XGBoost, NumPy, pandas, scikit-learn, matplotlib, seaborn và tqdm. Phiên bản thư viện không được cố định trong notebook.
- Thời gian lần chạy đã lưu theo metadata: 126.3 phút.
- Khi lưu vào repo chỉ kiểm tra cấu trúc notebook và tính toàn vẹn file; không chạy lại quá trình huấn luyện.
