# Store Sales Time Series Forecasting

Repo làm việc nhóm cho bài toán **Store Sales - Time Series Forecasting** trên Kaggle.

## Cấu trúc thư mục

```text
Store_Sales_Time_Series_Forecasting/
├── notebooks/
│   ├── eda/                     # Notebook khám phá và trực quan hóa dữ liệu
│   ├── experiments/             # Notebook đang thử nghiệm
│   │   └── neural/              # Notebook Neural đã biên tập để chạy và dùng lại
│   └── kaggle/                  # Các mốc lưu theo thư mục vNNN
├── data/
│   ├── raw/                     # Dữ liệu gốc tải từ Kaggle
│   ├── external/                # Dữ liệu bổ sung
│   └── processed/               # Dữ liệu sau xử lý
├── src/                         # Mã Python dùng chung theo nhánh mô hình
│   ├── ensemble/                # Xuất dự báo dùng chung cho ensemble
│   ├── neural/                  # Mã huấn luyện và xuất dự báo Neural
│   └── tide/                    # Mã huấn luyện và xuất dự báo TiDE
├── predictions/                 # Mảng dự báo val/test dùng chung (log1p, theo series_id, date)
├── submissions/                 # File dự đoán để nộp Kaggle
├── reports/
│   ├── figures/                # Biểu đồ cần chia sẻ trong báo cáo
│   └── experiments.csv         # Nhật ký các phiên bản và điểm số
├── templates/
│   └── kaggle_version.md       # Mẫu ghi chú cho mỗi phiên bản
└── docs/
    └── workflow.md             # Quy trình làm việc nhóm và đẩy lên Git
```

## Bắt đầu

1. Đặt dữ liệu Kaggle vào `data/raw/` khi chạy trên máy cá nhân.
2. Lưu notebook khám phá vào `notebooks/eda/`, notebook thử nghiệm vào `notebooks/experiments/`.
3. Sau mỗi bản **Save Version** cần lưu trên Kaggle, tải notebook `.ipynb` về `notebooks/kaggle/vNNN/`.
4. Sao chép `templates/kaggle_version.md` thành `README.md` trong thư mục phiên bản đó và điền thông tin.
5. Cập nhật `reports/experiments.csv`, commit và push lên Git.

Thư mục `vNNN` dùng số thứ tự lưu của nhóm. Ghi số phiên bản Kaggle thực tế trong README của mốc khi có thông tin. Lưu lần chạy mới trong thư mục tiếp theo để có thể đối chiếu với các mốc cũ.

## Notebook LightGBM + XGBoost

Hai lần thử được lưu theo thời gian chạy trong metadata, giữ nguyên nội dung và output:

| Mốc lưu | Notebook gốc | Thay đổi | RMSLE kiểm tra nhanh | Kaggle public |
| --- | --- | --- | --- | --- |
| [v007](notebooks/kaggle/v007/README.md) | `lgbm-xgboost (1).ipynb` | Bản cơ sở, chạy ngày 2026-12-03 | 0.18984 | Chưa cung cấp |
| [v008](notebooks/kaggle/v008/README.md) | `lgbm-xgboost.ipynb` | Thêm ngày lễ địa phương / vùng, chạy ngày 2026-12-05 | 0.18804 | **0.37915** |

Các điểm trong bảng là validation LightGBM lag 7 cho nhóm hàng GROCERY I trong output đã lưu. Điểm Kaggle public leaderboard của mô hình LightGBM + XGBoost: **0.37915**, do Nguyễn Phúc Thành cung cấp. Xem ghi chú từng mốc và [nhật ký thực nghiệm](reports/experiments.csv).

## Notebook Neural

Nguyễn Mạnh Kiên phụ trách các mốc Neural. Ba notebook Neural trong `notebooks/kaggle/` đã được Việt hóa phần diễn giải và chú thích mã.

| Mốc lưu | Notebook thực nghiệm | Dự báo đã đối chiếu điểm public |
| --- | --- | --- |
| [v004 — Hurdle theo mùa](notebooks/kaggle/v004/README.md) | [seasonal_hurdle.ipynb](notebooks/experiments/neural/seasonal_hurdle.ipynb) | Blend20 (0.36897) |
| [v005 — Hurdle nhóm hàng bán thưa](notebooks/kaggle/v005/README.md) | [sparse_hurdle.ipynb](notebooks/experiments/neural/sparse_hurdle.ipynb) | DualResidual (0.36842), Blend35 (0.36826) |
| [v006 — Mạng thời gian đa thang](notebooks/kaggle/v006/README.md) | [multiscale_temporal.ipynb](notebooks/experiments/neural/multiscale_temporal.ipynb) | FrozenFamily (0.36765) |

Mỗi mốc có ghi chú về dữ liệu, cache tham chiếu, điểm kiểm định và cặp dự báo test/OOF. Xem tất cả điểm trong [nhật ký thực nghiệm](reports/experiments.csv).

Để chạy trên máy, đặt các CSV của cuộc thi trong `data/raw/` và mở notebook thực nghiệm trong bảng. Notebook tự tìm ba cache tham chiếu Neural được lưu trong [data/external/](data/external/). Khi chạy notebook lưu trữ trên Kaggle, thêm file NPZ tương ứng làm Input.

## Darts, TiDE 10 giờ và Ensemble

| Mốc lưu | Người thực hiện | Nội dung | Kiểm định fold 31/07 | Kaggle public |
| --- | --- | --- | --- | --- |
| [v009 — Darts v3](notebooks/kaggle/v009/README.md) | Nguyễn Phúc Thành | 18 model LightGBM/XGBoost/CatBoost, sửa lịch khuyến mãi ngày test | 0.40005 | 0.37281 |
| [v010 — TiDE 10 giờ](notebooks/kaggle/v010/README.md) | Doãn Duy Lợi | Cấu hình E, 30 seed, sửa lịch khuyến mãi ngày test | 0.40383 (1 seed) | 0.37217 |
| [v011 — Ensemble](notebooks/kaggle/v011/README.md) | An Đức Minh Trí | V10 + TiDE 10 giờ + Darts v3, trọng số chọn trên fold 31/07 | 0.38432 | Chưa nộp |

Mỗi mô hình nền có cặp mảng `predictions/val/val_pred_<tên>.npy` (fold 31/07–15/08/2017) và `predictions/test/test_pred_<tên>.npy`, với `<tên>` là `neural_v10`, `tide10h` hoặc `darts_v3`. Notebook v011 chỉ đọc các mảng này cùng `train.csv`, `test.csv` trong `data/raw/`, nên chạy lại ensemble không cần huấn luyện lại mô hình. Script [export_predictions.py](src/ensemble/export_predictions.py) tạo lại các mảng từ output Kaggle của từng mốc.

Đặt CSV nộp Kaggle trong `submissions/`. Git bỏ qua các CSV nộp bài và các file bổ sung khác trong `data/external/`. Lưu notebook và ghi chú phiên bản vào Git theo quy trình thủ công.

Xem chi tiết tại [quy trình làm việc](docs/workflow.md).
