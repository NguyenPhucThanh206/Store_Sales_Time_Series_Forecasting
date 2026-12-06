# Store Sales Time Series Forecasting

Repo làm việc nhóm cho bài toán **Store Sales - Time Series Forecasting** trên Kaggle.

## Cấu trúc thư mục

```text
Store_Sales_Time_Series_Forecasting/
├── notebooks/
│   ├── eda/                     # Notebook khám phá và trực quan hóa dữ liệu
│   ├── experiments/             # Notebook đang thử nghiệm
│   └── kaggle/
│       └── v001/                # Bản đầu tiên xuất từ Kaggle
├── data/
│   ├── raw/                     # Dữ liệu gốc tải từ Kaggle
│   ├── external/                # Dữ liệu bổ sung
│   └── processed/               # Dữ liệu sau xử lý
├── src/                         # Hàm Python dùng chung khi cần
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

`notebooks/kaggle/v001/` là thư mục chờ bản xuất đầu tiên. Repo chưa có notebook hoặc kết quả thực tế từ Kaggle. Tạo tiếp `v002/`, `v003/` khi có bản mới; không ghi đè bản đã lưu. `vNNN` là số thứ tự lưu của nhóm; ghi số phiên bản Kaggle thực tế trong README để đối chiếu.

Dữ liệu, mô hình và file submission được `.gitignore` loại khỏi Git. Notebook và ghi chú phiên bản vẫn được theo dõi. Đây là quy trình lưu thủ công; chưa có đồng bộ tự động với Kaggle.

Xem chi tiết tại [quy trình làm việc](docs/workflow.md).
