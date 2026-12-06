# Quy trình làm việc nhóm

## 1. Làm thử nghiệm

- Mỗi thành viên tạo nhánh riêng, ví dụ `experiment/ten-thanh-vien-baseline`.
- Notebook phân tích dữ liệu nằm trong `notebooks/eda/`.
- Notebook thử mô hình hoặc đặc trưng nằm trong `notebooks/experiments/`.
- Đặt tên dễ hiểu, ví dụ `nguyen_baseline_linear.ipynb`.
- Hạn chế nhiều người sửa cùng một notebook trong cùng thời điểm để tránh xung đột khi gộp nhánh.

## 2. Lưu bản đã chạy trên Kaggle

1. Trên Kaggle, dùng **Save Version** và chờ lần chạy hoàn tất nếu chọn chạy lại notebook.
2. Tải notebook `.ipynb` của đúng phiên bản cần lưu.
3. Chọn số thư mục tiếp theo trong repo: `v001`, `v002`, `v003`… Nhóm thống nhất số trước khi gộp nhánh để tránh trùng.
4. Đặt notebook vào `notebooks/kaggle/vNNN/`, ví dụ `notebooks/kaggle/v001/baseline.ipynb`.
5. Sao chép `templates/kaggle_version.md` thành `notebooks/kaggle/vNNN/README.md` rồi điền tác giả, URL Kaggle, số phiên bản Kaggle, thay đổi và kết quả.
6. Thêm một dòng vào `reports/experiments.csv`. Chỉ ghi điểm khi đã có kết quả; để trống nếu chưa có.
7. File `submission.csv` tải về đặt trong `submissions/`, ví dụ `v001_submission.csv`. Thư mục này không đưa nội dung lên Git; lưu link Kaggle Output trong ghi chú phiên bản để nhóm tìm lại.

Giữ nguyên notebook đã xuất để đối chiếu với Kaggle. Nếu sửa và chạy lại, lưu thành phiên bản mới. Tránh lưu credential hoặc dữ liệu nhạy cảm trong nội dung hay output của notebook.

## 3. Commit và push

Nếu thư mục chưa là Git repo, người khởi tạo chạy một lần tại thư mục gốc:

```powershell
git init
git add .
git commit -m "chore: initialize forecasting repository structure"
git branch -M main
git remote add origin https://github.com/TEN_NHOM/Store_Sales_Time_Series_Forecasting.git
git push -u origin main
```

Thay `TEN_NHOM` bằng tài khoản hoặc tổ chức thực tế và tạo repo GitHub cùng tên trước khi push. Nếu đã có Git repo hoặc remote, bỏ qua các bước khởi tạo tương ứng.

Với mỗi lần thử nghiệm mới, bắt đầu từ `main` đã cập nhật:

```powershell
git switch main
git pull --ff-only
git switch -c experiment/ten-thanh-vien-baseline
```

Sau khi lưu notebook và cập nhật ghi chú, ví dụ cho bản `v001`:

```powershell
git status
git add notebooks/ reports/experiments.csv
git diff --cached --stat
git commit -m "feat: add Kaggle v001 baseline"
git push -u origin experiment/ten-thanh-vien-baseline
```

Tạo Pull Request vào `main` để cả nhóm xem thay đổi trước khi gộp. Với bản tiếp theo, dùng tên nhánh và số phiên bản tương ứng. Nếu thay đổi thêm tài liệu hay mã dùng chung, thêm đúng các file đó vào commit.
