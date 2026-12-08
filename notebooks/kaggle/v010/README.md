# v010 — TiDE 10 giờ: sửa lịch khuyến mãi, 5 cấu hình, 30 seed

- Người thực hiện: Doãn Duy Lợi
- Ngày lưu (YYYY-MM-DD): 2026-12-08
- URL notebook Kaggle: *(cần bổ sung)*
- Số phiên bản Kaggle: *(cần bổ sung)*
- Tên file notebook trong thư mục này: [store_sales_tide_10h.ipynb](store_sales_tide_10h.ipynb). Bản lưu là mã nguồn đã chạy, không kèm output của cell; kết quả chạy nằm trong Kaggle Output.
- URL Kaggle Output / kết quả submission (nếu có): *(cần bổ sung link Output)*. Output gồm `tide_A.csv` … `tide_E.csv`, `tide_all_equal.csv`, `training_log.csv`, `run_config.json`, `seeds_used.json` và dự báo từng mạng trong `seeds/`.

## Thay đổi chính

- Mô hình: TiDE viết bằng PyTorch. Bộ mã hóa và giải mã là các khối MLP có kết nối tắt; embedding cho cửa hàng, nhóm hàng, thành phố, bang, loại cửa hàng và cụm; nhánh tuyến tính nối thẳng từ chuỗi quá khứ. File nộp của mỗi cấu hình là trung bình 30 seed trên thang `log1p`, sau đó đặt 0 cho chuỗi không bán gì trong 365 ngày trước mốc dự báo.
- Đặc trưng / tiền xử lý: Doanh số `log1p`, train từ 2015-01-01, ngày cửa hàng đóng cửa coi là thiếu, che giai đoạn động đất 16/04–31/05/2016. Biến lịch (thứ, ngày, tháng, ngày lương, mùa trong năm), ngày lễ quốc gia/vùng/địa phương, ngày làm bù, sự kiện và khuyến mãi theo chuỗi, theo nhóm hàng, theo cửa hàng. Lịch khuyến mãi lỗi ngày 16/08/2017 (cả 54 cửa hàng) và 29/08/2017 (một cửa hàng) được thay bằng trung vị cùng thứ ±1, ±2 tuần, cùng quy tắc với Darts v3.
- Tham số đáng chú ý: batch 1024, tạo batch trên GPU (có bước tự kiểm tra so với batch trên CPU). Năm cấu hình:

  | Cấu hình | Nhìn lại `L` | hidden | dropout | Số bước | lr |
  |---|---|---|---|---|---|
  | A (giống bản 4 seed cũ) | 112 | 256 | 0.2 | 12.000 | 1e-3 |
  | B | 224 | 256 | 0.2 | 12.000 | 1e-3 |
  | C | 56 | 256 | 0.2 | 12.000 | 1e-3 |
  | D | 112 | 512 | 0.3 | 12.000 | 1e-3 |
  | **E** | 112 | 256 | 0.2 | **24.000** | **5e-4** |

- Khác biệt so với phiên bản trước: Kế thừa notebook TiDE 4 seed (LB 0.37837, cùng cấu hình với [v001](../v001/README.md)). Thêm sửa lịch khuyến mãi, tạo batch trên GPU để train được nhiều mạng hơn, 5 cấu hình và 30 seed mỗi cấu hình. Bản TiDE tốt nhất trước đó trong repo là [v003b](../v003/README.md) với 0.37610.

## Đánh giá

- Cách chia tập train / validation và khoảng ngày: Hai fold 16 ngày, ngày chốt 04/07 và 30/07/2017 (dự báo 05/07–20/07 và 31/07–15/08). Mỗi cấu hình kiểm định **1 seed** (42), để so sánh tương đối giữa các cấu hình.
- Metric validation (ví dụ RMSLE): RMSLE trên mọi dòng có doanh số thật của fold, sau luật dự báo 0.
- Điểm validation:

  | Cấu hình | 05/07–20/07 | 31/07–15/08 | Public LB (30 seed) |
  |---|---|---|---|
  | A | 0.37400 | 0.42413 | 0.37474 |
  | B | 0.37868 | 0.42701 | 0.37514 |
  | C | 0.37492 | 0.41243 | 0.37564 |
  | D | 0.37553 | 0.42782 | 0.37789 |
  | **E** | 0.37521 | **0.40383** | **0.37217** |
  | Trung bình A–E (`tide_all_equal`) | | | 0.37346 |

- Điểm Kaggle public leaderboard (nếu đã nộp): `tide_E.csv` **0.37217**; các file khác như bảng trên.
- Tên file submission (nếu có): `tide_E.csv`. Cặp dự báo dùng cho ensemble: [val_pred_tide10h.npy](../../../predictions/val/val_pred_tide10h.npy) (fold 31/07, seed 42) và [test_pred_tide10h.npy](../../../predictions/test/test_pred_tide10h.npy) (30 seed), xuất bằng [export_predictions.py](../../../src/ensemble/export_predictions.py).

## Cách chạy lại

- Nguồn dữ liệu / Kaggle Input: Dữ liệu cuộc thi `store-sales-time-series-forecasting`. Có thể thêm Output của lần chạy trước (thư mục `tide10h/seeds`) làm Input để tiếp tục từ các mạng đã xong. Trên Colab, đặt dữ liệu ở `MyDrive/store_sales/input`.
- Thư viện và phiên bản cần thiết: PyTorch 2.11.0 (CUDA 13.0), NumPy, pandas.
- Thiết bị chạy (CPU / GPU): GPU (Kaggle GPU T4 x2 hoặc 1 GPU).
- Random seed: 30 seed mỗi cấu hình: 42, 123, 7, 2024, 99, 31, 2718, 1618, 577, 314, 1009, 4242, 8080, 9001, 555, 777, 1111, 2222, 3333, 4444, 5151, 6161, 7171, 8181, 9191, 1212, 2323, 3434, 4545, 5656. Kiểm định dùng seed 42.
- Thời gian chạy: 7,37 giờ trong ngân sách `BUDGET_HOURS = 9.5`.

## Nhận xét và hướng thử tiếp

- Kết quả quan sát được: Cấu hình E (huấn luyện gấp đôi số bước với lr nhỏ hơn) tốt nhất cả trên fold 31/07 lẫn public. Thay đổi độ dài nhìn lại (B, C) hoặc mở rộng mạng (D) không cải thiện. Sửa lịch khuyến mãi và nhiều seed đưa cấu hình A từ 0.37837 xuống 0.37474.
- Ý tưởng tiếp theo: Chạy lại cấu hình E ở fold 31/07 với nhiều seed (5–10) để mảng val khớp với file nộp 30 seed. Ensemble [v011](../v011/README.md) hiện cho TiDE trọng số 0, một phần vì mảng val chỉ có 1 seed.
