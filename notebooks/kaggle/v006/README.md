# v006 — Neural dự báo trực tiếp bằng mạng thời gian đa thang

- Người thực hiện: Nguyễn Mạnh Kiên
- Ngày lưu (YYYY-MM-DD): 2026-12-07
- URL notebook Kaggle: [SSV10 Pure Neural Long-Budget MRF](https://www.kaggle.com/code/kiennguyen1403/ssv10-pure-neural-long-budget-mrf) (riêng tư).
- Số phiên bản Kaggle: **Version 2**, chạy bằng **Save & Run All** ngày 05/12/2026.
- Tên file notebook trong thư mục này: [multiscale_temporal_kaggle.ipynb](multiscale_temporal_kaggle.ipynb)
- URL Kaggle Output / kết quả submission (nếu có): Bản FrozenFamily đạt **0.36765** public RMSLE theo nhật ký điểm. CSV lưu kèm kết quả có tên `pure_neural_best_036765_submission.csv`. [Output của Version 2](https://www.kaggle.com/code/kiennguyen1403/ssv10-pure-neural-long-budget-mrf/output?scriptVersionId=378379647).

## Thay đổi chính

- Mô hình: Sàng lọc các mạng thời gian dự báo trực tiếp 16 ngày, huấn luyện hai cấu hình tốt nhất với nhiều seed và trộn dự báo với FamilyFrozen tham chiếu.
- Đặc trưng / tiền xử lý: Tổng hợp lịch sử theo ngày, tuần và cụm bốn tuần. Dùng khuyến mãi, lịch, thông tin cửa hàng và tín hiệu cùng kỳ.
- Tham số đáng chú ý: 5.000 bước mỗi lượt sàng lọc và tối đa 30.000 bước mỗi lượt huấn luyện chính. Lần chạy gốc có ngân sách 9,5 giờ. Lựa chọn từ tập phát triển dùng mạng `multiscale`, trọng số chung 0,20 và trọng số riêng được ước lượng theo nhóm hàng.
- Khác biệt so với phiên bản trước: Bổ sung dự báo đa thang và hiệu chỉnh tỷ trọng theo nhóm hàng trên dự báo FamilyFrozen đạt 0.36806 public.

## Đánh giá

- Cách chia tập train / validation và khoảng ngày: Hai cửa sổ 16 ngày bắt đầu ngày 05/06 và 03/07/2017 dùng để chọn cấu hình. Cửa sổ 31/07–15/08/2017 dùng để kiểm tra sau khi chốt trọng số.
- Metric validation (ví dụ RMSLE): RMSLE gộp các dòng OOF.
- Điểm validation: FrozenFamily đạt **0.37517306** gộp và **0.38601652** ở kỳ cuối. Dự báo tham chiếu đạt 0.37485334 gộp và 0.38346875 ở kỳ cuối.
- Điểm Kaggle public leaderboard (nếu đã nộp): **0.36765** cho FrozenFamily.
- Tên file submission (nếu có): Notebook xuất `frozen_family_submission.csv`. Bộ kết quả lưu gồm `pure_neural_best_036765_submission.csv` và `pure_neural_best_036765_oof.csv`. Khi xuất lại, cột OOF tương ứng là `frozen_family_sales`.

## Cách chạy lại

- Nguồn dữ liệu / Kaggle Input: Dữ liệu cuộc thi `store-sales-time-series-forecasting`, gồm cả `oil.csv` và `transactions.csv`, cùng [cache tham chiếu](../../../data/external/pure_neural_v10_reference_cache.npz). Khi dùng [notebook thực nghiệm tiếng Việt](../../experiments/neural/multiscale_temporal.ipynb), đặt CSV cuộc thi trong `data/raw/`. Trên Kaggle, thêm dữ liệu cuộc thi và file NPZ làm Input.
- Thư viện và phiên bản cần thiết: Python 3.11 theo metadata notebook Kaggle, cùng NumPy, pandas và PyTorch.
- Thiết bị chạy (CPU / GPU): Notebook chọn thiết bị tự động và hỗ trợ CPU hoặc CUDA. Lượt `SMOKE` của bản thực nghiệm đã chạy trên CPU với cache gốc.
- Random seed: 411 khi sàng lọc, 411 và 892 ở các lượt huấn luyện chính.
- Thời gian chạy: **9 giờ 20 phút** cho lần chạy `FULL` trên Kaggle ở Version 2. Nhật ký gốc ghi 454.204 bước. Để dùng ngân sách giống nhật ký, đặt `BUDGET_HOURS = 9.5` khi chạy `FULL`. File CSV đã nộp vẫn cần được đối chiếu sau lượt chạy đầy đủ.

## Nhận xét và hướng thử tiếp

- Kết quả quan sát được: FrozenFamily đạt public tốt hơn dự báo tham chiếu. Bộ chọn theo validation giữ dự báo tham chiếu trong `submission.csv` do lỗi ở kỳ cuối tăng.
- Ý tưởng tiếp theo: Khi thử ensemble, dùng cặp test/OOF của FrozenFamily và so với DualResidual trên cùng tập validation.
