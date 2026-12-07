"""Tìm dữ liệu, dự báo tham chiếu và thư mục đầu ra trên máy hoặc Kaggle."""

import os
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
COMPETITION = "store-sales-time-series-forecasting"
DATA_FILES = ("train.csv", "test.csv", "stores.csv", "holidays_events.csv", "sample_submission.csv")
TEMPORAL_DATA_FILES = (*DATA_FILES, "oil.csv", "transactions.csv")
TEMPORAL_CACHE = "pure_neural_v10_reference_cache.npz"
TEMPORAL_CACHE_ENV = "PURE_NEURAL_V10_CACHE_PATH"


def find_data(repo_root, explicit_path=None, *, required=DATA_FILES):
    """Tìm thư mục có đủ CSV cần cho mô hình."""
    configured = explicit_path or os.getenv("STORE_SALES_DATA_DIR") or os.getenv("STORE_SALES_DATA")
    if configured:
        directory = Path(configured).expanduser()
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Thiếu dữ liệu trong {directory}: {', '.join(missing)}")
        return directory.resolve()

    candidates = (
        repo_root / "data" / "raw",
        KAGGLE_INPUT / "competitions" / COMPETITION,
        KAGGLE_INPUT / COMPETITION,
        *(path.parent for path in sorted(KAGGLE_INPUT.rglob("train.csv"))),
    )
    for directory in candidates:
        if all((directory / name).is_file() for name in required):
            return directory.resolve()
    raise FileNotFoundError("Đặt dữ liệu Store Sales vào data/raw/ hoặc thêm dữ liệu cuộc thi trên Kaggle.")


def find_cache(repo_root, data_dir, filename, env_name, explicit_path=None):
    """Tìm file NPZ tham chiếu. Hàm đọc mô hình sẽ kiểm tra SHA-256."""
    configured = explicit_path or os.getenv(env_name)
    if configured:
        candidates = (Path(configured).expanduser(),)
    else:
        candidates = (
            repo_root / "data" / "external" / filename,
            repo_root / "data" / "processed" / filename,
            data_dir / filename,
            KAGGLE_WORKING / filename,
            *sorted(KAGGLE_INPUT.rglob(filename)),
        )
    for path in candidates:
        if path.is_file():
            return path.resolve()
    searched = str(configured) if configured else "data/external/ hoặc Kaggle Input"
    raise FileNotFoundError(f"Thiếu bộ dự báo tham chiếu {filename}. Vị trí: {searched}.")


def output_directory(repo_root, experiment):
    """Mỗi thí nghiệm ghi vào một thư mục để các CSV không ghi đè lên nhau."""
    if KAGGLE_WORKING.is_dir():
        return KAGGLE_WORKING / experiment
    return repo_root / "submissions" / "neural" / experiment
