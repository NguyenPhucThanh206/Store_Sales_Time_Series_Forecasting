# Repository Guidelines

## Project Structure

- `src/tide/` contains Python scripts for preparing data, benchmarking TiDE, training models, and exporting ensemble predictions.
- Use `notebooks/eda/` for exploration and `notebooks/experiments/` for active experiments. Archive completed Kaggle versions under `notebooks/kaggle/vNNN/`.
- Keep Kaggle CSVs in `data/raw/`, supplementary inputs in `data/external/`, and processed data in `data/processed/`. Store submission CSVs locally in `submissions/`. Keep credentials out of Git and notebook outputs.
- Find shared ensemble arrays in `predictions/{val,test}/`, comparison plots in `reports/figures/`, and run history in `reports/experiments.csv`.

## Local Development

Run these commands from the repository root in a Python environment with NumPy, pandas, and PyTorch. Install a Parquet engine such as PyArrow for prediction exports. Use a CUDA GPU for full training when available.

- `python src/tide/prepare_data.py` builds `data_cache.npz` in the working directory. Set its `DATA_DIR` to your local `data/raw/` if the hard-coded sibling path differs.
- `python src/tide/tide_bench.py --folds jun14_jun29 --steps 10` smoke-tests benchmark training with the cache. Run without flags for the default four-fold baseline.
- `python -m src.tide.tide_pro` trains TiDE-Pro and regenerates the tracked prediction arrays. It requires `train_clean.parquet` and `test_clean.parquet` in `data/processed/`.

## Coding Style and Validation

Use four spaces, `snake_case` for Python modules and functions, `PascalCase` for classes, and `UPPER_CASE` for constants. Give experiment notebooks descriptive names such as `nguyen_baseline_linear.ipynb`. The repository has no configured formatter, linter, automated test suite, or coverage target.

For model or feature changes, compare RMSLE across the same four rolling-origin folds and record the configuration and seeds. For export changes, check that the arrays are finite `float32` values on the `log1p` scale and ordered by `series_id` and `date`.

## Commits and Pull Requests

Branch from an updated `main` using a name like `experiment/weekday-baseline`. Follow Git history with short, imperative subjects such as `feat(tide): add yearly lags` or `docs(tide): record validation scores`. Open a PR into `main` with a summary, reproduction steps, and available validation results.

For a new Kaggle milestone, use the next agreed `vNNN` directory and fill out `templates/kaggle_version.md` as its `README.md`. Record the actual Kaggle version and add a row to `reports/experiments.csv`. Leave pending scores blank.
