"""Preprocess Store Sales raw CSVs once into a fast binary cache (data_cache.npz)."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(r"..\Store-Sales-Time-Series-Forecasting\data\raw")
CACHE_PATH = Path("data_cache.npz")
QUAKE = ("2016-04-16", "2016-05-31")


def build_cache():
    train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["date"])
    test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["date"])
    stores = pd.read_csv(DATA_DIR / "stores.csv").sort_values("store_nbr").reset_index(drop=True)
    hol = pd.read_csv(DATA_DIR / "holidays_events.csv", parse_dates=["date"])
    oil = pd.read_csv(DATA_DIR / "oil.csv", parse_dates=["date"])
    tx = pd.read_csv(DATA_DIR / "transactions.csv", parse_dates=["date"])

    dates = pd.date_range(train.date.min(), test.date.max(), freq="D")
    cols = pd.MultiIndex.from_product(
        [stores.store_nbr, sorted(train.family.unique())],
        names=["store_nbr", "family"],
    )
    T, S = len(dates), len(cols)
    idx = lambda d: dates.get_loc(pd.Timestamp(d))

    def wide(df, value):
        return df.pivot(index="date", columns=["store_nbr", "family"], values=value).reindex(
            index=dates, columns=cols
        )

    sales_raw = wide(train, "sales").to_numpy(np.float64)
    promo_raw = wide(pd.concat([train, test]), "onpromotion").fillna(0).to_numpy(np.float32)
    promo = np.log1p(promo_raw).astype(np.float32)
    Y = np.log1p(sales_raw).astype(np.float32)

    store_of = cols.get_level_values("store_nbr").to_numpy()
    fam_of = cols.get_level_values("family").to_numpy()

    # Closed store days -> NaN (missing, not zero demand)
    for s in stores.store_nbr:
        m = store_of == s
        closed = np.nansum(sales_raw[:, m], axis=1) == 0
        Y[np.ix_(closed, m)] = np.nan

    # Oil price: interpolate linearly, then bfill/ffill
    oil_s = oil.set_index("date")["dcoilwtico"].reindex(dates).interpolate("linear").bfill().ffill()
    oil_arr = oil_s.to_numpy(np.float32)

    # Store-level transactions (only available up to 2017-08-15)
    tx_wide = tx.pivot(index="date", columns="store_nbr", values="transactions").reindex(
        index=dates, columns=stores.store_nbr
    )
    tx_arr = np.log1p(tx_wide.to_numpy(np.float32))  # NaN where missing / test

    # Holidays: 8 channels
    # [0:National, 1:Regional, 2:Local, 3:Work Day, 4:Event, 5:Additional, 6:Transfer, 7:Bridge]
    hol_arr = np.zeros((T, S, 8), np.float32)
    st_idx = stores.set_index("store_nbr")
    city_of = st_idx.loc[store_of, "city"].to_numpy()
    state_of = st_idx.loc[store_of, "state"].to_numpy()

    for r in hol[(~hol.transferred.astype(bool)) & hol.date.isin(dates)].itertuples():
        t = idx(r.date)
        where = {
            "National": np.ones(S, bool),
            "Regional": state_of == r.locale_name,
            "Local": city_of == r.locale_name,
        }[r.locale]
        if r.type == "Work Day":
            k = 3
        elif r.type == "Event":
            k = 4
        else:
            k = {"National": 0, "Regional": 1, "Local": 2}[r.locale]
        hol_arr[t, where, k] = 1.0
        if r.type == "Additional":
            hol_arr[t, where, 5] = 1.0
        elif r.type == "Transfer":
            hol_arr[t, where, 6] = 1.0
        elif r.type == "Bridge":
            hol_arr[t, where, 7] = 1.0

    code = lambda x: pd.factorize(x, sort=True)[0]
    static = np.stack(
        [
            code(store_of),
            code(fam_of),
            code(city_of),
            code(state_of),
            code(st_idx.loc[store_of, "type"]),
            st_idx.loc[store_of, "cluster"].to_numpy(),
        ],
        axis=1,
    ).astype(np.int64)

    quake_mask = np.asarray((dates >= QUAKE[0]) & (dates <= QUAKE[1]))

    np.savez_compressed(
        CACHE_PATH,
        dates=dates.to_numpy(),
        store_of=store_of,
        fam_of=fam_of,
        sales_raw=sales_raw,
        Y=Y,
        promo=promo,
        promo_raw=promo_raw,
        oil=oil_arr,
        tx=tx_arr,
        hol_arr=hol_arr,
        static=static,
        quake_mask=quake_mask,
    )
    print(f"Saved {CACHE_PATH} | T={T}, S={S}, size={CACHE_PATH.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    build_cache()
