"""I build the analysis panels from data/raw here and cut them at the paper's cutoff. No other script cuts the data.

Three files go to data/interim: a trading-day market panel, daily PortWatch counts for each chokepoint and a weekly
Dutch petrol panel for H4. For how rolls are treated see amendment A1 in prereg/PREREGISTRATION.md.
"""
import re
import sys
import zipfile

import numpy as np
import pandas as pd

from config import CHOKEPOINTS, CUTOFF, INTERIM, RAW

START = "2017-01-01"  # ICE moved Brent expiry to the last business day of the month in 2016, so rolls are clean from here
TANKERS = ["FRO", "DHT", "INSW", "TNK", "STNG"]


def yahoo(name, col="Close"):
    return pd.read_csv(RAW / f"yahoo_{name}.csv", parse_dates=["Date"], index_col="Date")[col]


def eia(name):
    s = pd.read_excel(RAW / f"eia_{name}.xls", "Data 1", skiprows=2).set_index("Date").iloc[:, 0]
    s.index = pd.to_datetime(s.index)
    return s


def cftc():
    """This is the managed money net long over open interest. CFTC posts Tuesday's numbers on Friday at 15:30 New York
    time, when London has already closed, so Monday's close is the first that sees them."""
    c = pd.read_csv(RAW / "cftc_disagg_crude.csv", dtype={"CFTC_Contract_Market_Code": str})
    c["avail"] = pd.to_datetime(c["Report_Date_as_YYYY-MM-DD"]) + pd.Timedelta(days=6)
    c["mm_net"] = (c["M_Money_Positions_Long_All"] - c["M_Money_Positions_Short_All"]) / c["Open_Interest_All"]
    out = {}
    for code, name in [("067651", "cot_mm_net_wti"), ("06765T", "cot_mm_net_brent")]:
        s = c[c["CFTC_Contract_Market_Code"].str.strip() == code].set_index("avail")["mm_net"].sort_index()
        out[name] = s[~s.index.duplicated(keep="last")]
    return out


def market():
    bz = yahoo("BZ_F")
    idx = bz.loc[START:CUTOFF].dropna().index
    df = pd.DataFrame(index=idx)
    df["brent_f1"] = bz
    df["dated_brent"] = eia("brent_spot")
    df["wti_f1"] = yahoo("CL_F")
    for k in range(1, 5):
        df[f"wti_c{k}"] = eia(f"wti_c{k}")
    df["rbob_bbl"] = yahoo("RB_F") * 42
    df["ho_bbl"] = yahoo("HO_F") * 42
    ovx = pd.read_csv(RAW / "cboe_ovx.csv", parse_dates=["DATE"], date_format="%m/%d/%Y", index_col="DATE")["OVX"]
    df["ovx"] = ovx.reindex(idx).fillna(yahoo("OVX").reindex(idx))
    df["dxy"] = yahoo("DX-Y_NYB")
    df["tnx"] = yahoo("TNX")
    gpr = pd.read_excel(RAW / "gpr_daily.xls").set_index("date")["GPRD"]
    df["gpr"] = gpr.reindex(idx)
    fx = pd.read_csv(zipfile.ZipFile(RAW / "ecb_fx_hist.zip").open("eurofxref-hist.csv"), usecols=["Date", "USD"],
                     parse_dates=["Date"], index_col="Date")["USD"].sort_index()
    df["eurusd"] = fx.reindex(idx, method="ffill", tolerance=pd.Timedelta(days=4))
    stocks = eia("us_crude_stocks_weekly")
    stocks.index = stocks.index + pd.Timedelta(days=5)  # week to Friday, published the next Wednesday morning
    df["us_crude_stocks"] = stocks.reindex(idx, method="ffill")
    for name, s in cftc().items():
        df[name] = s.reindex(idx, method="ffill")

    # Brent and RBOB both expire on the last business day of the month, so Yahoo's front series jump on the first
    # trading day of each month. That day's futures return is swapped for the Dated Brent return (amendment A1).
    month = df.index.to_period("M")
    df["roll"] = np.r_[True, month[1:] != month[:-1]]
    # On a roll day Dated Brent needs a print on both days, or the return is left unknown. A London holiday
    # next to a roll would otherwise give a two-day move, or none at all.
    lb, ld = np.log(df["brent_f1"]).diff(), np.log(df["dated_brent"]).diff()
    df["brent_ret"] = lb.where(~df["roll"], ld)
    df["dfl"] = df["dated_brent"] - df["brent_f1"]
    df["crack"] = df["rbob_bbl"] - df["brent_f1"]
    # Every other change comes from forward filled levels. A missing print then moves the change to the next day,
    # where a diff of the raw level would lose two days of it.
    ff = df.ffill()
    df["dfl_chg"] = (ff["dated_brent"] - ff["brent_f1"]).diff().where(~df["roll"])
    df["crack_chg"] = (ff["rbob_bbl"] - ff["brent_f1"]).diff().where(~df["roll"])
    df["wti_c1c2"] = df["wti_c1"] - df["wti_c2"]
    df["wti_c1c4"] = df["wti_c1"] - df["wti_c4"]
    df["ovx_chg"] = ff["ovx"].diff()
    df["gpr_chg"] = ff["gpr"].diff()
    df["dxy_ret"] = np.log(ff["dxy"]).diff()
    df["tnx_chg"] = ff["tnx"].diff()
    # Prices go on the Brent calendar before the diff, so a day one stock missed still gets its return.
    eq = pd.concat({t: np.log(yahoo(t, "Adj Close")) for t in TANKERS}, axis=1).sort_index()
    eq = eq.reindex(eq.index.union(idx)).ffill().reindex(idx).diff()
    df["tanker_ret"] = eq.mean(axis=1)  # equal weight over the names listed that day
    return df


def portwatch():
    frames = []
    for name in CHOKEPOINTS:
        p = pd.read_csv(RAW / f"portwatch_{re.sub(r'\W+', '_', name.lower())}.csv", parse_dates=["date"])
        frames.append(p[["date", "portname", "n_tanker", "capacity_tanker", "n_total", "capacity"]])
    pw = pd.concat(frames)
    return pw[pw["date"] <= CUTOFF].sort_values(["portname", "date"]).reset_index(drop=True)


def petrol_nl(daily):
    w = pd.read_excel(RAW / "eu_oil_bulletin_history.xlsx", "Prices wo taxes", header=None)
    col = w.iloc[0].astype(str).tolist().index("NL_price_wo_tax_euro95")
    p = pd.DataFrame({"date": pd.to_datetime(w.iloc[3:, 0], errors="coerce"),
                      "euro95_eur_1000l": pd.to_numeric(w.iloc[3:, col], errors="coerce")}).dropna()
    p = p[(p["date"] >= START) & (p["date"] <= CUTOFF)].sort_values("date").set_index("date")
    # Prices in the bulletin are Monday's, so Brent gets the week before that Monday.
    brent_eur = (daily["dated_brent"] / daily["eurusd"]).dropna()
    p["brent_eur_bbl"] = [brent_eur.loc[d - pd.Timedelta(days=7):d - pd.Timedelta(days=1)].mean() for d in p.index]
    return p


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)
    daily = market()
    pw = portwatch()
    nl = petrol_nl(daily)
    for frame, d in [(daily, daily.index), (pw, pw["date"]), (nl, nl.index)]:
        assert d.max() <= pd.Timestamp(CUTOFF), "data past the cutoff"
    rolls_per_year = daily["roll"].groupby(daily.index.year).sum()
    assert rolls_per_year.loc[2018:2025].eq(12).all(), rolls_per_year
    assert daily["brent_ret"].abs().max() < 0.5
    # Checks that the jump really lands on the flagged day and not one either side.
    gap = (np.log(daily["brent_f1"]).diff() - np.log(daily["dated_brent"]).diff()).abs().loc[:"2025"]
    at = np.flatnonzero(daily["roll"].loc[:"2025"].to_numpy())
    med = {k: np.nanmedian(gap.iloc[np.clip(at + k, 1, len(gap) - 1)]) for k in (-1, 0, 1)}
    assert med[0] > 1.3 * max(med[-1], med[1]), med
    daily.to_parquet(INTERIM / "panel_daily.parquet")
    pw.to_parquet(INTERIM / "portwatch.parquet", index=False)
    nl.to_parquet(INTERIM / "panel_weekly_nl.parquet")
    print(f"daily {daily.shape} {daily.index.min():%Y-%m-%d} to {daily.index.max():%Y-%m-%d}")
    print(daily.notna().sum().to_string())
    print(f"portwatch {pw.shape}, weekly NL {nl.shape} {nl.index.min():%Y-%m-%d} to {nl.index.max():%Y-%m-%d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
