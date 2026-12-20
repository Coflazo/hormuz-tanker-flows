"""H4: do Dutch pump prices before tax rise faster than they fall when Brent in euros moves? (rockets and feathers)

Asymmetric error-correction model after Borenstein, Cameron and Gilbert (1997) on the weekly EU Oil Bulletin.
`calibration` picks the lags by BIC and saves them; `holdout` reuses them on 2026, and every holdout run is logged
with the commit it ran from, since the pre-registration allows opening the holdout once.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import CALIBRATION, HOLDOUT, INTERIM, RESULTS

BBL_PER_1000L = 6.28981
SPEC = RESULTS / "h4_spec.json"


def design(nl, k, m, coint):
    d = pd.DataFrame(index=nl.index)
    p, c = nl["euro95_eur_bbl"], nl["brent_eur_bbl"]
    dc = c.diff()
    u = p - coint["a"] - coint["b"] * c
    d["dp"] = p.diff()
    for i in range(k + 1):
        d[f"dc_pos_{i}"] = dc.clip(lower=0).shift(i)
        d[f"dc_neg_{i}"] = dc.clip(upper=0).shift(i)
    for j in range(1, m + 1):
        d[f"dp_{j}"] = d["dp"].shift(j)
    d["ect_pos"] = u.shift(1).clip(lower=0)  # pump price above its long-run level, should fall
    d["ect_neg"] = u.shift(1).clip(upper=0)
    return d.dropna()


def fit(d, lags):
    X = sm.add_constant(d.drop(columns="dp"))
    return sm.OLS(d["dp"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def report(res, k):
    pos = " + ".join(f"dc_pos_{i}" for i in range(k + 1))
    neg = " + ".join(f"dc_neg_{i}" for i in range(k + 1))
    w_ect = res.wald_test("ect_pos = ect_neg", scalar=True)
    w_cum = res.wald_test(f"{pos} = {neg}", scalar=True)
    return {"n": int(res.nobs), "theta_pos": res.params["ect_pos"], "theta_neg": res.params["ect_neg"],
            "se_theta_pos": res.bse["ect_pos"], "se_theta_neg": res.bse["ect_neg"],
            "wald_equal_adjustment_stat": float(w_ect.statistic), "wald_equal_adjustment_p": float(w_ect.pvalue),
            "cum_pass_through_pos": float(sum(res.params[f"dc_pos_{i}"] for i in range(k + 1))),
            "cum_pass_through_neg": float(sum(res.params[f"dc_neg_{i}"] for i in range(k + 1))),
            "wald_equal_pass_through_p": float(w_cum.pvalue), "r2": res.rsquared}


def load():
    nl = pd.read_parquet(INTERIM / "panel_weekly_nl.parquet")
    nl["euro95_eur_bbl"] = nl["euro95_eur_1000l"] / BBL_PER_1000L
    return nl.dropna()


def calibration():
    nl = load()
    cal = nl.loc[CALIBRATION[0]:CALIBRATION[1]]
    lr = sm.OLS(cal["euro95_eur_bbl"], sm.add_constant(cal["brent_eur_bbl"])).fit()
    coint = {"a": float(lr.params["const"]), "b": float(lr.params["brent_eur_bbl"])}
    # Same estimation rows for every candidate, so the BIC values compare like with like.
    rows = design(cal, 4, 4, coint).index
    grid = [(k, m, fit(design(cal, k, m, coint).loc[rows], 4).bic) for k in range(5) for m in range(5)]
    k, m, _ = min(grid, key=lambda g: g[2])
    res = fit(design(cal, k, m, coint), 4)
    out = {"sample": CALIBRATION, "k": k, "m": m, "hac_lags": 4, "cointegration": coint,
           "engle_granger_p": float(sm.tsa.coint(cal["euro95_eur_bbl"], cal["brent_eur_bbl"], autolag="BIC")[1]), **report(res, k)}
    SPEC.parent.mkdir(parents=True, exist_ok=True)
    SPEC.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def holdout():
    spec = json.loads(SPEC.read_text())
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    nl = load()
    # Lags need a few weeks of 2025 in front of the first 2026 row; the estimate itself only uses 2026 rows.
    d = design(nl.loc[:HOLDOUT[1]], spec["k"], spec["m"], spec["cointegration"]).loc[HOLDOUT[0]:HOLDOUT[1]]
    out = {"sample": HOLDOUT, "spec_from": str(SPEC.name), "commit": head, **report(fit(d, spec["hac_lags"]), spec["k"])}
    (RESULTS / "h4_holdout.json").write_text(json.dumps(out, indent=2))
    with open(RESULTS / "holdout_log.csv", "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')},h4,{head}\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["calibration", "holdout"])
    {"calibration": calibration, "holdout": holdout}[ap.parse_args().sample]()
    sys.exit(0)
