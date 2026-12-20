"""Writes the LaTeX tables in paper/tables from the files in results. A table whose inputs are missing is skipped."""
import json
import re
import sys
from urllib.parse import urlparse

import pandas as pd

from config import RAW, RESULTS, ROOT

OUT = ROOT / "paper" / "tables"
NAMES = {"brent": "Brent return (\\%)", "dfl": "Dated minus front (\\$/bbl)", "ovx": "OVX (points)",
         "crack": "RBOB crack (\\$/bbl)", "tankers": "Tanker basket (\\%)"}
SCALE = {"brent": 100, "dfl": 1, "ovx": 1, "crack": 1, "tankers": 100}  # log returns are shown in percent


def j(name):
    f = RESULTS / name
    return json.loads(f.read_text()) if f.exists() else None


def c(name):
    f = RESULTS / name
    return pd.read_csv(f) if f.exists() else None


def table(caption, label, colspec, header, rows, notes):
    # A bare -0.05 prints with a hyphen in text mode, so plain numbers go into math mode for a real minus.
    rows = [[f"${x}$" if re.fullmatch(r"-?[\d.]+", x) else x for x in r] for r in rows]
    body = "\n".join("    " + " & ".join(r) + r" \\" for r in rows)
    return (f"\\begin{{table}}[H]\n  \\centering\\small\n  \\caption{{{caption}}}\\label{{{label}}}\n"
            f"  \\begin{{threeparttable}}\n  \\begin{{tabular}}{{{colspec}}}\n    \\toprule\n    {header} \\\\\n"
            f"    \\midrule\n{body}\n    \\bottomrule\n  \\end{{tabular}}\n  \\begin{{tablenotes}}\\footnotesize\n"
            f"    \\item[] {notes}\n  \\end{{tablenotes}}\n  \\end{{threeparttable}}\n\\end{{table}}\n")


def star(p):
    return "^{*}" if p < 0.05 else ""


def h1():
    rows = []
    for tag, name in [("calibration", "Calibration"), ("holdout", "Holdout")]:
        r = j(f"h1_{tag}_gate.json")
        if r:
            rows.append([name, f"{r['n']}", f"{r['oos_r2']:.3f}", f"{r['cw_t']:.2f}", f"{r['cw_p_one_sided']:.3f}",
                         f"{r['spearman_matched']:.2f}"])
    if not rows:
        return None
    return table("[Caption.]", "tab:h1", "lrrrrr",
                 "Sample & Forecasts & OOS $R^2$ & Clark--West $t$ & $p$ (one-sided) & Spearman, same day", rows,
                 "Target: mean PortWatch tanker transits over days $d+1$ to $d+7$. Benchmark: OLS on their mean "
                 "over the 7 days to $d$. Challenger: the same plus the SAR log rate on day $d$. Expanding window, "
                 "fitted only on rows whose target was known by day $d$.")


def h3():
    cal, hold = c("h3_calibration_gate.csv"), c("h3_holdout_gate.csv")
    if cal is None:
        return None
    def cells(r, outcome):
        s = SCALE[outcome]
        return [f"${r.beta * s:.3f}{star(r.p_romano_wolf)}$", f"({r.se_hac * s:.3f})", f"{r.p_romano_wolf:.2f}",
                f"{r.p_la:.2f}"]
    if hold is not None:
        hold = hold.set_index(["outcome", "h"])
    rows = []
    for _, r in cal.iterrows():
        row = [NAMES[r.outcome] if r.h == 1 else "", f"{r.h}", *cells(r, r.outcome)]
        if hold is not None:
            row += cells(hold.loc[(r.outcome, r.h)], r.outcome)
        rows.append(row)
    sub = "$\\hat\\beta_h$ & s.e. & RW $p$ & LA $p$"
    cols, head = "lrrrrr", "Outcome & $h$ & " + sub
    if hold is not None:
        cols += "rrrr"
        head = ("& & \\multicolumn{4}{c}{Calibration 2019--2025} & \\multicolumn{4}{c}{Holdout 2026} \\\\\n"
                "    \\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n    " + head + " & " + sub)
    return table("[Caption.]", "tab:h3", cols, head, rows,
                 "Response over $h$ trading days to a one standard deviation flow surprise. Newey--West errors "
                 "with $h+5$ lags. RW $p$: Romano--Wolf stepdown over all 20 tests, 2,000 stationary bootstrap "
                 "draws, one-sided against $\\beta_h<0$ for the first four outcomes and two-sided for tankers. "
                 "LA $p$: the same test with White errors after adding 5 lags of the surprise and every control "
                 "(Montiel Olea and Plagborg-M{\\o}ller). $^{*}$ survives at 5\\% family-wise.")


def h5():
    cols = [("sharpe_annual", "Sharpe, annual", "{:.2f}"), ("deflated_sharpe_prob", "Deflated Sharpe prob.", "{:.2f}"),
            ("trades", "Trades", "{}"), ("total_log_return", "Total log return", "{:.3f}"),
            ("max_drawdown", "Max drawdown", "{:.3f}"), ("spa_vs_zero_p", "SPA $p$ vs zero", "{:.3f}"),
            ("spa_vs_buy_hold_p", "SPA $p$ vs buy and hold", "{:.3f}"),
            ("buy_hold_sharpe_annual", "Buy and hold Sharpe", "{:.2f}")]
    res = {t: j(f"h5_{t}_gate.json") for t in ("calibration", "holdout")}
    if not res["calibration"]:
        return None
    tags = [t for t in res if res[t]]
    rows = [[name] + [fmt.format(res[t][k]) for t in tags] for k, name, fmt in cols]
    return table("[Caption.]", "tab:h5", "l" + "r" * len(tags), " & ".join(["Metric"] + [t.title() for t in tags]),
                 rows, "Long Brent below $-1$, short above $+1$, held 5 days, 3 bp a side plus a round trip at "
                 "each roll. Deflated Sharpe counts every rule in results/trials.csv.")


def h4():
    res = {"Calibration": j("h4_spec.json"), "Holdout": j("h4_holdout.json")}
    res = {k: v for k, v in res.items() if v}
    if not res:
        return None
    keys = [("theta_pos", "$\\theta^{+}$, pump above long run"), ("se_theta_pos", "\\quad s.e."),
            ("theta_neg", "$\\theta^{-}$, pump below long run"), ("se_theta_neg", "\\quad s.e."),
            ("wald_equal_adjustment_p", "Wald $p$, $\\theta^{+}=\\theta^{-}$"),
            ("cum_pass_through_pos", "Pass-through, Brent up"), ("cum_pass_through_neg", "Pass-through, Brent down"),
            ("wald_equal_pass_through_p", "Wald $p$, equal pass-through"), ("engle_granger_p", "Engle--Granger $p$"),
            ("r2", "$R^2$"), ("n", "Weeks")]

    def get(d, k):
        v = d.get(k)
        return "" if v is None else (f"{v}" if isinstance(v, int) else f"{v:.3f}")
    rows = [[name] + [get(v, k) for v in res.values()] for k, name in keys]
    return table("[Caption.]", "tab:h4", "l" + "r" * len(res), " & ".join(["", *res]), rows,
                 "Netherlands Euro-super 95 before tax on Brent in euros, weekly, asymmetric error correction.")


def data():
    m = pd.read_csv(RAW / "MANIFEST.csv")
    host = [urlparse(u).netloc or "Yahoo Finance (yfinance)" for u in m.url]
    rows = [[f"\\texttt{{{f.replace('_', chr(92) + '_')}}}", h, f"{b / 1e6:.1f}", r[:10]]
            for f, h, b, r in zip(m.file, host, m.bytes, m.retrieved_utc)]
    return table("Raw files behind every number in this paper.", "tab:data", "llrl",
                 "File & Host & MB & Retrieved", rows, "SHA-256 of each file in data/raw/MANIFEST.csv.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ["h1", "h3", "h4", "h5", "data"]:
        tex = globals()[name]()
        if tex:
            (OUT / f"{name}.tex").write_text(tex, encoding="utf-8")
            print("wrote", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
