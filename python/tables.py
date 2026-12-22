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


def table(caption, label, colspec, header, rows, notes, size="\\small"):
    # A bare -0.05 prints with a hyphen in text mode, so plain numbers go into math mode for a real minus.
    rows = [[f"${x}$" if re.fullmatch(r"[-+]?[\d.]+", x) else x for x in r] for r in rows]
    body = "\n".join("    " + " & ".join(r) + r" \\" for r in rows)
    # [tbp] lets LaTeX place the table at the top or bottom of a page, so no page is left half empty.
    return (f"\\begin{{table}}[tbp]\n  \\centering{size}\n  \\caption{{{caption}}}\\label{{{label}}}\n"
            f"  \\begin{{threeparttable}}\n  \\begin{{tabular}}{{{colspec}}}\n    \\toprule\n    {header} \\\\\n"
            f"    \\midrule\n{body}\n    \\bottomrule\n  \\end{{tabular}}\n  \\begin{{tablenotes}}\\footnotesize\n"
            f"    \\item[] {notes}\n  \\end{{tablenotes}}\n  \\end{{threeparttable}}\n\\end{{table}}\n")


def pv(p, fmt="{:.3f}"):
    # With 2,000 draws a bootstrap p of zero only says p < 1/2000.
    return "$<0.001$" if p == 0 else fmt.format(p)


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
    return table("Nowcasting PortWatch tanker transits at the gate with the SAR count (H1).", "tab:h1", "lrrrrr",
                 "Sample & Forecasts & OOS $R^2$ & Clark-West $t$ & $p$ (one-sided) & Spearman, same day", rows,
                 "The target is mean PortWatch tanker transits over days $d+1$ to $d+7$, the benchmark is OLS on their "
                 "mean over the 7 days to $d$, and the challenger adds the SAR log rate on day $d$. Expanding window, "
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
        head = ("& & \\multicolumn{4}{c}{Calibration 2019 to 2025} & \\multicolumn{4}{c}{Holdout 2026} \\\\\n"
                "    \\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n    " + head + " & " + sub)
    # Ten columns do not fit the text width at \small.
    return table("Local projections of five outcomes on the gate flow surprise (H3).", "tab:h3", cols, head, rows,
                 "Response over $h$ trading days to a one standard deviation flow surprise. Newey-West errors "
                 "with $h+5$ lags. RW $p$ is the Romano-Wolf stepdown over all 20 tests with 2,000 stationary bootstrap "
                 "draws, one-sided against $\\beta_h<0$ for the first four outcomes and two-sided for tankers. "
                 "LA $p$ is the same test with White errors after adding 5 lags of the surprise and every control "
                 "(Montiel Olea \\& Plagborg-M{\\o}ller, 2021). $^{*}$ survives at 5\\% family-wise.",
                 size="\\footnotesize\\setlength{\\tabcolsep}{4.5pt}")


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
    return table("The pre-registered trading rule on Brent (H5).", "tab:h5", "l" + "r" * len(tags), " & ".join(["Metric"] + [t.title() for t in tags]),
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
            ("wald_equal_pass_through_p", "Wald $p$, equal pass-through"), ("engle_granger_p", "Engle-Granger $p$"),
            ("r2", "$R^2$"), ("n", "Weeks")]

    def get(d, k):
        v = d.get(k)
        return "" if v is None else (f"{v}" if isinstance(v, int) else f"{v:.3f}")
    rows = [[name] + [get(v, k) for v in res.values()] for k, name in keys]
    return table("Asymmetric pass-through from Brent to Dutch petrol before tax (H4).", "tab:h4", "l" + "r" * len(res), " & ".join(["", *res]), rows,
                 "Netherlands Euro-super 95 before tax on Brent in euros, weekly, asymmetric error correction.")


def h2():
    r = j("h2_holdout_gate.json")
    if not r:
        return None
    a = r["a3"]
    rows = [["Registered, 2026 against 2019 to 2025", f"{r['cal_share']:.3f}", f"{r['hold_share']:.3f}",
             f"{r['diff']:+.3f}", pv(r['p_one_sided'])],
            ["A3, gate change from 2025 minus Malacca's", f"{r['cal_share_by_year']['2025']:.3f}",
             f"{r['hold_share']:.3f}", f"{a['diff']:+.3f}", pv(a['p_one_sided'])]]
    return table("Share of SAR detections at the gate with no AIS match (H2).", "tab:h2", "lrrrr",
                 "Test & Before & 2026 & Difference & $p$ (one-sided)", rows,
                 f"Daily share of Global Fishing Watch SAR detections in the gate box that GFW could not match to an AIS "
                 f"track, averaged over the {r['cal_days']} days in calibration and {r['hold_days']} in 2026 with any "
                 f"detection. Block bootstrap with {r['draws']} draws and blocks of {r['block']} days. The A3 difference is the "
                 f"gate's change from 2025 to 2026 minus Malacca's over the same years.")


def robustness():
    def h1(tag, box, v=""):
        r = j(f"h1_{tag}_{box}{v}.json")
        return f"$R^2 = {r['oos_r2']:.3f}$, $p = {r['cw_p_one_sided']:.3f}$" if r else ""

    def h3(tag, name):
        r = c(f"h3_{tag}_{name}.csv")
        return f"{int((r.p_romano_wolf < 0.05).sum())} of {len(r)}, min $p = {r.p_romano_wolf.min():.2f}$" if r is not None else ""

    def perm(tag):
        r = c(f"h3_{tag}_gate.csv")
        return f"{int((r.p_block_perm < 0.05).sum())} of {len(r)} below 0.05" if r is not None else ""

    def brk():
        r = c("h3_calibration_gate.csv")
        return f"{int(r.break_5pct.sum())} of {len(r)}" if r is not None and "break_5pct" in r else ""

    def h2(tag, key):
        r = j(f"h2_{tag}_gate.json")
        if not r:
            return ""
        if key == "registered":
            return f"${r['hold_share'] - r['cal_share']:+.3f}$, $p {pv(r['p_one_sided'], '= {:.3f}').strip('$')}$" if "hold_share" in r else ""
        a = r.get("a3") if tag == "holdout" else r.get("a3_check")
        return f"${a['diff']:+.3f}$, $p {pv(a['p_one_sided'], '= {:.2f}').strip('$')}$" if a else ""

    tests = [
        ("H1, Malacca placebo", lambda s: h1(s, "malacca")),
        ("H1, Sentinel-1A only", lambda s: h1(s, "gate", "_s1a")),
        ("H1, AI2 detector", lambda s: h1(s, "gate", "_ai2")),
        ("H2, dark share against calibration", lambda s: h2(s, "registered")),
        ("H2, gate change minus Malacca (A3)", lambda s: h2(s, "a3")),
        ("H3, Malacca placebo", lambda s: h3(s, "malacca")),
        ("H3, no roll days", lambda s: h3(f"{s}_noroll", "gate")),
        ("H3, Sentinel-1A only", lambda s: h3(s, "gate_s1a")),
        ("H3, AI2 detector", lambda s: h3(s, "gate_ai2")),
        ("H3, WTI C1 to C4 up to April 2024", lambda s: h3(f"{s}_wticheck", "gate") if s == "calibration" else ""),
        ("H3, block permutation", perm),
        ("H3, sup-Wald break at 5\\%", lambda s: brk() if s == "calibration" else ""),
    ]
    rows = [[name, f("calibration"), f("holdout")] for name, f in tests]
    rows = [r for r in rows if r[1] or r[2]]
    if not rows:
        return None
    return table("Placebos, detector swaps and the H2 dark share.", "tab:robust", "lll",
                 "Test & Calibration 2019 to 2025 & Holdout 2026", rows,
                 "H1 cells give the out-of-sample $R^2$ and the one-sided Clark-West $p$. H3 cells count the tests "
                 "that survive Romano-Wolf at 5\\% and give the smallest Romano-Wolf $p$. In calibration the A3 "
                 "row compares 2025 with 2024. An empty cell is a run that does not exist for that sample.")


def data():
    m = pd.read_csv(RAW / "MANIFEST.csv")
    host = [urlparse(u).netloc or "Yahoo Finance (yfinance)" for u in m.url]
    rows = [[f"\\texttt{{{f.replace('_', chr(92) + '_')}}}", h, f"{b / 1e6:.1f}", r[:10]]
            for f, h, b, r in zip(m.file, host, m.bytes, m.retrieved_utc)]
    return table("Raw files behind every number in this paper.", "tab:data", "llrl",
                 "File & Host & MB & Retrieved", rows, "SHA-256 of each file in data/raw/MANIFEST.csv.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ["h1", "h2", "h3", "h4", "h5", "robustness", "data"]:
        tex = globals()[name]()
        if tex:
            (OUT / f"{name}.tex").write_text(tex, encoding="utf-8")
            print("wrote", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
