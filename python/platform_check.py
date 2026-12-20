"""I check here whether Sentinel-1C counts more or fewer tankers than 1A over the same box. 2025 is the one calibration year where both
fly the same orbits, and 2026 images come mostly from 1C and 1D, so a gap here would pass for a flow shock in the
holdout (amendment A2). Writes results/platform_check.json.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

import flow_index as fi
from config import AOIS, INTERIM, RESULTS


def main():
    spec = json.loads((RESULTS / "s6_spec.json").read_text())
    scenes, det = fi.load(INTERIM / "s1")
    scenes = scenes[(scenes.exposure > 0.2) & (scenes.datetime < pd.Timestamp("2026-01-01", tz="UTC"))]
    out = {}
    for aoi in AOIS:
        s = scenes[scenes.aoi == aoi]
        first_c = s.datetime[s.platform.str.upper() == "SENTINEL-1C"].min()
        if aoi not in spec["boxes"] or pd.isna(first_c):
            continue
        s = s[s.datetime >= first_c]  # same months for both, so season and trend cancel
        d, _ = fi.clean(scenes, det, aoi, {tuple(c) for c in spec["boxes"][aoi]["static"]})
        n = d[d.length_m >= spec["min_len_m"]].groupby("scene_id").size().reindex(s.scene_id, fill_value=0).to_numpy()
        z = np.log((n + 0.5) / s.exposure.to_numpy())
        plat = s.platform.str.upper().to_numpy()
        a, c = z[plat == "SENTINEL-1A"], z[plat == "SENTINEL-1C"]
        if len(c) < 5:
            continue
        out[aoi] = {"from": str(first_c.date()), "n_1a": len(a), "n_1c": len(c), "mean_log_rate_1a": float(a.mean()),
                    "mean_log_rate_1c": float(c.mean()), "diff_1c_minus_1a": float(c.mean() - a.mean()),
                    "welch_p": float(stats.ttest_ind(c, a, equal_var=False).pvalue)}
        print(aoi, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[aoi].items()})
    (RESULTS / "platform_check.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
