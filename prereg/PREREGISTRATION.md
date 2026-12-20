# Pre-registration: satellite tanker flows through Hormuz and the price of oil

Frozen before any outcome data is analysed. Later changes go in the amendment log at the bottom with a reason and a date; the original text stays.

## Paper and contract
- Monthly desk paper, dated 16 December 2026. Main contract ICE Brent; NYMEX RBOB is the petrol leg.
- Information cutoff: the close of 16 December 2026. No observation after that date enters any estimate, figure or table.

## Samples
- Calibration: 2019-01-01 to 2025-12-31 (PortWatch starts in 2019). Model choice and tuning happen only here, using expanding-window pseudo out-of-sample tests.
- Holdout: 2026-01-01 to 2026-12-16, which covers the war and the closure. It is opened once, after the calibration specification is committed, and that commit hash is recorded here.
- Imagery back to 2017 is used only to fit the detector error model, never for price tests.

## Signal timing
A Sentinel image acquired at time t (UTC) enters the signal at the first daily close strictly after t + 24 h. This allows for ESA and Planetary Computer publication lag and rules out using an image before anyone could have downloaded it.

## Areas
- Gate: 56.15-56.65 E, 26.20-26.70 N (the narrows and the traffic separation scheme).
- Anchorages and bypass terminals: Fujairah 56.30-56.75 E, 24.95-25.45 N; Yanbu 37.95-38.35 E, 23.85-24.25 N.
- Gulf loading terminals: Ras Tanura 50.05-50.45 E, 26.55-26.95 N; Kharg 50.20-50.45 E, 29.10-29.35 N.
- Placebo: Malacca 100.70-101.10 E, 2.60-3.00 N.

## Hypotheses and primary tests
- H1 (nowcast). The SAR tanker count in the gate tracks PortWatch tanker transits on matched days, and the SAR count at day d improves the forecast of PortWatch transits over d+1 to d+7 beyond lagged PortWatch. Metric: out-of-sample R2 (Campbell-Thompson) with the Clark-West test. One-sided, alpha 0.05.
- H2 (dark fleet). The share of SAR tanker detections with no AIS match (GFW matching) is higher in the 2026 holdout than in calibration. Two-sample block-bootstrap test of the mean difference, one-sided. If no GFW token is available, H2 is reported as not run.
- H3 (prices). The flow surprise is the one-step-ahead innovation of the state-space flow index, standardised. Local projections of each outcome on the surprise at h = 1, 5, 10, 20 trading days, with controls: five lags of the outcome, the change in the daily GPR index, the change in OVX, WTI C1-C2 spread level, the dollar index return and the change in the US 10-year yield. HAC errors (Newey-West, h+5 lags) plus lag-augmented inference (Montiel Olea and Plagborg-Moller).
  Outcomes: Brent log return; WTI C1-C4 spread change; OVX change; RBOB crack (RBOB minus Brent, USD per barrel) change; equal-weight tanker equity basket return (FRO, DHT, INSW, TNK, STNG).
  Expected signs: a negative flow surprise raises Brent, the spread, OVX and the crack. The tanker basket sign is two-sided.
  Family: 5 outcomes x 4 horizons = 20 tests, Romano-Wolf stepdown at a 5% family-wise error rate.
- H4 (petrol). Weekly Netherlands Euro-super 95 price before tax, error-correction model on Brent in euros with separate positive and negative adjustment terms (Borenstein, Cameron and Gilbert). Test: equal adjustment speeds, Wald test at 5%. This hypothesis does not depend on the satellite signal and is reported as market context.
- H5 (trading). Rule fixed in advance: when the standardised flow surprise is below -1, go long Brent; above +1, go short; hold 5 trading days; no overlap; cost 3 bp per side plus roll. Reported: Sharpe, deflated Sharpe with the number of trials equal to every rule ever run (logged in results/trials.csv), Hansen SPA against zero and against buy-and-hold, and the max drawdown.

## Robustness and placebos
- The same H3 specification on Malacca SAR counts must show no effect on Brent at the family-wise 5% level.
- Block permutation of surprise dates (block length 20, 2,000 draws) gives the null distribution of the H3 coefficients.
- Detector swap: C++ CFAR counts and the AI2 Faster R-CNN counts both run through H1 and H3. Results are shown side by side whichever looks better.
- Break tests: Andrews sup-Wald on the H3 coefficient across the calibration sample.

## Exploratory, labelled as such
Schwartz-Smith factor loadings, the Markov-switching regime model, quantile local projections, gradient boosting with conformal intervals, and the RL sizing agent (trained only on simulated paths). None of these can be promoted to a confirmatory result in this paper.

## What would count as a null
H3 fails if no test survives Romano-Wolf in the holdout. That outcome is written up as the main finding, not buried.

## Amendment log
**A1.** We wrote this on 20 Dec 2026, when no outcome data had been opened yet, because EIA's NYMEX futures files stop on 5 Apr 2024. Nothing free we could find has WTI C2 to C4 after that. So the term structure outcome becomes the change in Dated Brent (EIA) minus the front Brent future, and the WTI C1-C2 control becomes the level of that same spread. The family stays at 5 outcomes by 4 horizons, 20 tests. Front futures come from continuous Yahoo series, so on the first day after each contract expires the futures return is replaced by the Dated Brent return that day and spread changes are set to missing. A robustness run drops those days. Up to 5 Apr 2024 we still have the EIA WTI curve, so we use it to check the calibration results.

**A2.** Added 20 Dec 2026, after the calibration runs of H1, H3 and H5 and with the holdout still closed. These are the results we had in front of us when we wrote it.

| Test | Calibration result |
|---|---|
| H1, gate | out-of-sample R2 0.0093, one-sided Clark-West p 0.0125 |
| H3: gate, Malacca, no roll days, A1 WTI check | no test survives Romano-Wolf |
| H5, gate | Sharpe 0.54, SPA p against zero 0.0745 |

Five changes came out of those runs. No test, threshold or holdout date moved.

1. We only fit the flow index on images from 2019-01-01 on, when calibration starts.
2. We drop ships shorter than L before counting, and we chose L in calibration by how well the daily count follows PortWatch tanker transits (Spearman). It hardly mattered, since every cut from 80 to 230 m got between 0.10 and 0.14. We took 230 m. That is the last cut in the grid, and we left the grid alone after that to keep the forks down.
3. Nearly all calibration images come from Sentinel-1A. In 2026 the gate got 42 from 1A, 76 from 1C and 54 from 1D, and if one satellite sees more ships than another the switch would look just like a flow shock. 1C first imaged both boxes in late July 2025, so for the rest of that year we can put the two side by side.

   | Box | 1A scenes | 1C scenes | 1C minus 1A, log count rate | Welch p |
   |---|---|---|---|---|
   | Gate | 39 | 40 | 0.089 | 0.42 |
   | Fujairah | 40 | 41 | -0.003 | 0.95 |

   1D only starts in 2026, so there is nothing to hold it against. That is why we also build an index from 1A scenes alone and push it through H1 and H3 as a robustness run.
4. AI2 trained their detector with the two previous passes over the same orbit as extra input channels, and our first adapter gave it blank ones. It now gets the two latest earlier passes on the same relative orbit. Hull length comes from AI2's attribute model and we cut it at the same L as CFAR. We use nothing from the blank version.
5. Without roll days the run broke, because the design matrix was singular. When the spread is the outcome, its own lags already span the lags of the spread level, so in that case we stopped adding the level lags as controls in the lag-augmented regression. It moved the spread's lag-augmented p values in calibration at h = 1, 5, 10 and 20 from 0.22, 0.12, 0.47 and 0.29 to 0.19, 0.06, 0.40 and 0.30. All of them stay above 0.05.

**A3.** Added 20 Dec 2026. From GFW we pulled 2019 to 2025 only, and the table gives the mean dark share per year over days with any detection.

| Year | Gate days | Gate | Malacca days | Malacca | Gate minus Malacca |
|---|---|---|---|---|---|
| 2019 | 83 | 0.538 | 70 | 0.391 | 0.147 |
| 2020 | 90 | 0.490 | 75 | 0.392 | 0.099 |
| 2021 | 93 | 0.409 | 71 | 0.375 | 0.033 |
| 2022 | 85 | 0.284 | 70 | 0.166 | 0.118 |
| 2023 | 86 | 0.251 | 55 | 0.147 | 0.104 |
| 2024 | 94 | 0.206 | 56 | 0.125 | 0.081 |
| 2025 | 90 | 0.175 | 54 | 0.165 | 0.010 |

Malacca is far from the war and its share also falls by more than half, so the drop is most likely GFW matching more ships to AIS as the years go on. The registered test holds 2026 against a mean that the early years pull up, so a real rise can still come out as no change. We keep it as the primary H2 test and report it as registered.

We add one more test next to it. It takes the gate's change in dark share from 2025 to 2026 and subtracts Malacca's change over the same two years. It is one-sided and uses the same block bootstrap as the registered test (blocks of 20 image days, 2,000 draws, seed 20261216). The boxes are imaged on different days, so we compare year means, and we take 2025 because it is the last calibration year.

| Years | Gate change minus Malacca change | One-sided p |
|---|---|---|
| 2024 to 2025, calibration check | -0.071 | 1.00 |

From one calibration year to the next the gap moved by up to 0.085. We would not make much of a 2026 change below that, even with a small p.

H2 says tanker detections. GFW gives no ship type when AIS did not match a detection, so both tests count every detection in the box. The matched ones do have a type, but if we kept only matched tankers the share would go up for no real reason.

Tankers that carry Iranian crude to China pass through Malacca too, so the war could shift that box as well.

**A4.** Added 20 Dec 2026, with the holdout still closed. The AI2 run over the gate images stopped when the laptop ran short of memory, and its restart finishes hours after the CFAR run. We open the holdout for the CFAR tests first and add the AI2 column once its run ends. Every AI2 setting is fixed in code at this commit: the two history passes, the 230 m cut from the CFAR spec, and a local level fitted on calibration days only. Nothing about the AI2 index changes after we have seen the CFAR holdout results.

**Note, 20 Dec 2026.** Two changes since A4, and neither touches a test. We moved the date on the paper to 18 December 2026 and kept the data cutoff at the 16 December close. The AI2 run also moved from the laptop to a Kaggle T4 after 435 of the 953 gate scenes, to keep the laptop's GPU free. Its code and settings are the ones committed under A4, and on Kaggle it first repeats the laptop's last five scenes, so we can see whether the two GPUs count the same ships.
