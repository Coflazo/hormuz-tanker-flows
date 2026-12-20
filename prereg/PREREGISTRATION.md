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
