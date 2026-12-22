# Hormuz tanker flows: results memo

Cagan Oflazoglu, Commodities Desk. Data end at the 16 December 2026 close.

We asked whether free Sentinel-1 radar over the Strait of Hormuz tells the desk anything about Brent, petrol and tanker stocks that the market does not already know. Five hypotheses were written down before we opened 2026, and each test ran on the 2026 holdout once.

The radar does see the ships. In Global Fishing Watch's radar detections at the gate, the share with no AIS match went from 0.335 over 2019 to 2025 to 0.605 in 2026 ($p < 0.001$), and the gate rose 0.460 more than Malacca did from 2025, so H2 holds. Our own count at the gate halved while PortWatch transits fell by 96%, which means most of what still moved was dark.

Prices did not follow. None of the 20 local projections survives Romano-Wolf (the smallest $p$ is 0.83), the transit nowcast has an out-of-sample $R^2$ of $-0.065$, the trading rule made a Sharpe ratio of $-0.35$ in a year when buy and hold made 0.79, and Dutch pump prices show no asymmetry ($p = 0.47$). Brent priced the closure in early March, while our filter, fitted on years of steady traffic, took months to catch up with it.

For now we would use the radar to check published flow numbers and to count dark ships, but we would not trade Brent on it while the whole market is watching the strait. If the strait reopens the first ships through could be news, and to catch that the filter has to follow a break in days rather than months. A second detector, the neural network AI2 trained for Sentinel-1, gives the same answer. With its counts the nowcast fails in calibration and in 2026 and no price test survives (smallest $p$ 0.25), so our detector being crude is not why prices ignored the radar.
