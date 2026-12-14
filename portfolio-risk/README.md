# Portfolio Risk

IEOR 4703 Monte Carlo Simulation Methods project on the risk of an equal-weighted mutual fund portfolio.

- Builds a historical portfolio return distribution using rolling investment windows, then calculates value at risk (VaR) and conditional value at risk (CVaR).
- Applies user-defined shocks to holdings by asset allocation, equity sector and style, fixed-income sector, or credit rating. The notebook reports the impact by fund and for the overall portfolio.

Open the [notebook](portfolio-risk.ipynb) from this directory and run it with pandas, NumPy, and Matplotlib. The six course CSVs are in [`data/`](data/). Edit the horizon, confidence level, fund list, and shock values in the example cells. See the [course brief](project-brief.pdf) for the project specification.
