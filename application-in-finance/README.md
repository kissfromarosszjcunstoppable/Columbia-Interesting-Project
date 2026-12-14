# Application in Finance

IEOR 4500 coursework on trade execution, portfolio construction, and return prediction. The team reports record the individual contributions.

| Project | Approach | Files |
| --- | --- | --- |
| 1. Trade liquidation | Uses dynamic programming to schedule stock sales when past orders affect current fill rates. | [Report and code excerpts](reports/project-1-liquidation.pdf) |
| 2. Portfolio optimization | Compares covariance-based and PCA factor models for long-only portfolio allocation using CVXPY. | [Report and code excerpts](reports/project-2-portfolio-optimization.pdf) |
| 4. Gradient-based optimization | Uses gradient descent to solve a portfolio allocation problem with a higher-moment risk penalty. | [Report and code excerpts](reports/project-4-gradient-based-optimization.pdf) |
| 5. Clustering and trading | Clusters assets, compares return forecasts, optimizes weights with cluster and turnover constraints, and uses dynamic programming for multi-day trading. | [Notebook](clustering-and-trading.ipynb) · [Report](reports/project-5-clustering-and-trading.pdf) |

Project 5 uses NumPy, pandas, SciPy, scikit-learn, statsmodels, Matplotlib, seaborn, and yfinance. Run its cells in order. The notebook downloads historical prices at runtime.
