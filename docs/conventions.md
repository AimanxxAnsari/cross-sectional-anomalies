# Units and conventions

This is the one place where units and conventions are fixed for the whole repository.

* **Frequency.** Anomaly returns are monthly. Every estimator takes the number of periods per year
  as an explicit argument (`periods_per_year=12` for monthly data). Nothing assumes 252 trading days.
* **Returns.** Simple monthly returns in decimals (0.01 is 1%), unless a name says `log_`.
* **Annualisation.** Means scale by `periods_per_year`, volatilities by its square root. Sharpe ratios
  are reported per period and annualised, and the label always says which.
* **Dates.** Month-end timestamps. A return dated month t is earned during month t.
* **Holdout.** January 2024 to December 2025 is sealed. See `docs/design/` for how the lock works.
* **Randomness.** Every simulation and bootstrap takes a seed or a `numpy.random.Generator`.
