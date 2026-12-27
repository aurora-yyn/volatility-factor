# Changes from 418dcfd

This release aligns the replication with the corrected author proof. To reproduce
the earlier release, use Git commit `418dcfd`.

- Correct the forecast timing for overlapping targets. Both the rolling estimation and
  DMSPE validation use only completed outcomes. This changes the 5- and 22-day
  forecast samples, some model rankings, and the associated accuracy comparisons.
- Freeze the return quantiles, eligibility and zero replacement at the end of the
  initial sample. Regenerate the five daily partial variance panels. Use the same
  initial-period rule for the log(CC) check in Appendix D.
- Apply one-sided HAC inference, preserve regime spacing, and share stock-level
  combinations between covariance and correlation specifications.
- Refresh forecast comparisons, confidence sets, yearly and regime plots, and
  supplementary forecast results. Keep the two industry correlation definitions distinct.
- Centralize forecast generation in step 1. Subsequent scripts read the supplied or
  regenerated forecasts. The common evaluation schema is documented in the README.
