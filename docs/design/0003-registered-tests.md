# ADR 0003: Registered tests

**Decision.** Every hypothesis test is one-sided, and Newey-West t-statistics are compared with a
Student t on T - 1 degrees of freedom. Benjamini-Yekutieli FDR at q = 0.05 is the primary
correction; Benjamini-Hochberg and a one-sided, HAC-studentised Romano-Wolf stepdown are
secondary. All of these settings live in `csa.registered.REGISTERED`, and pipeline code reads them
from there.

**Why.** The size study (`results/size_prereg.csv`) shows the normal reference over-rejects in short
samples and the t reference is closer to nominal. Benjamini-Yekutieli is valid under any
dependence between anomalies, and the power study (`results/power_prereg.csv`) shows it keeps the
false discovery rate at or below 5% from 120 months up. One source of settings stops the code
drifting from the pre-registration.

**Trade-off.** Benjamini-Yekutieli has less power than Benjamini-Hochberg. Estimator defaults stay
two-sided and normal for general use, so a caller that ignores `REGISTERED` gets a different test.

**Rejected.** Benjamini-Hochberg as primary (only guaranteed under positive dependence); a normal
reference (liberal below about 120 months).
