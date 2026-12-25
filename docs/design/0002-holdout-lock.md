# ADR 0002: Holdout lock as two functions

**Decision.** `load_returns` can never return a month from January 2024 on. The holdout is only
reachable through `load_holdout_returns(reason=...)`, which writes an audit log line (time,
reason, git commit, dirty-tree flag, file sha256, months) before returning anything, and fails if
the log cannot be written. Months after December 2025 are never returned, even on unlock. The
boundary is a module constant, not a parameter.

**Why.** A flag on one function is easy to pass by accident. A separate, logged function makes
every look at the holdout deliberate and visible. Dropping later months stops them being used as
extra tuning data.

**Trade-off.** The data is public, so the seal is procedural, not cryptographic. The guarantee is
the order of commits.

**Rejected.** An `unlock=True` argument; encrypting the holdout months.
