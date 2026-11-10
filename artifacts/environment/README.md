# Environment records

Timestamped directories preserve setup logs, exit codes, dependency checks,
resolved package freezes, and preflight reports. Generated directories are
ignored by Git; keep these records in home with saved results.

A package install is complete only when its `exit-code.txt` is zero and
`pip-check.txt` and `requirements.freeze.txt` exist. A preflight result can
still fail because checkpoint access or GPU runtime checks are outstanding.
