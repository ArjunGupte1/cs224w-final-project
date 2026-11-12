# Environment records

Timestamped directories preserve setup logs, exit codes, dependency checks,
resolved package freezes, and preflight reports. These records are versioned
alongside the other experiment artifacts for the project handoff. The actual
virtual environment and checkpoint cache remain outside the repository.

A package install is complete only when its `exit-code.txt` is zero and
`pip-check.txt` and `requirements.freeze.txt` exist. A preflight result can
still fail because checkpoint access or GPU runtime checks are outstanding.
