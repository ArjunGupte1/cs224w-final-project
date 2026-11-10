# Durable first-graph runs

Each run gets its own directory, e.g. `20261109T235900-0800-france/`.
Planned outputs: `config.resolved.json`, `environment/`, `baseline.json`,
`graph.pt`, `graph_files/`, `summary.json`, and `run.log`.
A run is successful only after serialization/reload and graph checks pass.
Failed runs should retain status and diagnostic logs. Generated run directories
are excluded from Git. No runs exist yet.
