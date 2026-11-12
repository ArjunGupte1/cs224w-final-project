# First-graph implementation

- `runtime.py`: configuration checks, exact checkpoint loading, source hashes.
- `extract.py`: baseline/token validation, attribution, serialization and export.
- `inspect_graph.py`: node alignment, finite signed edges, target and DAG checks.

Entry points and execution instructions: `docs/FIRST_GRAPH_RUNBOOK.md`.
The environment and synthetic graph checks pass. Real-model execution is
pending Gemma account access and an allocated GPU.
