# Learning to Prune Attribution Graphs

CS224W project: Arjun Gupte, Mridul Agarwal, and Sarthak Mangla.

Current milestone: produce one saved, inspectable attribution graph with
Gemma-2-2B base and GemmaScope per-layer transcoders through circuit-tracer.

Start with [the first-graph implementation plan](docs/FIRST_GRAPH_PLAN.md)
and [the execution runbook](docs/FIRST_GRAPH_RUNBOOK.md).
Scientific scope and decisions live in [the plan of record](project-tracking/PLAN_OF_RECORD.md);
observed progress lives in [the tracker](project-tracking/PROGRESS_TRACKER.md).

## Storage

| Location | Purpose |
| --- | --- |
| `configs/` | Small, versioned experiment specifications |
| `data/prompts/` | Exact prompt text and provenance |
| `src/ag_pruning/` | Future model loading, extraction, export, and inspection modules |
| `scripts/` | Environment setup and future command entry points |
| `scripts/slurm/` | Future GPU job wrappers |
| `artifacts/first-graph/<run-id>/` | Durable raw graph, visualization, metadata, and logs; ignored by Git |
| `docs/` | Runbooks and implementation plans |
| `project-tracking/` | Decisions, progress, and handoffs |

Home root: `/home/users/arjgupte/year1/autumn/cs224w/final-project/`.
Scratch root: `/scratch/users/arjgupte/year1/autumn/cs224w/final-project/`.
Scratch contains `envs/`, `cache/`, `downloads/`, `tmp/`, and `runs/`.
These roots mirror the hierarchy below `/home/users/arjgupte` and
`/scratch/users/arjgupte`. Scratch is disposable; preserve successful first-graph
outputs and environment manifests in home. Future bulk datasets need a separate
storage decision once sizes are measured.

Run `source scripts/env.sh` from the project directory to configure paths.
See [environment setup and authentication](docs/ENVIRONMENT.md) for installation
and preflight commands. This folder is not currently a Git checkout;
ignore rules take effect when it becomes one.

Current experiment: [individual-knockout protocol](docs/FIRST_KNOCKOUT_PROTOCOL.md).
Run it inside a Slurm GPU allocation with `python scripts/first_knockouts.py`,
or submit `sbatch scripts/slurm/first_knockouts.sbatch` after checking no copy is active.
