# Individual-knockout validation runs

Each unique run stores immutable input/config/source references, baseline and
fixed competitor, sanity checks, all final-position logits, selected features,
CSV/JSONL effect measurements, timing/memory, summary, and a Markdown report.
Only a run with `individual_knockouts_validated` status has passed this protocol.
A successful run does not complete the joint circuit-mask requirement.
