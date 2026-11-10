"""Persist successful experiment handoffs without claiming full Phase 1 complete."""
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import json
from pathlib import Path
import re

from .runtime import write_json


def record_success(root, out, summary, job_id):
    if summary.get('status') != 'individual_knockouts_validated' or not summary.get('all_checks_passed'):
        raise ValueError('Cannot record successful validation without passed checks')
    relative = str(out.relative_to(root))
    now = datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(timespec='seconds')
    lock = root / 'project-tracking/.knockout-record.lock'
    with lock.open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        tracker = root / 'project-tracking/PROGRESS_TRACKER.md'
        text = tracker.read_text()
        marker = f'<!-- knockout-result:{relative} -->'
        activity = (f'Individual-knockout job {job_id} completed: {summary["sample_size"]} features validated; '
                    f'no-op, repeat, independent-patch, restoration, and hook-cleanup checks passed. '
                    f'Results: `{relative}/REPORT.md`. Joint circuit masking remains pending.')
        text = re.sub(r'^\*\*Current activity:\*\*.*$', lambda _: '**Current activity:** '+activity+'  ', text, count=1, flags=re.M)
        text = re.sub(r'^\*\*Last updated:\*\*.*$', lambda _: '**Last updated:** '+now+' (automatic experiment handoff)  ', text, count=1, flags=re.M)
        text = text.replace('Interventions and training have not yet run.',
                            'Individual knockouts validated on one exploratory prompt; joint masking, pilot collection, and training remain pending.')
        if marker not in text:
            entry = (f'## {now[:10]} — Individual-knockout job {job_id}: completed\n\n'
                f'{marker}\n\n'
                f'- **Recorded automatically by the runner at:** {now}.\n'
                f'- **Results:** [{relative}/REPORT.md](../{relative}/REPORT.md); CSV/JSONL, raw logits, sanity checks, source snapshot and environment in the same run.\n'
                f'- **Validated coverage:** {summary["sample_size"]} sampled features / {summary["candidate_universe_size"]} graph candidates.\n'
                f'- **Baseline:** target {summary["target_id"]}, fixed competitor {summary["competitor_id"]}, margin {summary["baseline_margin"]:.6f}.\n'
                f'- **Checks:** All passed; maximum within-run full-logit discrepancy {summary["max_within_run_check_error"]:.8g}.\n'
                f'- **Signed effects:** {summary["positive_raw_changes"]} positive, {summary["negative_raw_changes"]} negative, {summary["zero_raw_changes"]} zero at recorded precision.\n'
                f'- **Cost:** Mean knockout {summary["mean_knockout_seconds"]:.4f}s; measurement loop {summary["measurement_loop_seconds"]:.2f}s, including controls and disk writes.\n'
                '- **Scientific limits:** Nonuniform one-prompt diagnostic subset; graph attributes Paris alone, labels use fixed target-versus-competitor margin. No matched-target ranking benchmark or pilot claim.\n'
                '- **Phase state:** Individual-knockout milestone validated. Phase 1 remains in progress because D07 joint circuit-mask checks are not implemented.\n'
                '- **Next step:** Review the saved table, settle D07, and validate all-kept/selected joint masks before claiming full Phase 1 completion.\n\n')
            if '## Template for the next session' in text:
                text = text.replace('## Template for the next session', entry+'## Template for the next session', 1)
            else:
                text += '\n'+entry
        tracker.write_text(text)
        por = root / 'project-tracking/PLAN_OF_RECORD.md'
        text = por.read_text()
        text = re.sub(r'^- \*\*Status:\*\*.*$', '- **Status:** First graph and individual-knockout sanity checks validated on one prompt; Phase 1 remains in progress pending joint circuit masking.', text, count=1, flags=re.M)
        text = text.replace('**Authorized for individual knockouts:**', '**Runtime-validated for this prompt:**', 1)
        text = text.replace('**Authorized for this prompt:**', '**Runtime-validated for this prompt:**', 1)
        # Keep the historical pending decision and append its observed outcome.
        if marker not in text:
            entry = (f'{marker}\n\n'
                f'| {now[:10]} | D02–D04 individual-knockout result | Validated for one prompt | Job {job_id}: {summary["sample_size"]} sampled decoder knockouts passed declared no-op/repeat/independent-patch/restoration checks. Fixed target {summary["target_id"]} versus competitor {summary["competitor_id"]}; signed raw and normalized effects plus magnitude targets saved in `{relative}`. D07 and full Phase 1 remain open. |\n\n')
            if 'When a D-item is settled' in text:
                text = text.replace('When a D-item is settled',entry+'When a D-item is settled',1)
            else:
                text += '\n'+entry
        por.write_text(text)
        write_json(root / 'artifacts/first-knockouts/latest.json', {'run_dir': relative, 'job_id': job_id,
                    'recorded_at': now, 'summary': summary})
        write_json(out / 'record_update.json', {'status': 'updated', 'recorded_at': now})
