"""Finite numerical checks and checkpoint-aligned log recovery (release v1)."""
import hashlib
import json
import math
from pathlib import Path
import torch


def finite_errors(cached, parallel, target=None):
    for name, value in [('cached', cached), ('parallel', parallel)]:
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite '+name+' logits')
    denominator = parallel.double().norm().item()
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError('Invalid relative-error denominator')
    # Preserve original FP32 diagnostic arithmetic; double norm above is a guard only.
    difference = cached-parallel
    errors = [difference.abs().max().item(), (difference.norm()/parallel.norm()).item(), 0.]
    if target is not None:
        errors[2] = abs(torch.nn.functional.cross_entropy(cached[None], target).item()
                        - torch.nn.functional.cross_entropy(parallel[None], target).item())
    if not all(math.isfinite(x) for x in errors):
        raise ValueError('Nonfinite numerical diagnostic')
    return errors


def reconcile_metrics(path, restored_step):
    """Archive original bytes; canonical log must contain exactly 1..restored_step.

    Conflicting duplicate records at/before checkpoint are ambiguous and block
    recovery. Exact duplicate rows can be collapsed. All later updates represent
    replayed compute, never additional optimizer progress. Truncated final row is
    recoverable only when a full checkpoint-aligned prefix remains.
    """
    path = Path(path)
    raw = path.read_bytes() if path.exists() else b''
    rows = {}; replay = []; invalid_tail = False
    lines = raw.splitlines()
    for index, line in enumerate(lines):
        try:
            row = json.loads(line); step = row['step']
            assert isinstance(step, int) and step > 0
        except (ValueError, KeyError, AssertionError):
            if index != len(lines)-1: raise ValueError('Malformed interior metric record')
            invalid_tail = True; continue
        if step > restored_step:
            replay.append(step); continue
        if step in rows and rows[step] != row:
            raise ValueError('Conflicting checkpoint-prefix duplicate at step '+str(step))
        rows[step] = row
    if sorted(rows) != list(range(1, restored_step+1)):
        raise ValueError('Missing checkpoint-prefix update records')
    canonical = ''.join(json.dumps(rows[i])+'\n' for i in range(1, restored_step+1)).encode()
    digest = hashlib.sha256(raw).hexdigest()
    evidence = {'restored_step': restored_step, 'prior_log_sha256': digest,
                'replayed_update_records': replay, 'truncated_tail': invalid_tail,
                'canonical_records': restored_step}
    if raw != canonical:
        archive = path.parent/'recovery-evidence'; archive.mkdir(exist_ok=True)
        saved = archive/('metrics-'+digest+'.jsonl')
        if saved.exists(): assert saved.read_bytes() == raw
        else: saved.write_bytes(raw)
        (archive/('reconciliation-'+digest+'.json')).write_text(json.dumps(evidence,indent=2)+'\n')
        temp = path.with_suffix('.reconciled.tmp'); temp.write_bytes(canonical); temp.replace(path)
    return evidence
