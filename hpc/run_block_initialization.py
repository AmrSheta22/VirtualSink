"""Run only the approved -4/-2 initialization arms from fresh pretrained weights."""
import argparse
import json
import os
from pathlib import Path

import torch

from run_block_memory import check_pretrained, check_source, emit, pilot, save_json
from virtualsink.uptraining.data import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--memory-bias', type=float, choices=(-4., -2.), required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('requires Slurm GPU allocation')
    check_source(args.root)
    plan = json.loads((args.root / 'plan.json').read_text())
    data = Path(plan['data'])
    if sha256(data / 'manifest.json') != plan['data_manifest_sha256']:
        raise ValueError('document corpus manifest changed')
    if sha256(args.root / 'gate.json') != plan['prior_gate_sha256']:
        raise ValueError('prior GPU gate identity changed')
    manifest = json.loads((data / 'manifest.json').read_text())
    check_pretrained(manifest)
    label = 'bias4' if args.memory_bias == -4. else 'bias2'
    destination = args.root / label
    destination.mkdir(exist_ok=False)
    gate = json.loads((args.root / 'gate.json').read_text())
    if gate['status'] != 'passed' or gate['job'] != '217401':
        raise ValueError('requires the verified reference architecture gate')
    save_json(destination / 'gate.json', gate)
    emit('initialization_training_start', memory_bias=args.memory_bias, null_bias=-8.,
         model=manifest['model'], seed=1729, steps=128, fresh_pretrained=True)
    pilot(destination, data, manifest, 'block', 128, memory_bias=args.memory_bias, detailed=True)


if __name__ == '__main__':
    main()
