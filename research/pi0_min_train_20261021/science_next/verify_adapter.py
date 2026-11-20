"""CPU real-input equivalence and label-leakage negative checks, no model load."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from research.pi0_min_train_20261021.core import Input, Processor, CAMERAS, load_tokenizer, read, sha
from .adapter import observation_batch, physical_chunk


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--tokenizer-root', required=True)
    p.add_argument('--tokenizer-lock', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    source = Input(a.input)
    tokenizer = load_tokenizer(a.tokenizer_root, read(a.tokenizer_lock))
    stats = source.manifest['stats']; old = Processor(stats, tokenizer)
    checks = []
    for cursor in range(3):
        training_raw = source.raw(cursor)
        raw = {k: training_raw[k] for k in (*CAMERAS, 'observation.state')}
        actual, expected = observation_batch(raw, stats, tokenizer), old(training_raw)
        assert set(actual) == set(expected) - {'action', 'action_is_pad'}
        assert all(torch.equal(v, expected[k]) for k, v in actual.items())
        try: observation_batch(training_raw, stats, tokenizer)
        except ValueError: pass
        else: raise AssertionError('Expert labels accepted at serving boundary')
        checks.append(dict(anchor=source.manifest['anchors'][cursor], observations_exact=True, labels_rejected=True))
    physical = np.zeros((1, 16, 2), np.float32)
    mean, std = np.asarray(stats['action']['mean'],np.float32), np.asarray(stats['action']['std'],np.float32)
    reconstructed = physical_chunk((physical-mean)/std, stats)
    assert np.allclose(reconstructed, physical[0], rtol=0, atol=1e-7)
    for bad in (np.zeros((1,16,32)), np.full((1,16,2), np.nan)):
        try: physical_chunk(bad, stats)
        except ValueError: pass
        else: raise AssertionError('Bad action ABI accepted')
    result = dict(status='CPU_OBSERVATION_AND_ACTION_ADAPTER_PASS', checks=checks,
        action_roundtrip_atol=1e-7, wrong_dimension_and_nonfinite_rejected=True,
        actual_model_loads=0, actual_native_steps=0, actual_optimizer_updates=0,
        input_sha256=sha(Path(a.input)/'INPUT.json'),
        adapter_sha256=sha(Path(__file__).with_name('adapter.py')),
        limitation='Real raw engineering inputs only; formal dataset, live neural inference and native evaluator NOT_RUN')
    with Path(a.output).open('x',encoding='utf8') as out: json.dump(result,out,indent=2)
    print(json.dumps(result))

if __name__ == '__main__': main()
