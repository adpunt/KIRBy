"""Check the classifier sweep's saved reports through the Paper 3 ledger."""
from functools import cache
import json

import numpy as np
import pytest

from experiments.cliffs import cliff_classifier_sweep as sweep
from experiments.papers import check_moleculeace_files as files
from experiments.papers import paper3_results as ledger


KEY = 'cliff_classifier_sweep'
NAMES = sorted(ledger.MOLECULEACE_TARGETS)


def _validate(path, report, *, smoke=True):
    settings = dict(paper3_smoke=smoke, n_outer_folds=5,
                    paper3=dict(cliff_settings=str(sweep.S.SETTINGS_FILE)))
    ledger.validate_result(path, KEY, KEY, report, settings)


def _synthetic_inputs(directory):
    data = directory / 'moleculeace_benchmark'
    reps = directory / 'moleculeace_reps'
    data.mkdir(parents=True)
    reps.mkdir()
    index = np.arange(15)
    smiles = [f'synthetic_{i}' for i in index]
    labels = 3 * (index % 2)
    for name in NAMES:
        (data / f'{name}.csv').write_text(
            'smiles,y [pEC50/pKi],cliff_mol\n' +
            ''.join(f'{smiles[i]},{labels[i]},{i % 2}\n' for i in index))
        np.savez(reps / f'sim_{name}.npz', smiles=smiles, y=labels,
                 groups=index % 5, synthetic=index[:, None])
    # Model the preceding build step for these synthetic targets. Its
    # actual file validation has separate tests in test_papers_moleculeace_inputs.
    version = files.builder_id()
    inputs = sweep.saved.inputs(NAMES, data, reps)
    for name, key in inputs.items():
        (reps / f'sim_{name}.verified.sha256').write_text(sweep.saved.digest([version, key]))
    (directory / 'build_moleculeace.json').write_text(json.dumps(dict(
        targets=NAMES, n_targets=len(NAMES), builder=version, inputs=inputs)))
    return data, reps


@pytest.fixture(scope='module')
def reports(tmp_path_factory):
    """Run the real fold 0 sweep and retry one failed fit using synthetic predictions."""
    directory = tmp_path_factory.mktemp('pair_ledger') / 'comparisons'
    data, reps = _synthetic_inputs(directory)
    args = ['--data-dir', str(data), '--rep-dir', str(reps), '--output', str(directory),
            '--quiet']
    path = directory / f'{KEY}.json'
    calls = []

    def vector(model, train, y, test):
        calls.append(model)
        if len(calls) == 1:
            raise RuntimeError('synthetic fit failure')
        return np.zeros(len(test))

    # Identical synthetic predictions need the same metrics across classifiers.
    score = cache(sweep.CC.scores)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('KIRBY_CLIFF_SETTINGS', str(sweep.S.SETTINGS_FILE))
        patch.setenv('KIRBY_PAPER3_SMOKE', '1')
        patch.setattr(sweep, '_canonical_order', list)
        patch.setattr(sweep, '_combined_scaffolds', lambda smiles: np.arange(len(smiles)) % 5)
        patch.setattr(sweep.CP, '_fragment', lambda smiles: [('core', smiles)])
        patch.setattr(sweep.CC, 'fragment_fingerprints', lambda parts: np.ones((len(parts), 1)))
        patch.setattr(sweep.CC, 'fit_mmp_kernel_svm',
                      lambda train, test, y: (np.zeros(len(test['core'])), 1.0))
        patch.setattr(sweep.CC, 'fit_twin_network',
                      lambda x, train, y, test: np.zeros(len(test['i'])))
        patch.setattr(sweep.CC, 'fit_pair_vector_model', vector)
        patch.setattr(sweep.CC, 'scores',
                      lambda y, p, threshold: score(tuple(y), tuple(p), threshold))
        assert sweep.main(args) == 1
        failed = json.loads(path.read_bytes())
        before = len(calls)
        assert sweep.main(args) == 0
        assert calls[before:] == [calls[0]]
    return path, failed, json.loads(path.read_bytes())


def test_failed_attempt_and_recovered_report(reports):
    path, failed, report = reports
    assert failed['complete'] is False
    assert 'synthetic fit failure' in str(failed['per_target'][0]['errors'])
    with pytest.raises(ValueError):
        _validate(path, failed)
    with pytest.raises(ValueError):
        _validate(path, dict(failed, complete=True))
    assert report['complete'] is True
    assert report['axes'] == sweep._settings(sweep.S.read(sweep.S.SETTINGS_FILE))
    assert set(report['resumed']) == set(NAMES[1:]) | {'pooled'}
    assert {t['target'] for t in report['per_target']} == set(NAMES) | {'pooled'}
    _validate(path, report)
    with pytest.raises(ValueError):
        _validate(path, report, smoke=False)
    with pytest.raises(ValueError):
        _validate(path, dict(report, per_target=report['per_target'][:-1]))


def test_saved_report_requires_original_inputs(reports):
    path, _, report = reports
    csv = path.parent / 'moleculeace_benchmark' / f'{NAMES[0]}.csv'
    original = csv.read_text()
    try:
        csv.write_text(original.replace('synthetic_0,0,0', 'synthetic_0,3,0'))
        with pytest.raises(ValueError):
            _validate(path, report)
    finally:
        csv.write_text(original)
    npz = path.parent / 'moleculeace_reps' / f'sim_{NAMES[0]}.npz'
    missing = npz.rename(npz.with_suffix('.unavailable'))
    try:
        with pytest.raises(ValueError):
            _validate(path, report)
    finally:
        missing.rename(npz)
    _validate(path, report)


def test_classifier_requires_the_same_verified_build_as_the_worker(reports):
    path, _, report = reports
    marker = path.parent / 'moleculeace_reps' / f'sim_{NAMES[0]}.verified.sha256'
    original = marker.read_bytes()
    try:
        marker.write_bytes(b'0' * 64)
        with pytest.raises(ValueError, match='verification'):
            _validate(path, report)
    finally:
        marker.write_bytes(original)
    _validate(path, report)


@pytest.mark.parametrize('scope,omit_fit', [('per_target', True), ('per_target', False),
                                            ('pooled', False)])
def test_reject_resealed_partial_scores(reports, scope, omit_fit):
    path, _, report = reports
    targets = report['per_target'].copy()
    index = next(i for i, t in enumerate(targets) if t['pair_training_scope'] == scope)
    target = targets[index]
    scores = target['rows']
    sample = next(r for r in scores if r['classifier_kind'] == 'pair_vector'
                  and r['held_out_group'] == 'neither_seen')
    fields = ('fold', 'classifier_kind', 'model', 'representation', 'pair_input',
              'potency_cutoff_log_units', 'label_rule')
    if omit_fit:
        kept = [r for r in scores if any(r[k] != sample[k] for k in fields)]
        assert len(scores) - len(kept) == 3
    else:
        kept = [r for r in scores if r is not sample]
        assert len(scores) - len(kept) == 1
    unsigned = {k: v for k, v in target.items() if k != '_sha256'}
    targets[index] = sweep.saved.sealed(dict(unsigned, rows=kept))
    assert sweep.saved.intact(targets[index])
    with pytest.raises(ValueError):
        _validate(path, dict(report, per_target=targets))
