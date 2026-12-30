"""Paper 3 completion checks with synthetic saved results only."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE), str(HERE / 'experiments')]
from _papers_moleculeace_fixture import example_cutoffs
from experiments.noise import cliff_rules as cr
from experiments.papers import paper3_results as checks
from experiments.papers.plan import CHECKPOINT


def validate(path, key, data, *, smoke=True, name='synthetic', **options):
    settings = dict(paper3_smoke=smoke, n_outer_folds=5, paper3=options)
    checks.validate_result(path, name, key, data, settings)


@pytest.fixture
def metrics(tmp_path):
    from experiments.decided_grid import decided_models
    cfg = tmp_path / 'settings.json'
    cfg.write_text(json.dumps(dict(coefficients=['cosine', 'tanimoto'])))
    path = tmp_path / 'scores.jsonl'
    records = []
    for ds in CHECKPOINT:
        models = [m for m in decided_models(ds) if m != 'knn']
        hybrids = ['hybrid_bits', 'hybrid__distance1', 'hybrid__' + models[0],
                   *('hybrid_counts__' + m for m in models)]
        path.with_name(ds + '__counts.json').write_text(json.dumps({
            str(f): dict(hybrids=len(hybrids), single=1) for f in range(5)}))
        for fold, name in product(range(5), [*hybrids, 'ecfp4']):
            single = name == 'ecfp4'
            binary = single or name == 'hybrid_bits'
            for coef in ['cosine', 'tanimoto'] if binary else ['cosine']:
                common = dict(dataset=ds, fold=fold, hybrid=name, provenance_space=name,
                              n_features=4, coefficient=coef, n_training_molecules=80,
                              feature_kind='binary' if binary else 'continuous',
                              metrics_that_raised=None, provenance_single=single)
                records.append(dict(common, noise_condition=None, noise_level=None,
                                    repetition=None, knn_rho=.4, knn_neg_rmse=-1., modi=.4,
                                    patterson=-1., cliff_auroc=float('nan'), n_cliffs=0,
                                    violation_neg=-.3, bedroc=.8, diag_ecfp_agreement=.6))
                for condition, r in product(('outliers', 'gaussian'), range(2)):
                    full = condition == 'gaussian'
                    records.append(dict(common, noise_condition=condition, noise_level=1.,
                                        repetition=r, noise_detect_auroc=float('nan') if full else .7,
                                        noise_detect_defined=not full, noise_recovery=.2,
                                        noise_recovery_defined=True, corrupted_molecules=80 if full else 4))

    def check():
        path.write_text(''.join(json.dumps(s) + '\n' for s in records))
        validate(path, 'hybrid_metric_scores', None, smoke=False, metric_folds=5,
                 metric_repetitions=2, cliff_settings=str(cfg))
    return records, check


def test_every_requested_measurement(metrics):
    records, check = metrics
    check()
    last = records.pop()
    with pytest.raises(ValueError, match='missing scores'):
        check()
    records.extend([last, last])
    with pytest.raises(ValueError, match='duplicate'):
        check()
    del records[-6:]
    with pytest.raises(ValueError, match='coefficients'):
        check()
    del records[-5:]
    with pytest.raises(ValueError, match='Candidate count'):
        check()


def test_failed_metric_or_candidate(metrics, tmp_path):
    records, check = metrics
    records[0]['metrics_that_raised'] = {'knn_readacross': 'failed'}
    with pytest.raises(ValueError, match='Metric failed'):
        check()
    records[0]['metrics_that_raised'] = None
    (tmp_path / (CHECKPOINT[0] + '__refused.json')).write_text('{"fold 0":"missing"}')
    with pytest.raises(ValueError, match='Refusals'):
        check()


def test_opig_target_and_class_coverage(tmp_path):
    from experiments.cliffs import pair_checkpoints
    from experiments.opig_moleculeace_cliff_check import pool
    directory = tmp_path / 'moleculeace_benchmark'
    directory.mkdir()
    path = tmp_path / 'opig_moleculeace_cliff_check.json'
    cutoffs = example_cutoffs(.5)
    scores = [dict(fold=0, scope='per_fold', similarity=s, gap=g, similarity_used_labels=False,
                   both=2, ours_only=1, theirs_only=1, neither=4, n_molecules=8, n_theirs=3,
                   n_ours=3, n_cliff_molecules_ours=3, matthews_correlation=7/15,
                   n_cliff_pairs_ours=2, n_similar_pairs=5, gap_cutoff_label_units=cutoffs.get(g, 1.),
                   recall_of_their_cliffs=2/3, share_of_ours_in_theirs=2/3)
              for s, need in cr.SIMILARITY_NEEDS.items() if need == 'smiles' for g in cr.GAP_CRITERIA]
    targets = [dict(target=t, n_molecules=10, scope='per_fold', rows=scores, per_fold=[
        dict(fold=0, scope='per_fold', target=t, n_molecules=8, n_cliff_molecules_moleculeace=3,
             n_unique_smiles=8, label_median_absolute_deviation=.5,
             errors={}, rows=scores)]) for t in sorted(checks.MOLECULEACE_TARGETS)]
    key = 'opig_moleculeace_cliff_check'
    data = dict(n_targets=30, targets_failed=[], gap_comparison='>=', named_only=False,
                scope='per_fold', per_target=targets, pooled=pool(targets))
    for t in targets:
        source = directory / (t['target'] + '.csv')
        source.write_text(t['target'])
        t['_moleculeace_input'] = pair_checkpoints._file(source)
    validate(path, key, data)
    # Four pairs are possible here, but the other gaps use five for this same similarity rule.
    scores[0]['n_similar_pairs'] = 4
    with pytest.raises(ValueError, match='pair counts'):
        validate(path, key, data)
    scores[0]['n_similar_pairs'] = 5
    for field in ('matthews_correlation', 'share_of_ours_in_theirs', 'recall_of_their_cliffs'):
        original = scores[0].pop(field)
        with pytest.raises(ValueError, match=field):
            validate(path, key, data)
        scores[0][field] = 0.0
        with pytest.raises(ValueError, match=field):
            validate(path, key, data)
        scores[0][field] = original
    for field in ('matthews_correlation_pooled', 'matthews_correlation_per_target_median', 'both'):
        changed = [dict(data['pooled'][0], **{field: 10}), *data['pooled'][1:]]
        with pytest.raises(ValueError, match='MoleculeACE summary'):
            validate(path, key, dict(data, pooled=changed))
    source.write_text('changed')
    with pytest.raises(ValueError, match='MoleculeACE CSV'):
        validate(path, key, data)
    source.write_text(targets[-1]['target'])
    del targets[-1]['_moleculeace_input']
    with pytest.raises(ValueError, match='MoleculeACE CSV'):
        validate(path, key, data)
    targets[-1]['_moleculeace_input'] = pair_checkpoints._file(source)
    for replacement in (targets[0], dict(target='CHEMBL99999_Ki')):
        with pytest.raises(ValueError, match='distinct'):
            validate(path, key, dict(data, per_target=targets[:-1] + [replacement]))
    with pytest.raises(ValueError, match='inclusive'):
        validate(path, key, dict(data, gap_comparison='>'))
    with pytest.raises(ValueError, match='Missing scores'):
        validate(path, key, data, smoke=False)
    scores[0]['both'] = 1
    with pytest.raises(ValueError, match='classes'):
        validate(path, key, data)
    scores.pop()
    with pytest.raises(ValueError, match='definitions'):
        validate(path, key, data)


def test_cliff_metadata_and_saved_masks(tmp_path):
    name = 'synthetic'
    path = tmp_path / (name + '.json')
    meta = dict(dataset=name, folds_run=[0], gap_comparison='>=', definition_scopes_run=['per_fold'])
    data = dict(meta=meta, rows=[dict(key='x', fold=0, definition_scope='per_fold')])
    for suffix, field in [('molecule_flags', 'flags'), ('cliff_pairs', 'pairs')]:
        saved = tmp_path / f'{name}__{suffix}.npz'
        content = {'0|per_fold|keys': ['x'], '0|per_fold|' + field: [1]}
        np.savez(saved, gap_comparison='>=', **content)
    validate(path, 'cliff_sets', data)
    np.savez(saved, gap_comparison='>', **content)
    with pytest.raises(ValueError, match='inclusive'):
        validate(path, 'cliff_sets', data)
    meta.update(n_rows=1, n_pair_comparisons=0)
    (tmp_path / 'synthetic__pair_agreement.jsonl').write_text('')
    (tmp_path / 'synthetic__rows.jsonl').write_text(json.dumps(
        dict(dataset=name, fold=0, definition_scope='per_fold')))
    validate(path, 'definition_agreement', dict(meta=meta))
    validate(path, 'cliff_aware_cleanup', dict(meta=meta))
    with pytest.raises(ValueError, match='inclusive'):
        validate(path, 'cliff_aware_cleanup', dict(meta=dict(meta, gap_comparison='>')))
    meta['n_rows'] += 1
    with pytest.raises(ValueError, match='Incomplete'):
        validate(path, 'definition_agreement', dict(meta=meta))


def test_chembl_inclusive_counts():
    data = {key: dict(condition_suffix=key, n_mmps=n, n_acs=ac, results={'fit': 1},
                      n_folds_with_failed_search=0, per_fold_selection=[dict(fold=0)])
            for key, (n, ac) in checks.CHEMBL_PAIRS.items()}
    with pytest.raises(ValueError, match='registered task'):
        validate('.', 'opig_activity_cliff_qsar', data)
    data['d2']['n_acs'] = 456
    with pytest.raises(ValueError, match='inclusive'):
        validate('.', 'opig_activity_cliff_qsar', data)


@pytest.mark.parametrize('key', ['s01', 's02', 's05', 's08', 's10'])
def test_similarity_folds_and_errors(key):
    measurement = {'s01': 'reps', 's02': 'comparisons', 's05': 'arms',
                   's08': 'prediction', 's10': 'arms'}[key]
    fold = {'fold': 0, measurement: {'view': {}}}
    data = dict(prediction_task='synthetic', n_outer_folds=5)
    if key in ('s05', 's10'):
        data['per_fold'] = {'0': fold}
    else:
        data['folds'] = [fold]
    if key == 's10':
        data = dict(dataset='synthetic', results=data)
    options = {}
    if key in ('s05', 's10'):
        from experiments.papers import similarity_settings
        options = dict(s05_selection='training', importance_exponent=0.5, weight_convention='sum1')
        data['paper3_settings'] = dict(similarity_settings.environment(options, 'synthetic', key),
                                       KIRBY_PAPER3_SMOKE='1')
        with pytest.raises(ValueError, match='changed settings'):
            validate('.', key, dict(data, paper3_settings={}), **options)
    validate('.', key, data, **options)
    with pytest.raises(ValueError, match='Incomplete|KIRBY_PAPER3_SMOKE'):
        validate('.', key, data, smoke=False, **options)
    fold['selection_error'] = 'failed'
    with pytest.raises(ValueError, match='Failed'):
        validate('.', key, data, **options)


def test_similarity_summary():
    data = dict(per_dataset={'synthetic': {'rows_by_input': {'s02': ['distance']}}},
                table=[dict(dataset='synthetic')])
    validate('.', 's09', data)
    with pytest.raises(ValueError, match='summary'):
        validate('.', 's09', dict(data, table=[dict(dataset='other')]))
