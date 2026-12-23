"""Check pretraining inputs before a claim and before accepting a result."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

# The two piles of pretraining molecules, by the field name they sit under in
# RUN_SETTINGS.json. No molecule count here on purpose. A list's length is
# whatever its own build produced: the downloaded file, minus the molecules of
# the eleven prediction tasks, minus the ones RDKit could not read. Checking it
# against a published paper's number (2,084,472 from SELFormer on ChEMBL v30)
# could only pass by coincidence, because the exclusions are hers and the
# download is a later ChEMBL. `manifest` below checks the list against the count
# its builder recorded instead, which is what catches a truncated, reordered or
# half-written file -- the thing that actually goes wrong.
CORPORA = ('chembl', 'chembl_zinc15')
CORPUS = {'chembl_activity': 'chembl', 'hidden_features': 'chembl',
          'rdkit_descriptors': 'chembl_zinc15',
          'rdkit_functional_groups': 'chembl_zinc15'}
FRACTIONS = [0.15, 0.30, 0.60]
SIZES = [256, 128, 64]
RESULT_SCHEMA = 'pretraining_on_hybrid_input_2026_12_16'
PREVIOUS_FINE_TUNING_SCHEMA = 'pretraining_on_hybrid_input_two_rates_2026_12_17'
FINE_TUNING_SCHEMA = 'pretraining_on_hybrid_input_two_rates_history_2026_12_18'
# Asked about 0.001 and 0.0001, Adelaide wrote "Sure test both learning rates".
# She answered "sure" to 256 samples per batch and to 20 epochs of patience.
FINE_TUNING_RATES = (0.001, 0.0001)
FINE_TUNING_BATCH_SIZE = 256
FINE_TUNING_PATIENCE = 20
LOSSES = dict(chembl_activity='mean_squared_error', rdkit_descriptors='mean_squared_error',
              rdkit_functional_groups='binary_cross_entropy')


def result_schema(training_options):
    """The standalone server test can still read and write a single rate."""
    further = training_options.get('further_training') if isinstance(training_options, dict) else None
    if isinstance(further, dict) and 'learning_rates' in further:
        return FINE_TUNING_SCHEMA
    return RESULT_SCHEMA


def defaults():
    # Adelaide, 17 December 2026, on standardizing continuous features
    # throughout and preserving binary features: "I think this is a good rule".
    # Adelaide answered "yep" to MSE for ChEMBL activity, no frozen layers
    # and both learning rates for the matched fit from scratch.
    # She approved MSE on training-standardized descriptors and binary
    # cross-entropy for functional group presence.
    return dict(molecule_lists=dict.fromkeys(CORPORA), losses=LOSSES.copy(),
                standardize_features=True,
                further_training=dict(learning_rates=list(FINE_TUNING_RATES),
                                      batch_size=FINE_TUNING_BATCH_SIZE, patience=FINE_TUNING_PATIENCE,
                                      frozen_layers=0, compare_from_scratch=True))


def digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def exclusions(path):
    """Check the union against all eleven per-task lists before building."""
    from experiments.papers.plan import PRETRAINING_DATASETS
    path = Path(path)
    record = json.loads((path.parent / 'eleven_datasets.record.json').read_text())
    tasks = record['datasets']
    if set(tasks) != set(PRETRAINING_DATASETS):
        raise ValueError('Expected exclusions for all eleven prediction tasks')
    union = set()
    for task, counts in tasks.items():
        keys = set((path.parent / (task + '.inchikeys.txt')).read_text().splitlines())
        if (not keys or '' in keys or len(keys) != counts['unique_inchikeys']
                or counts['smiles_rdkit_could_not_read'] != 0
                or counts['inchikeys'] != counts['molecules_loaded']):
            raise ValueError(f'Incomplete exclusion keys for {task}')
        if task == 'qm9':
            from experiments.papers.qm9_structures import exclusion_keys
            if keys != exclusion_keys():
                raise ValueError('QM9 exclusion list differs from the corrected structures. '
                                 'Rebuild the exclusions and both pretraining lists.')
        union.update(keys)
    if (set(path.read_text().splitlines()) != union
            or record['unique_inchikeys_across_all'] != len(union)):
        raise ValueError('Exclusion list differs from the eleven prediction tasks')
    return union


def check_further_training(training, *, ledger):
    """Only standalone tests accept the earlier single learning rate."""
    field = 'pretraining.further_training'
    if not isinstance(training, dict):
        raise ValueError(f'{field} needs both learning rates, batch size and patience')
    if ledger or 'learning_rates' in training:
        rates = training.get('learning_rates')
        if (not isinstance(rates, list) or len(rates) != len(FINE_TUNING_RATES)
                or any(type(v) is not float for v in rates)
                or sorted(rates) != sorted(FINE_TUNING_RATES)):
            raise ValueError(f'{field}.learning_rates needs 0.001 and 0.0001')
        if training.get('batch_size') != FINE_TUNING_BATCH_SIZE:
            raise ValueError(f'{field}.batch_size must be {FINE_TUNING_BATCH_SIZE} samples')
        if training.get('patience') != FINE_TUNING_PATIENCE:
            raise ValueError(f'{field}.patience must be {FINE_TUNING_PATIENCE} epochs')
        if type(training.get('frozen_layers')) is not int or training['frozen_layers'] != 0:
            raise ValueError(f'{field}.frozen_layers must be 0')
        if training.get('compare_from_scratch') is not True:
            raise ValueError(f'{field}.compare_from_scratch must be true')
        keys = {'learning_rates', 'batch_size', 'patience', 'frozen_layers', 'compare_from_scratch'}
    else:
        rate = training.get('learning_rate')
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f'Invalid {field}.learning_rate')
        keys = {'learning_rate', 'batch_size', 'patience'}
    if set(training) != keys:
        raise ValueError(f'{field} requires exactly {sorted(keys)}')
    for key in ('batch_size', 'patience'):
        if type(training[key]) is not int or training[key] < 1:
            raise ValueError(f'Invalid {field}.{key}')


def options(pt, objective, *, ledger=False):
    if (pt.get('model') != 'dnn' or pt.get('hidden_sizes') != SIZES
            or pt.get('fractions_hidden') != FRACTIONS):
        raise ValueError('Check DNN sizes and all three fractions hidden')
    scaled = pt.get('standardize_features')
    if scaled is not True:
        raise ValueError('pretraining.standardize_features must be true')
    training = pt.get('further_training')
    check_further_training(training, ledger=ledger)
    loss = 'hidden_entries_only'
    if objective != 'hidden_features':
        loss = pt['losses'].get(objective)
        if (ledger or 'learning_rates' in training) and loss != LOSSES[objective]:
            raise ValueError(f'pretraining.losses.{objective} must be {LOSSES[objective]}')
        if loss != 'mean_squared_error' and not (
                objective == 'rdkit_functional_groups' and loss == 'binary_cross_entropy'):
            raise ValueError(f'Check pretraining.losses.{objective}')
    return dict(loss=loss, standardize_features=scaled, further_training=training)


def molecule_path(pt, objective):
    code = CORPUS[objective]
    path = (pt.get('molecule_lists') or {}).get(code)
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f'pretraining.molecule_lists.{code} is missing')
    return Path(path)


@lru_cache(maxsize=64)
def _digest(path, signature):
    return digest(path)


def checked_digest(path):
    stat = path.stat()
    return _digest(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                          stat.st_ctime_ns))


def manifest(path, objective):
    from experiments.papers.plan import PRETRAINING_DATASETS
    code = CORPUS[objective]
    record = json.loads(Path(str(path) + '.build.json').read_text())
    counts = ('molecules_in_fixed_list', 'molecules_in_downloaded_file',
              'molecules_removed_by_exclusion', 'molecules_rdkit_could_not_read',
              'inchikeys_in_exclusion_list')
    if (any(type(record[k]) is not int or record[k] < 0 for k in counts)
            or record['corpus'] != code or record['molecules_in_fixed_list'] <= 0
            or sorted(record['excluded_tasks']) != sorted(PRETRAINING_DATASETS)
            or record['inchikeys_in_exclusion_list'] <= 0 or not record['source']
            or record['molecules_in_downloaded_file'] != record['molecules_in_fixed_list']
            + record['molecules_removed_by_exclusion'] + record['molecules_rdkit_could_not_read']):
        raise ValueError(f'Check {code} molecule count and exclusions')
    if checked_digest(Path(record['exclusion_list'])) != record['exclusion_sha256']:
        raise ValueError('Exclusion list changed after the build')
    if checked_digest(path) != record['molecules_sha256']:
        raise ValueError('Molecule list changed after the build')
    if objective == 'chembl_activity':
        if not record.get('activity_sha256') or checked_digest(
                Path(str(path) + '.pActivity')) != record['activity_sha256']:
            raise ValueError('Missing or changed ChEMBL pActivity values')
    return record


def hold(pt, objective, *, list_only=False):
    try:
        path = molecule_path(pt, objective)
        if not list_only:
            options(pt, objective)
        record = manifest(path, objective)
        for corpus, other in pt['molecule_lists'].items():
            if not other or corpus == record['corpus'] or corpus not in CORPORA:
                continue
            other_build = Path(str(other) + '.build.json')
            if (other_build.is_file() and json.loads(other_build.read_text())['exclusion_sha256']
                    != record['exclusion_sha256']):
                raise ValueError('The fixed molecule lists have different exclusions')
    except (OSError, TypeError, KeyError, ValueError, AttributeError) as exc:
        return f'Pretraining held for {objective}: {exc}'
    return None


def arguments(pt, objective):
    return ['--pretraining-molecules', str(molecule_path(pt, objective)),
            '--training-options', json.dumps(options(pt, objective), sort_keys=True)]


def validate_result(d, pt, dataset, objective, fold, n_folds, *, result_path=None):
    """Do not count a different prediction task, fold or input as complete."""
    from experiments import dataset_policy  # noqa: F401  register the prediction tasks
    from experiments.papers import plan, pretraining_artifacts
    from kirby.registry import require

    try:
        if dataset not in plan.PRETRAINING_DATASETS or not 0 <= fold < n_folds:
            raise ValueError('Unknown pretraining prediction task or fold')
        path = molecule_path(pt, objective)
        record = manifest(path, objective)
        if len(exclusions(record['exclusion_list'])) != record['inchikeys_in_exclusion_list']:
            raise ValueError('Pretraining exclusion count differs from the current prediction tasks')
        task = require(dataset)
        opts = options(pt, objective)
        source = plan.blueprint_search({'pretraining': pt})
        expected = dict(dataset=dataset, objective=objective, fold=int(fold),
                        result_schema=result_schema(opts), metric=task.metric,
                        lower_is_better=task.lower_is_better,
                        search=source, search_space='full',
                        search_pruning='calibrated' if source == 'pruned' else 'none',
                        n_outer_folds=n_folds, model='dnn', hidden_sizes=SIZES,
                        fractions_hidden=FRACTIONS, result_status='ok',
                        input_manifest=record, pretraining_molecules=str(path),
                        training_options=opts,
                        n_pretraining_molecules=record['molecules_in_fixed_list'])
        for key, value in expected.items():
            if d[key] != value:
                raise ValueError(f'Pretraining {key} differs for {dataset}, fold {fold}')
        if set(d['representations_left_out'].split(',')) != set(plan.REPS_EXCLUDED_REPS):
            raise ValueError('Pretraining search exclusions changed')
        if (type(d['n_features']) is not int or d['n_features'] <= 0 or
                set(d['blueprint_reps']).intersection(plan.REPS_EXCLUDED_REPS)):
            raise ValueError('Check the pretraining blueprint and selected features')
        if set(d['per_fraction']) != {f'{f:g}' for f in FRACTIONS}:
            raise ValueError('Check the fractions of features hidden')
        for fraction in FRACTIONS:
            entry = d['per_fraction'][f'{fraction:g}']
            if entry['fraction_hidden'] != fraction:
                raise ValueError('Pretraining fraction changed')
            before = entry['no_further_training']
            if objective != 'chembl_activity' and (before['scored'] is not False or not before['reason']):
                raise ValueError('Check the reason for no score before further training')
        pretraining_artifacts.verify_result(d, result_path)
    except (TypeError, OSError, KeyError, AttributeError) as exc:
        raise ValueError(f'Incomplete pretraining result: {exc}') from exc
