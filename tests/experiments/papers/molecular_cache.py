"""Routing evidence for older linked molecular views. Workers still verify the arrays."""
import hashlib
import os
from pathlib import Path

from experiments.papers import antibody_cache, representation_cache as views


SOURCES = {
    'caco2': 'openadmet_train.csv',
    'logd': 'openadmet_train.csv',
    'herg_ki': 'chembl_herg_ki.csv',
}
TABLES = {**SOURCES, **dict.fromkeys(
    ('adme_hlm', 'adme_rlm', 'adme_mdr1'), 'polaris_adme_fang.csv')}
SURVEY_RECORD = '_molecular_survey.json'


def survey_key(smiles):
    """Match verify_loaded without creating a directory in the shared cache."""
    if not smiles or any(not isinstance(s, str) or not s or '\n' in s or '\r' in s for s in smiles):
        raise ValueError('Expected ordered SMILES for every sample')
    return hashlib.sha256('\n'.join(smiles).encode()).hexdigest()[:16]


def source_record(settings, task, *, allow_absent=False):
    """Only inspect metadata at dispatch. The CPU check reads the samples once."""
    name = TABLES[task]
    source = Path(settings['cache_dir']) / name
    if allow_absent:
        # A genuinely absent input can be downloaded into the private cache.
        # A dangling link or an empty existing file cannot.
        try:
            source.lstat()
        except FileNotFoundError:
            return None
    if source.is_symlink() and (not settings.get('shared_cache')
            or Path(os.readlink(source)) != Path(settings['shared_cache']).absolute() / name):
        raise ValueError(f'Unexpected molecular input link at {source}')
    stamp = views._source_record(source)
    if not stamp or not source.is_file() or not source.stat().st_size:
        raise ValueError(f'Missing cached molecular inputs at {source}')
    return stamp


def survey_record(settings, task, key, order):
    inputs = [order, source_record(settings, task)]
    return antibody_cache.ordered_record(settings, task, key, inputs, prefix='')


def missing_survey_copies(settings, task, folder, names, *, record=None):
    if task not in SOURCES:
        return ()
    return antibody_cache.missing_ordered_copies(
        settings, task, folder, names, record=record, filename=SURVEY_RECORD,
        make_record=survey_record)
