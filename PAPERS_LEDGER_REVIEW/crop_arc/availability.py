"""Check the Crop environment and read the current ledger in a private ARC checkout."""
from importlib import import_module
import os
from pathlib import Path
import sys

from . import check


def _packages():
    """Exercise the imports used by the six Full models, without training them."""
    from aeon.classification.interval_based import QUANTClassifier
    from aeon.transformations.collection.interval_based import QUANTTransformer

    return QUANTClassifier, QUANTTransformer


def _tsfresh():
    from aeon.transformations.collection.feature_based._tsfresh import _from_3d_numpy_to_long
    from tsfresh import extract_features
    from tsfresh.feature_extraction.settings import EfficientFCParameters
    from tsfresh.transformers.feature_selector import FeatureSelector
    from tsfresh.utilities.dataframe_functions import get_range_values_per_column, impute_dataframe_range

    return (_from_3d_numpy_to_long, extract_features, EfficientFCParameters, FeatureSelector,
            get_range_values_per_column, impute_dataframe_range)


def _encoder(view, paths):
    from experiments.papers import crop_embeddings, crop_sources, sweep_resources

    reason = sweep_resources._encoder_hold(view, paths)
    if reason:
        raise ValueError(reason)
    if view == 'ts2vec':
        return crop_embeddings._ts2vec_class()
    _, directory, files, digest = sweep_resources._encoder_source(view)
    with crop_sources.modules(directory, files, digest) as src:
        if view == 'tst':
            return src['src.models.ts_transformer'].TSTransformerEncoder, src['src.datasets.dataset'].noise_mask
        return src['networks.causal_cnn'].CausalCNNEncoder, src['losses.triplet_loss'].TripletLoss


def imports(paths):
    """One unavailable package must leave independent checks visible."""
    if not paths:
        raise ValueError('Check the ARC Crop paths before importing the encoders')
    results = {}
    for name, probe in (
            ('QUANT', _packages), ('TSFresh', _tsfresh),
            ('PyTorch', lambda: import_module('kirby.models.ts_series_networks').make_network),
            ('ts2vec', lambda: _encoder('ts2vec', paths)),
            ('t_loss', lambda: _encoder('t_loss', paths)),
            ('tst', lambda: _encoder('tst', paths))):
        try:
            if name != 'TSFresh':
                import_module('torch')
            probe()
            results[name] = None
        except Exception as exc:
            results[name] = f'{type(exc).__name__} {exc}'
    print('Imports passed | ' + (', '.join(k for k, reason in results.items() if not reason) or 'none'))
    for name, reason in results.items():
        if reason:
            print(f'Check before running {name} | {reason}')
    return results


def main(revision):
    from slurm_scripts import papers_install, papers_interactive
    from experiments.papers import sweep_resources
    from . import coverage, first, ordinary

    run = ordinary.PRODUCTION
    repo = Path(__file__).resolve().parents[2]
    check.require(repo.parent == run.parent and repo.name.split('_')[:2] == ['preview', revision]
                  and Path.cwd().resolve() == repo and papers_install.head(repo) == revision,
                  'Check the private Crop checkout')
    check.require(all(repo in Path(m.__file__).resolve().parents for m in
                      (coverage, first, ordinary, papers_interactive, sweep_resources)),
                  'Check the Crop imports in the private checkout')
    papers_interactive.allocation(run, crop_task=check.TASK)
    first.live_counts(run)
    coverage.show(coverage.review(run))
    paths = sweep_resources.crop_environment(check.TASK, os.environ)
    os.environ.update(paths, CUDA_VISIBLE_DEVICES='', KIRBY_DNN_DEVICE='cpu',
                      TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1')
    sys.path[:0] = [p for p in paths['PYTHONPATH'].split(os.pathsep) if p]
    results = imports(paths)
    print('Private check. No model fitted or work released.')
    if any(results.values()):
        raise SystemExit('Some imports are unavailable. See the individual checks above.')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise ValueError('Use the Crop status command from the December reader')
    main(sys.argv[1])
