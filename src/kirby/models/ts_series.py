"""Per-series estimators selected in F41. See PAPER_2_OUTLINE.md for sources."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from .ts_common import (
    ClassCoding,
    SEED,
    WindowFeed,
    check_finite,
    describe_input,
    forward_in_batches,
    select_device,
    train_network,
)
from .ts_defaults import _TSFRESH_TRAINING
from .ts_quant import to_aeon_collection


class _SelectedTSFresh:
    """Select features on the training samples and retain their replacement values."""

    def __init__(self, task, n_jobs):
        from aeon.utils.validation import check_n_jobs

        self.task = task
        self.n_jobs = check_n_jobs(n_jobs)

    def _extract(self, X):
        from aeon.transformations.collection.feature_based._tsfresh import _from_3d_numpy_to_long
        from tsfresh import extract_features
        from tsfresh.feature_extraction.settings import EfficientFCParameters

        if not np.isfinite(X).all():
            raise ValueError('tsfresh needs finite input series before feature extraction')
        # TSFreshRelevant would impute every prediction batch from its own samples.
        frame = extract_features(
            _from_3d_numpy_to_long(X), column_id='index', column_value='value',
            column_kind='column', column_sort='time_index', impute_function=None,
            default_fc_parameters=EfficientFCParameters(), n_jobs=self.n_jobs,
            disable_progressbar=True, show_warnings=False,
        )
        if not np.array_equal(frame.index, np.arange(len(X))):
            if not frame.index.is_unique or set(frame.index) != set(range(len(X))):
                raise ValueError('tsfresh returned different sample IDs')
            frame = frame.loc[range(len(X))]
        if not frame.columns.is_unique:
            raise ValueError('tsfresh returned duplicate feature names')
        return frame

    def _impute(self, frame):
        from tsfresh.utilities.dataframe_functions import impute_dataframe_range

        if frame.columns.tolist() != self.feature_names_:
            if set(frame.columns) != set(self.feature_names_):
                raise ValueError('tsfresh returned different features from training')
            frame = frame.loc[:, self.feature_names_]
        impute_dataframe_range(frame, *self.training_range_)
        return frame.to_numpy()

    def fit_transform(self, X, y):
        from tsfresh.transformers.feature_selector import FeatureSelector
        from tsfresh.utilities.dataframe_functions import get_range_values_per_column

        train = self._extract(X)
        self.feature_names_ = train.columns.tolist()
        self.training_range_ = get_range_values_per_column(train)
        self.selector_ = FeatureSelector(ml_task=self.task, n_jobs=self.n_jobs)
        selected = self.selector_.fit_transform(self._impute(train), y)
        self.names_ = self.selector_.relevant_features
        return selected

    def transform(self, X):
        return self.selector_.transform(self._impute(self._extract(X)))


class _SeriesForest(BaseEstimator):
    """Fit the transformation, including supervised feature selection, inside each fit."""

    def __init__(self, transform, n_jobs=1, random_state=SEED):
        self.transform = _TSFRESH_TRAINING if transform == 'tsfresh_selected' else transform
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _features(self, X, y=None):
        data = to_aeon_collection(X, dtype=np.float32, who=self.transform)
        if y is None:
            if self.transform == 'tsfresh_selected':
                raise ValueError('This older tsfresh fit lacks training replacement values')
            features = self.transformer_.transform(data)
        else:
            features = self.transformer_.fit_transform(data, y)
        features = np.asarray(features, dtype=np.float64)
        if not features.shape[1]:
            raise ValueError(f'{self.transform} returned no features for this fold')
        features[~np.isfinite(features)] = np.nan
        return features

    def fit(self, X, y, groups=None, sample_weight=None):
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        if sample_weight is not None:
            raise ValueError('Per-series feature selection does not support sample weights')
        classification = isinstance(self, ClassifierMixin)
        if classification:
            coding = ClassCoding(y)
            self.classes_ = coding.classes_
            y = coding.encode(y)
        if self.transform == 'quant':
            from aeon.transformations.collection.interval_based import QUANTTransformer

            self.transformer_ = QUANTTransformer(interval_depth=6, quantile_divisor=4)
        elif self.transform == _TSFRESH_TRAINING:
            self.transformer_ = _SelectedTSFresh(
                'classification' if classification else 'regression', self.n_jobs)
        else:
            raise ValueError(f'Unknown per-series transformation {self.transform!r}')
        forest = RandomForestClassifier if classification else RandomForestRegressor
        self.model_ = forest(
            n_estimators=100,
            max_features='sqrt',
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(self._features(X, y), y)
        return self

    def predict(self, X):
        result = self.model_.predict(self._features(X))
        return self.classes_[result] if isinstance(self, ClassifierMixin) else result


class SeriesForestClassifier(ClassifierMixin, _SeriesForest):
    def predict_proba(self, X):
        return self.model_.predict_proba(self._features(X))


class SeriesForestRegressor(RegressorMixin, _SeriesForest):
    pass


class _SeriesNetwork(BaseEstimator):
    """F41 training loss selection, with independent seeds for LITETime members."""

    def __init__(
        self,
        architecture,
        epochs,
        batch_size,
        units=None,
        dropout=None,
        members=1,
        random_state=SEED,
    ):
        self.architecture = architecture
        self.epochs = epochs
        self.batch_size = batch_size
        self.units = units
        self.dropout = dropout
        self.members = members
        self.random_state = random_state

    def fit(self, X, y, groups=None, sample_weight=None):
        import torch
        from .ts_series_networks import make_network

        if sample_weight is not None:
            raise ValueError('F41 per-series networks do not support sample weights')
        n, steps, channels = describe_input(X, self.architecture)
        if len(y) != n or self.epochs < 1 or self.members < 1:
            raise ValueError('Check sample count, epochs and ensemble size')
        classification = isinstance(self, ClassifierMixin)
        if classification:
            coding = ClassCoding(y)
            self.classes_ = coding.classes_
            targets = torch.from_numpy(coding.encode(y))
            outputs = coding.n_classes
        else:
            targets = torch.as_tensor(np.asarray(y).reshape(-1), dtype=torch.float32)
            outputs = 1
        feed = WindowFeed(X, np.arange(n), targets, 'NFT')
        recurrent = self.architecture == 'gru'
        schedule = dict(
            kind='plateau',
            factor=1 / 2 ** (1 / 3) if recurrent else 0.5,
            patience=100 if recurrent else 50,
            min_lr=1e-4,
        )
        self.device_ = select_device()
        self.shape_ = (steps, channels)
        self.networks_, self.history_ = [], []
        for member in range(self.members):
            seed = self.random_state + member
            torch.manual_seed(seed)
            net = make_network(
                self.architecture, channels, steps, outputs, self.units, self.dropout
            )
            net, info = train_network(
                net,
                feed,
                None,
                task_type='classification' if classification else 'regression',
                optimizer=dict(name='adam', lr=0.001, eps=1e-7),
                schedule=schedule,
                epochs=self.epochs,
                batch=self.batch_size,
                patience=None,
                select='train_loss',
                seed=seed,
                device=self.device_,
            )
            self.networks_.append(net.eval().cpu())
            self.history_.append(info)
        return self

    def _output(self, X):
        n, steps, channels = describe_input(X, self.architecture)
        if (steps, channels) != self.shape_:
            raise ValueError('Per-series input shape differs from training')
        feed = WindowFeed(X, np.arange(n), None, 'NFT')
        predictions = []
        for net, info in zip(self.networks_, self.history_):
            try:
                out = forward_in_batches(
                    net.to(self.device_), feed, self.device_, batch_size=info['batch_used']
                )
            finally:
                net.cpu()
            if isinstance(self, ClassifierMixin):
                out = out.softmax(dim=1)
            predictions.append(out.numpy())
        return check_finite(np.mean(predictions, axis=0), self.architecture, info)


class SeriesNetworkClassifier(ClassifierMixin, _SeriesNetwork):
    def predict_proba(self, X):
        return self._output(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class SeriesNetworkRegressor(RegressorMixin, _SeriesNetwork):
    def predict(self, X):
        return self._output(X).reshape(-1)
