"""Importance scores on the training views of one split of the framework experiment."""
from time import perf_counter

import numpy as np


def candidates(input_kind):
    """All candidate names, including the network wherever a method needs one."""
    from kirby.find_best_hybrid import ts_importance_methods_for
    return ts_importance_methods_for(input_kind, 'fast')


def networks(input_kind):
    return sorted({k.split('@')[1] for k in candidates(input_kind) if '@' in k})


def check_training(input_kind, importance_epochs, network_timeout_seconds):
    if (not isinstance(importance_epochs, dict)
            or set(importance_epochs) != set(networks(input_kind))
            or any(type(value) is not int or value < 1 for value in importance_epochs.values())):
        raise ValueError('Supply the epoch count for each importance network')
    if network_timeout_seconds != 'unlimited' and (
            type(network_timeout_seconds) is not int or network_timeout_seconds < 1):
        raise ValueError('Supply the network training limit in seconds or "unlimited"')


class FeatureScores:
    """Share fitted networks only within a single training split.

    The 20 minutes cover scoring all views together. Network training has
    its own explicit limit and is timed separately.
    """

    def __init__(self, views, labels, groups, *, input_kind, task_type, importance_epochs,
                 network_timeout_seconds, label_horizon):
        from kirby.importance.ts_networks import NetworkStore
        from kirby.models.ts_common import describe_input

        self._methods = frozenset(candidates(input_kind))
        if task_type not in ('regression', 'classification'):
            raise ValueError('Expected regression or classification')
        check_training(input_kind, importance_epochs, network_timeout_seconds)
        if input_kind == 'per_time_step' and label_horizon is None:
            raise ValueError('Per-time-step importance requires the label horizon')
        if not views or not len(labels) or groups is None or len(groups) != len(labels):
            raise ValueError('Expected training views, labels and groups for the same samples')
        self._views = dict(views)
        for name, view in self._views.items():
            samples, _, _ = describe_input(view, name)
            if samples != len(labels):
                raise ValueError(f'{name}: different sample counts for views and labels')
        self._labels = labels
        self._epochs = dict(importance_epochs)
        self._limit = None if network_timeout_seconds == 'unlimited' else network_timeout_seconds
        self._settings = dict(input_kind=input_kind, task_type=task_type,
                              label_horizon=label_horizon, groups=groups)
        self._networks = NetworkStore()
        self._failed = {}
        self._scores = {}

    @property
    def network_seconds(self):
        """Cumulative seconds for the distinct networks fitted on this split."""
        return float(sum(self._networks.seconds().values()))

    def network_seconds_for(self, method):
        """Seconds for this method's network, including a fit shared with another method."""
        from kirby.find_best_hybrid import split_ts_importance_name
        if method not in self._scores:
            raise ValueError('No complete set of feature scores for this method')
        _, network = split_ts_importance_name(method)
        if network is None:
            return 0.
        fitted = self._networks.seconds()
        return float(sum(fitted[f'{view}/{network}'] for view in self._views))

    def score(self, method):
        """Return one finite score per feature in every view, or fail the entire method."""
        from kirby.find_best_hybrid import split_ts_importance_name
        from kirby.importance.ts_attribution import ts_feature_importance
        from kirby.importance.ts_deadline import IMPORTANCE_TIMEOUT_SECONDS, ImportanceTimeout

        if method not in self._methods:
            raise ValueError(f'Unexpected importance method for this kind of input: {method}')
        if method in self._failed:
            error_type, message = self._failed[method]
            raise error_type(message)
        if method in self._scores:
            return self._scores[method]

        name, network = split_ts_importance_name(method)
        remaining = IMPORTANCE_TIMEOUT_SECONDS
        result = {}
        for view_name, view in self._views.items():
            try:
                trained = None
                if network is not None:
                    trained = self._networks.get(view_name, network, view, self._labels,
                                                 epochs=self._epochs[network],
                                                 timeout_seconds=self._limit,
                                                 **self._settings)
                start = perf_counter()
                values = ts_feature_importance(
                    view, self._labels, method=name, view=view_name, trained=trained,
                    network=network, epochs=self._epochs.get(network),
                    timeout_seconds=remaining, **self._settings)
                remaining -= perf_counter() - start
                if remaining <= 0:
                    raise TimeoutError('20 minutes elapsed across views')
                scores = np.asarray(values, dtype=float)
                if scores.shape != (view.shape[-1],) or not np.isfinite(scores).all():
                    raise ValueError(f'Expected {view.shape[-1]} finite feature scores')
                result[view_name] = scores
            except Exception as exc:
                kind = TimeoutError if isinstance(exc, (ImportanceTimeout, TimeoutError)) else ValueError
                message = f'{method} on {view_name}: {type(exc).__name__}: {exc}'
                # Never retain a traceback holding the unfinished scores.
                self._failed[method] = (kind, message)
                raise kind(message) from exc
        self._scores[method] = result
        return result
