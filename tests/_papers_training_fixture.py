"""Small feature tables for synthetic Paper 2 folds."""
from experiments.papers import training_views


class _Table:
    def __init__(self, values):
        self.values = values

    def vocabulary(self, train):
        return tuple(range(self.values.shape[1] - int(train[0] % 2)))

    def view(self, train, sample_indices=None):
        x = self.values if sample_indices is None else self.values[sample_indices]
        return x[:, :len(self.vocabulary(train))].copy()


def defer(views):
    for name in training_views.RULES.keys() & views.keys():
        x = views[name]
        views[name] = training_views.TrainingView(name, _Table(x), 'synthetic', x.shape)
