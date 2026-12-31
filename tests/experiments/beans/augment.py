"""Single donor comparisons using the Papers admission rule and KIRBy indexing."""
from types import SimpleNamespace

import numpy as np

from . import views


def apply(base, donor, name, rule, y_train, groups_train):
    from experiments.papers.c21_hybrid import _admit
    from kirby.hybrid import apply_augmentation_selection
    from sklearn.metrics import accuracy_score

    base.check()
    donor.check()
    n = len(y_train)
    if (not np.array_equal(base.ids, donor.ids)
            or not np.array_equal(base.positions, donor.positions)
            or base.x.shape[:-1] != donor.x.shape[:-1] or not 0 < n < len(base.x)
            or len(groups_train) != n):
        raise ValueError("BEANS calls or time positions differ")
    if set(base.names) & set(donor.names):
        raise ValueError("Repeated BEANS feature")
    if rule["method"] != "all":
        raise ValueError("Specify complete-set admission or its vector budget")
    width = donor.x.shape[-1]
    budget = rule["augmentation_budget"]
    if width <= 2 and budget < width:
        raise ValueError("A narrow BEANS view must enter intact")
    # 'all' has no validation decision. The RF subset, when requested, sees
    # only the outer training partition. No model factory or search is invoked.
    chosen, removed = _admit("all", rule, SimpleNamespace(task_type="classification"),
                             base.x[:n], {name: donor.x[:n]}, y_train, groups_train,
                             np.arange(n), np.empty(0, dtype=int), None, accuracy_score)
    indices = np.asarray(chosen[name]["selected_indices"], dtype=int)
    if (removed or len(indices) != min(budget, width) or len(np.unique(indices)) != len(indices)
            or (budget >= width and not np.array_equal(indices, np.arange(width)))):
        raise ValueError("Unexpected BEANS admission indices")
    parts = []
    for where in (slice(None, n), slice(n, None)):
        values = donor.x[where]
        selected = apply_augmentation_selection({name: values}, chosen)
        if not np.array_equal(selected, values[..., indices]):
            raise ValueError("KIRBy changed or reordered BEANS measurements")
        parts.append(selected)
    addition = np.concatenate(parts)
    x = np.concatenate([base.x, addition], axis=-1)
    valid = None if base.valid is None else base.valid | donor.valid
    added = [donor.names[i] for i in indices]
    info = dict(starting=base.report(n), donor=donor.report(n), offered_width=width,
                selected=indices.tolist(), added=added, intact=budget >= width,
                train_sha256=views.fingerprint(addition[:n]), heldout_sha256=views.fingerprint(addition[n:]))
    return views.Batch(base.ids, x, base.names + tuple(added), base.positions, valid,
                       dict(augmentation=info)).check()
