"""LSST sequence and vector sweeps. The registry retains legacy archive fits."""
from ..lsst.adapter import Series, Tabular

ADAPTERS = {a.TASK: a for a in (Series, Tabular)}
