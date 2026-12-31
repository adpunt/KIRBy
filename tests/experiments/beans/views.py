"""Build one fold with the call order, original sample times and padding preserved."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import warnings

import numpy as np

from . import catalog, data

HOPS = {"native": 1, "10ms": 2500, "1ms": 250}


def summarize(grid):
    """Match BEANS spec2feats including the sample SD and padded frames."""
    import torch
    z = torch.from_numpy(np.array(grid.T, dtype=np.float32, order="C"))
    return torch.cat((z.mean(1), z.std(1), z.amin(1), z.amax(1))).numpy()


@lru_cache(maxsize=8)
def _mel(name):
    import torchaudio.transforms as T
    settings = dict(n_fft=12500, hop_length=2500, power=2., n_mels=128,
                    f_max=60_000 if "60" in name else None)
    if name.startswith("mfcc"):
        return T.MFCC(sample_rate=data.RATE, n_mfcc=20, melkwargs=settings)
    return T.MelSpectrogram(sample_rate=data.RATE, **settings)


def mel_mfcc(wave, name, length):
    import torch
    padded = np.pad(wave, (0, max(0, 12500 - len(wave))))
    spec = _mel(name)(torch.from_numpy(padded[None]))[0, :, :length].T.numpy()
    return np.pad(spec, ((0, length - len(spec)), (0, 0)))


def fingerprint(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


@dataclass
class Batch:
    ids: np.ndarray
    x: np.ndarray
    names: tuple
    positions: np.ndarray | None
    valid: np.ndarray | None
    details: dict

    def check(self):
        if (self.x.ndim not in (2, 3) or len(self.ids) != len(self.x) or len(set(self.ids)) != len(self.ids)
                or self.x.shape[-1] != len(self.names) or len(self.names) != len(set(self.names))
                or not self.names or np.isinf(self.x).any()):
            raise ValueError("Invalid BEANS IDs, names or dimensions")
        if self.x.ndim == 3:
            if (self.valid.shape != self.x.shape[:2] or self.valid.dtype != bool
                    or self.positions.shape != (self.x.shape[1],)
                    or not np.all(np.diff(self.positions) > 0)):
                raise ValueError("Invalid original BEANS times or valid positions")
        elif self.positions is not None or self.valid is not None:
            raise ValueError("Call vectors have no time positions")
        return self

    def report(self, n):
        out = dict(**self.details, names=list(self.names), train_shape=list(self.x[:n].shape),
                   heldout_shape=list(self.x[n:].shape), train_sha256=fingerprint(self.x[:n]),
                   heldout_sha256=fingerprint(self.x[n:]), ids_sha256=data.digest(self.ids.tolist()))
        if self.valid is not None:
            out.update(positions_sha256=fingerprint(self.positions), valid_sha256=fingerprint(self.valid),
                       position_range=[float(self.positions[0]), float(self.positions[-1])],
                       valid_counts=self.valid.sum(1).tolist())
        return out


def prepare(batch, n, rule):
    """Only estimate replacements from observed training positions. Zero padding stays zero."""
    batch.check()
    if rule not in catalog.PREPROCESSING or not 0 < n < len(batch.x):
        raise ValueError("Invalid training partition or preprocessing")
    x = np.array(batch.x, dtype=np.float32, copy=True)
    ok = np.ones(len(x), bool) if batch.valid is None else batch.valid
    missing = np.isnan(x)
    observed = x[:n][ok[:n]]
    needs = missing.any() or rule == "standardize"
    params = dict(method=rule, missing=int(missing.sum()))
    if needs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            fill = np.nanmedian(observed, axis=0)
        # Preserve a known width for masks with no measurement in this fold.
        params["empty_training_features"] = np.flatnonzero(np.isnan(fill)).tolist()
        fill = np.nan_to_num(fill)
        params["median_sha256"] = fingerprint(fill)
        x = np.where(missing, fill, x)
    if rule == "standardize":
        from sklearn.preprocessing import StandardScaler
        if not len(observed):
            raise ValueError("Cannot scale an entirely unobserved training view")
        scaler = StandardScaler().fit(x[:n][ok[:n]])
        params.update(mean_sha256=fingerprint(scaler.mean_), scale_sha256=fingerprint(scaler.scale_))
        x[ok] = scaler.transform(x[ok])
    x[~ok] = 0
    if not np.isfinite(x).all():
        raise ValueError("BEANS input is not finite after training-only preprocessing")
    return Batch(batch.ids, x, batch.names, batch.positions, batch.valid,
                 dict(batch.details, preparation=params)).check()


def steps(name, extent):
    # The full length is a property of the frozen archive, never of a prediction batch.
    samples = 5 * data.RATE if extent == "5s" else data.MAX_SAMPLES
    if name == "10ms_offset5":
        return samples, np.arange(1250, samples, 2500, dtype=np.int64)
    return samples, np.arange(0, samples, HOPS[name], dtype=np.int64)


def _one(calls, i, name, s, extent, positions):
    from . import signals
    raw_name = name.removesuffix("_stats")
    if raw_name == "mfcc" and extent == "5s" and not s:
        z = calls.grid[i]
        count = (data.clip(calls, i).end - data.clip(calls, i).start)
        keep = np.arange(len(z)) < max(count, 12500) // 2500 + 1
        return (summarize(z), None) if name.endswith("_stats") else (z, keep)
    wave = calls.wave(i)
    # The source mel analysis sees the complete recording before the frame cutoff.
    complete = wave
    if extent == "5s":
        wave = wave[:5 * data.RATE]
    if s.get("background"):
        intervals = signals.intervals(calls, i, wave, s["segmentation"])
        wave = wave.copy()
        for start, end in intervals:
            wave[start:end] = 0
        complete = wave
    if raw_name in catalog.MEL:
        count = len(steps("10ms", extent)[1])
        z = mel_mfcc(complete, raw_name, count)
        keep = np.arange(count) < max(len(wave), 12500) // 2500 + 1
        if name.endswith("_stats"):
            return summarize(z), None
    elif name in ("wave", "envelope"):
        from scipy.signal import hilbert
        values = wave if name == "wave" else np.abs(hilbert(wave))
        keep = positions < len(values)
        z = np.zeros((len(keep), 1), np.float32)
        z[keep, 0] = values
    else:
        return signals.extract(calls, i, wave, name, s, extent, positions)

    return z, keep


def raw(calls, view, order, n, groups, seed, limit):
    req = view["request"]
    name, s, extent = req["name"], req["settings"], req["extent"]
    ids = calls.ids[order]
    if name in catalog.OOF:
        from .supervised import scores
        result = scores(calls, view, order, n, groups, seed, limit)
    elif "encoder" in s:
        from .encoders import read
        result = read(calls, view, order, limit, seed)
    else:
        pos = steps(view["clock"], extent)[1] if view["clock"] is not None else None
        names = catalog.names_for(name, s)
        if "crepe_sha256" in s:
            s = dict(s, crepe_seed=seed)
        shape = (len(order),) + (() if pos is None else (len(pos),)) + (len(names),)
        if np.prod(shape) * 4 > limit * 2**30:
            raise MemoryError(f"BEANS requested matrix {shape} exceeds {limit} GiB")
        features = np.empty(shape, np.float32)
        valid = None if pos is None else np.empty(shape[:2], bool)
        for j, i in enumerate(order):
            values, mask = _one(calls, i, name, s, extent, pos)
            if values.shape != shape[1:]:
                raise ValueError(f"{name} returned {values.shape}, expected {shape[1:]}")
            features[j] = values
            if valid is not None:
                valid[j] = mask
        if s.get("background"):
            names = tuple("background_" + k for k in names)
        details = dict(clock=view["clock"], extent=extent)
        if pos is not None:
            details["support_samples"] = (12500 if name in catalog.MEL else 5000 if name in catalog.VOICED
                else 1 if name in ("wave", "envelope") else 4096 if name in catalog.PITCHED
                else 2560 if name in (*catalog.SPECTRAL, *catalog.NATIVE, "lpc", "cepstrum") else 2500)
        if s.get("mask_clicks") or "click" in s.get("indicators", []):
            from . import signals
            click, threshold = signals.fit_clicks(calls, order, n, pos, extent)
            details["training_flux_p99"] = threshold
            if name == "masks":
                features[:, :, names.index("click")] = click
            else:
                valid &= ~click
        result = Batch(ids, features, names, pos, valid, details)
    if not np.array_equal(result.ids, ids) or result.x.shape[-1] != view["input_width"]:
        raise ValueError("BEANS order or measured input width changed")
    return result.check()


def extract(calls, view, train, heldout, groups, seed, rule, limit):
    req = view["request"]
    method = req["transform"]
    source = catalog.describe(dict(req, transform=None)) if method else view
    order, n = np.r_[train, heldout], len(train)
    base = raw(calls, source, order, n, groups, seed, limit)
    if method:
        base = prepare(base, n, "finite")
        base = transform(base, method, n, calls.labels[train], limit, source["name"])
        if view["width"] not in (None, base.x.shape[-1]):
            raise ValueError("BEANS conversion width differs from the declared width")
    return prepare(base, n, rule)


def transform(batch, method, n, train_labels, limit, source):
    from kirby.timeseries.transform_per_series import per_series_view_factories
    if method == "signatures" and batch.x.shape[1] < 7:
        raise ValueError("Signatures require at least seven positions")
    if method in ("tsfresh_all", "tsfresh_selected"):
        from experiments.lsst.view_aeon import _tsfresh
        from kirby.timeseries.transform_per_series import TSFRESH_PARAMETERS
        values = np.ascontiguousarray(batch.x.transpose(0, 2, 1), dtype=np.float64)
        if values.nbytes > limit * 2**30:
            raise MemoryError("BEANS tsfresh input exceeds matrix limit")
        cfg = dict(parameters=TSFRESH_PARAMETERS, selected=method == "tsfresh_selected",
                   ml_task="classification")
        a, b, names, evidence = _tsfresh(method, values[:n], train_labels, values[n:], cfg)
        if not a.shape[1]:
            raise ValueError("tsfresh selected no BEANS features on this training fold")
        if a.nbytes + b.nbytes > limit * 2**30:
            raise MemoryError("BEANS tsfresh output exceeds matrix limit")
        return Batch(batch.ids, np.concatenate((a, b)).astype("f"),
                     tuple(f"{source}_{method}_{label}" for label in names),
                     None, None, dict(source=batch.report(n), transformation=method,
                                      tsfresh=evidence)).check()
    factory = per_series_view_factories(
        batch.x, max_feature_matrix_gb=limit, transformations=[method],
        task_type="classification", prepare=lambda panel, tr, va: panel,
        feature_names=batch.names, n_jobs=1)[method]
    train, heldout = factory(np.arange(n), np.arange(n, len(batch.x)), train_labels)
    x = np.concatenate([train, heldout]).astype(np.float32)
    names = tuple(f"{source}_{method}_{name}" for name in factory.feature_names(x.shape[1]))
    return Batch(batch.ids, x, names, None, None, dict(transformation=method,
                 source=batch.report(n))).check()
