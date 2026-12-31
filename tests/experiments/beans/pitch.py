"""Pitch is periodicity. It need not be the loudest frequency in the spectrum."""
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.fft import irfft, rfft

from . import data, signals

SR = 62_500
N = 1024
HOP = 625


def _biosound(wave, pos, method):
    from soundsig.sound import fundEstimator
    sal, first, other, *_ = fundEstimator(
        wave, data.RATE, t=pos/data.RATE, method=method, minFund=300, maxFund=1500, minSaliency=.5)
    return np.column_stack((first, other, sal))


BEST_WEIGHTS = "0224ab997d6155c23aa70d983e61bd21371b4a46feeab811a0cc88f39e2187d5"


@lru_cache(maxsize=1)
def _crepe_model(path, expected):
    import torch
    import torchcrepe

    if data.checksum(path) != expected or expected != BEST_WEIGHTS:
        raise ValueError("Bioacoustic CREPE weights changed")
    model = torchcrepe.Crepe("full")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval().requires_grad_(False)


def _crepe(wave, pos, expected, seed):
    """Best et al. model_all.pth with the 10 ms BEANS clock, no frequency compression."""
    import librosa
    import torch
    import torchcrepe

    model = _crepe_model(Path(os.environ["KIRBY_BEANS_CREPE"]), expected)
    x = librosa.resample(wave, orig_sr=data.RATE, target_sr=16000)
    frames = torchcrepe.core.preprocess(torch.as_tensor(x)[None], 16000, hop_length=160,
                                      batch_size=16, device="cpu")
    decoder = torchcrepe.decode.weighted_argmax
    # torchcrepe 0.0.22 dithers its cached bin centres on first use. Isolate
    # those values per fit so model order cannot change the extracted features.
    old = getattr(decoder, "weights", None)
    state = np.random.get_state()
    try:
        with torch.inference_mode():
            logits = torch.vstack([model(v) for v in frames]).T.unsqueeze(0)
            np.random.seed(seed)
            decoder.weights = torchcrepe.convert.bins_to_cents(torch.arange(360))[None, :, None]
            raw = torchcrepe.core.postprocess(logits, decoder=decoder)[0].numpy()
    finally:
        np.random.set_state(state)
        if old is not None:
            decoder.weights = old
        elif hasattr(decoder, "weights"):
            del decoder.weights
    if np.any(pos % 2500) or len(raw) <= pos[-1]//2500:
        raise ValueError("Check CREPE frame positions")
    hz = raw[pos//2500]
    return np.where((hz >= 150) & (hz < 2000), hz, np.nan)


def _sequence(candidates, strength, weight):
    """Trace the most consistent path. Never smooth across an unvoiced interval."""
    out = np.full(len(candidates), np.nan)
    good = np.flatnonzero(np.isfinite(strength).any(axis=1))
    for run in np.split(good, np.flatnonzero(np.diff(good) != 1)+1):
        if not len(run):
            continue
        back = []
        score = strength[run[0]].copy()
        for t in run[1:]:
            delta = np.abs(np.log2(candidates[t][:, None] / candidates[t-1][None, :]))
            choices = np.where(np.isfinite(delta), score[None, :] - weight*delta, -np.inf)
            back.append(choices.argmax(axis=1))
            score = strength[t] + choices.max(axis=1)
        best = int(np.argmax(score))
        for idx in range(len(run)-1, -1, -1):
            t = run[idx]
            out[t] = candidates[t, best]
            if idx:
                best = back[idx-1][best]
    return out


def _residual(window, f0):
    """Energy unexplained by a least-squares harmonic fit, bounded for numerical noise."""
    phase = np.arange(N) * (2*np.pi*f0/SR)
    harmonics = np.arange(1, int(SR/2/f0)+1)
    basis = np.outer(phase, harmonics)
    design = np.hstack((np.sin(basis), np.cos(basis)))
    coeff = np.linalg.lstsq(design, window, rcond=None)[0]
    difference = window-design @ coeff
    return np.clip((difference @ difference)/(window @ window), 0, 1)


def _track(wave, pos, voice, settings, width):
    import librosa

    decimated = signal.resample_poly(wave.astype(float), 1, 4)
    x = signal.sosfiltfilt(signal.butter(4, 150, fs=SR, btype="highpass", output="sos"), decimated)
    samples = signals.frames(x, pos//4, N)
    windows = samples * np.hanning(N)
    power = np.abs(rfft(windows, axis=1))**2
    total = power.sum(1)
    usable = total > 1e-20
    norm = power/np.where(usable, total, 1)[:, None]
    ac = irfft(np.abs(rfft(samples, n=2*N))**2)[:, :N]
    ac /= np.maximum(ac[:, :1], 1e-20)
    lag_min = int(np.ceil(SR/16000))
    lag_max = int(np.floor(SR/150))
    local = (ac > np.roll(ac, 1, axis=1)) & (ac >= np.roll(ac, -1, axis=1))
    peaks = np.where(local[:, lag_min:lag_max+1], ac[:, lag_min:lag_max+1], 0)
    saliency = np.clip(peaks.max(1), 0, .999)
    pyin, _, probability = librosa.pyin(x, sr=SR, fmin=150, fmax=16000, frame_length=N,
                                       hop_length=HOP, center=True)
    probability = probability[:len(pos)]
    candidates = []
    for method in settings["candidates"]:
        if method == "pyin":
            values = pyin[:len(pos)]
        elif method == "cepstrum":
            cep = irfft(np.log(np.maximum(power, 1e-20)))
            values = SR/(lag_min + np.argmax(cep[:, lag_min:lag_max+1], axis=1))
        elif method == "acf":
            values = _biosound(wave, pos, "AC")[:, 0]
        elif method == "crepe":
            values = _crepe(wave, pos, settings["crepe_sha256"], settings["crepe_seed"])
        else:
            raise ValueError("Unknown BEANS pitch method")
        candidates.append(np.where((values >= 150) & (values <= 16000), values, np.nan))
    raw = np.column_stack(candidates)
    delta = np.log2(raw[:, :, None]/raw[:, None, :])
    octave = ((np.abs(delta-np.rint(delta)) < .05) & (np.rint(delta) != 0)).any((1, 2))
    expanded = np.column_stack((raw, raw/2, raw*2))
    good = voice & usable & (saliency >= .5) & (probability >= .5)
    expanded[~good] = np.nan
    expanded[(expanded < 150) | (expanded > 16000)] = np.nan

    def sieve(hz, harmonics):
        which = np.rint(np.nan_to_num(hz)[..., None]*np.arange(1, harmonics+1)*N/SR).astype(int)
        idx = np.arange(len(pos)).reshape((len(pos),) + (1,)*(which.ndim-1))
        return np.where(which < norm.shape[1], norm[idx, np.minimum(which, N//2)], 0)

    # A candidate at half the pitch can receive the same peaks on its even
    # harmonics, plus positive leakage at every intervening bin. Keep the
    # harmonic sum, but discard the lower duplicate when only even harmonics
    # have local peaks and the upper candidate is available.
    all_power = sieve(expanded, 10)
    bins = np.rint(np.nan_to_num(expanded)[..., None]*np.arange(1, 11)*N/SR).astype(int)
    peaks = (norm > np.roll(norm, 1, axis=1)) & (norm >= np.roll(norm, -1, axis=1))
    hits = (bins < norm.shape[1]) & peaks[np.arange(len(pos))[:, None, None], np.minimum(bins, N//2)]
    doubled = (expanded[..., None]*2 == expanded[:, None, :]).any(axis=2)
    duplicate = doubled & hits[:, :, 1::2].any(2) & ~hits[:, :, ::2].any(2)
    strength = np.where(np.isfinite(expanded) & ~duplicate, all_power.sum(2), -np.inf)
    f0 = _sequence(expanded, strength, settings["smoothing"])
    pitch = np.log2(f0/1000)
    if width == 1:
        return pitch[:, None]
    relative = sieve(f0, 10)
    sub = sieve(f0/2, 10)[:, ::2].sum(1) / np.maximum(relative.sum(1), 1e-20)
    hnr = 10*np.log10(np.maximum(saliency, 1e-20)/(1-saliency))
    vals = np.column_stack((pitch, saliency, probability, octave, np.r_[np.nan, 12*np.diff(pitch)], hnr, sub))
    valid = np.isfinite(f0)
    vals[~valid, -2:] = np.nan
    if width == 7:
        return vals
    agreement = (np.abs(1200*np.log2(raw/f0[:, None])) <= 50).sum(1)
    db = 10*np.log10(np.maximum(relative[:, :8], 1e-20))
    db[(f0[:, None]*np.arange(1, 9) > SR/2) | ~valid[:, None]] = np.nan
    residual = np.full(len(f0), np.nan)
    for i in np.flatnonzero(valid):
        residual[i] = _residual(windows[i], f0[i])
    vals = np.column_stack((vals, agreement, db[:, 0]-db[:, 1], db, residual))
    if width == 23:
        import pyworld
        bands = pyworld.d4c(np.ascontiguousarray(x), np.nan_to_num(f0), pos/data.RATE, SR)
        extra = np.column_stack([block.mean(1) for block in np.array_split(bands, 5, axis=1)])
        extra[~valid] = np.nan
        vals = np.column_stack((vals, extra))
    return vals


def contour(hz, pos):
    valid = np.isfinite(hz)
    values, t = hz[valid], pos[valid]/data.RATE
    if not len(t):
        return np.full(5, np.nan)
    slope = np.polyfit(t, values, 1)[0] if len(t) > 1 else np.nan
    return np.array([values[0], values[-1], values.min(), values.max(), slope])


def compute(wave, pos, name, s, voice, events):
    if name == "biosound":
        out = _biosound(wave, pos, "Stack")
        out[~voice] = np.nan
        return out
    if name == "peak_contour":
        peak = signals.frequency(wave, "peak", s, pos)[:, 0]
        return contour(np.where(voice, peak*1000, np.nan), pos)
    if name.startswith("pitch") and name != "pitch_contour":
        return _track(wave, pos, voice, s, int(name[5:]))
    features = _track(wave, pos, voice, s, 7)
    hz = np.exp2(features[:, 0])*1000
    if name == "pitch_contour":
        return contour(hz, pos)
    db = signals.loudness(wave, pos)[:, 0]
    shape = signals.frequency(wave, "shape6", s, pos)

    gaps = [(b[0]-a[1])/250 for a, b in zip(events, events[1:])]
    periods = 1/hz
    jitter = np.nanmean(np.abs(np.diff(periods)))/np.nanmean(periods)
    duration = len(wave)/data.RATE
    other = dict(mean_saliency=features[:, 1].mean(), sd_pitch_hz=np.nanstd(hz), sd_rms_db=db.std(),
                 q25_rms_db=np.percentile(db, 25), q75_rms_db=np.percentile(db, 75),
                 syllables_s=len(events)/duration, mean_gap_ms=np.mean(gaps) if gaps else np.nan)
    return np.array([duration, np.nanmean(hz), jitter, db.mean(), np.nanmean(shape[:, 0]),
                     np.nanmean(shape[:, 5]), *(other[k] for k in s["extra"])])
