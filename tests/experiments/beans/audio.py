"""Original-time accounting and frequency treatment for BEANS encoders."""
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
from scipy import signal

from . import data

EDGES = np.r_[np.arange(0, 125000, 8000), 125000]
BANDS = ("centre", "lower", "analytic")


def resample(x, rate):
    import torch
    import torchaudio
    return torchaudio.functional.resample(torch.from_numpy(x), data.RATE, rate).numpy()


@lru_cache(maxsize=1)
def _beans_resampler(rate):
    # Match _get_waveform. Resample computes its kernel at higher precision
    # than functional.resample on float32 inputs.
    from torchaudio.transforms import Resample
    return Resample(data.RATE, rate)


def beans_resample(wave, rate):
    import torch
    return _beans_resampler(rate)(torch.from_numpy(wave)[None])[0].numpy()


def shifted(wave, mode, rate, index):
    """Separate the published cosine mixer from the two KIRBy alternatives."""
    low, high = EDGES[index:index+2]
    if mode == "centre":
        import librosa
        import torch
        import torchaudio.functional as F
        x = torch.from_numpy(wave)
        if low:
            centre = .5*(low+high)
            x = F.bandpass_biquad(x, data.RATE, centre, Q=max(.5, centre/(high-low)))
            times = torch.arange(len(x), dtype=x.dtype)/data.RATE
            x = F.lowpass_biquad(x*torch.cos(2*torch.pi*centre*times), data.RATE, .45*rate)
        return librosa.resample(x.numpy(), orig_sr=data.RATE, target_sr=rate,
                                res_type="kaiser_best").astype("f")
    if mode not in ("lower", "analytic"):
        raise ValueError("Unknown frequency translation")
    # Isolate in the native spectrum before mixing. Exclude the upper boundary
    # except for the last interval, which ends exactly at the Nyquist frequency.
    freq = np.fft.rfftfreq(len(wave), d=1/data.RATE)
    keep = (freq >= low) & ((freq < high) | (index == 15))
    isolated = np.fft.irfft(np.fft.rfft(wave)*keep, n=len(wave))
    phase = 2*np.pi*low*np.arange(len(wave))/data.RATE
    if mode == "analytic":
        mixed = (signal.hilbert(isolated)*np.exp(-1j*phase)).real
    else:
        mixed = isolated*np.cos(phase)*(2 if low else 1)
    return signal.resample_poly(mixed, rate, data.RATE).astype("f")


def treatment(wave, mode, rate):
    if mode == "ordinary":
        return [resample(wave, rate)]
    if mode == "slow":
        return [wave]
    if mode in BANDS:
        return [shifted(wave, mode, rate, j) for j in range(16)]
    raise ValueError(f"Unsupported BEANS treatment {mode}")


def support(size, stride, window, rate, mode, offset=0):
    """Return the start and exclusive end in original microphone samples."""
    ratio = 1. if mode == "slow" else data.RATE/rate
    starts = np.arange(size)*stride
    return np.column_stack((starts, starts + window))*ratio + offset


def align(x, spans, positions, hop, length, valid=None):
    """Average matching local outputs by original time. Never fill a time gap."""
    centres = spans.mean(axis=1)
    if (len(x) != len(spans) or np.any(np.diff(centres) <= 0)
            or not np.all(np.isfinite(spans)) or np.any(np.diff(spans, axis=1) <= 0)):
        raise ValueError("Invalid encoder frame times")
    if len(centres) > 1 and np.diff(centres).max() > hop:
        raise ValueError("Coarser encoder frames need their own clock or cross-attention")
    bins = np.searchsorted(positions + hop/2, centres, side="right")
    ok = (bins < len(positions)) & (centres < length) & (centres >= 0)
    if valid is not None:
        if valid.shape != (len(x),) or valid.dtype != bool:
            raise ValueError("Incorrect BEANS time mask")
        ok &= valid
    out = np.zeros((len(positions), x.shape[1]), np.float32)
    np.add.at(out, bins[ok], x[ok])
    counts = np.bincount(bins[ok], minlength=len(out))
    observed = (counts > 0) & (positions < length)
    out[observed] /= counts[observed, None]
    out[~observed] = 0
    return out, observed


@lru_cache(maxsize=1)
def _vggish_source():
    root = Path(os.environ["KIRBY_BEANS_SOURCE"]) / "beans" / "torchvggish"
    for name, expected in data.REFERENCE.items():
        if name.startswith("beans/torchvggish/") and data.checksum(root / Path(name).name) != expected:
            raise ValueError(f"Check VGGish preprocessing against {data.SOURCE}")
    spec = importlib.util.spec_from_file_location("_beans_vggish", root / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    from _beans_vggish.vggish_input import waveform_to_examples
    return waveform_to_examples


def frontend(x, name, *, eat_norm=(-4.268, 4.569)):
    """Input measurements only. Return the original window and hop in encoder samples."""
    import torch
    import torchaudio
    if name == "vggish":
        if len(x) < 15600:
            x = np.pad(x, (0, 15600-len(x)))
        return _vggish_source()(x, 16000).numpy().reshape(-1, 64), 160, 400
    if name not in ("beats", "eat"):
        raise ValueError("Use the encoder's native filterbank export")
    waveform = torch.from_numpy(x).float()
    if name == "beats":
        mel = torchaudio.compliance.kaldi.fbank(waveform[None]*2**15, num_mel_bins=128,
                sample_frequency=16000, frame_length=25, frame_shift=10, dither=0.)
        return ((mel-15.41663)/(2*6.55582)).numpy(), 160, 400
    # Retain the final, partly covered window instead of silently truncating at 1,024 frames.
    chunks = []
    for offset in range(0, len(x), 1024*160):
        window = waveform[offset:offset+1024*160+240]
        if len(window) < 400:
            window = torch.nn.functional.pad(window, (0, 400-len(window)))
        mel = torchaudio.compliance.kaldi.fbank((window-window.mean())[None],
            htk_compat=True, sample_frequency=16000, use_energy=False, window_type="hanning",
            num_mel_bins=128, dither=0., frame_shift=10)
        chunks.append(torch.nn.functional.pad(mel[:1024], (0, 0, 0, max(0, 1024-len(mel)))))
    mean, sd = eat_norm
    return ((torch.cat(chunks)-mean)/(2*sd)).numpy(), 160, 400


def frequency_inputs(wave, positions):
    """Entropy and flux per native interval. Keep the two measures in interval order."""
    from .signals import spectrum
    power, freq = spectrum(wave, positions)
    values = []
    for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        band = power[:, (freq*1000 >= lo) & ((freq*1000 < hi) | (i == 15))]
        p = band/np.maximum(band.sum(1, keepdims=True), 1e-20)
        entropy = -(p*np.log(np.maximum(p, 1e-20))).sum(1)/np.log(p.shape[1])
        flux = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
        values.extend((entropy, flux))
    return np.column_stack(values)


def source_scores(wave):
    """Preserve the published use of equal bin counts over an uneven mel scale."""
    import torch
    from multiband_audio import MultibandTransform

    transform = MultibandTransform(sample_rate=data.RATE, return_scores=True)
    if not np.array_equal(transform.get_band_info(), np.column_stack((EDGES[:-1], EDGES[1:]))):
        raise ValueError("Multiband interval bounds changed")
    x = torch.from_numpy(wave)[None, None]
    scores = transform._compute_scores(transform.spec(x))
    return torch.stack([scores.entropy[0], scores.flux[0]], dim=1).numpy()
