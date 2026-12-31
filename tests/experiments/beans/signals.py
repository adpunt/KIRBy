"""Call-local measurements at the original microphone clock."""
from functools import lru_cache

import numpy as np
from scipy import ndimage, signal

from . import catalog, data


def filtered(wave):
    sos = signal.butter(4, [1_000, 60_000], fs=data.RATE, btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, wave)


def envelope_db(wave):
    # One millisecond per bin. The final bin uses only recorded samples.
    y = filtered(wave)
    indices = np.arange(0, len(y), 250)
    power = np.add.reduceat(y*y, indices) / np.diff(np.r_[indices, len(y)])
    return 10 * np.log10(np.maximum(power, 1e-20))


def detect(db, above, n):
    floor = np.percentile(db, 10)
    active = False
    events = []
    for i, value in enumerate(np.r_[db, -np.inf]):
        if not active and value > floor + above:
            start = i
            active = True
        elif active and value <= floor + above - 3:
            if events and start - events[-1][1] < 4:
                start = events.pop()[0]
            events.append((start, i))
            active = False
    return tuple((a*250, min(b*250, n)) for a, b in events if min(b*250, n) - a*250 >= 5000)


def intervals(calls, i, wave, method):
    if method == "archive":
        return tuple((a, min(len(wave), b)) for a, b in data.clip(calls, i).intervals if a < len(wave))
    return detect(envelope_db(wave), int(method[-1]), len(wave))


def loudness(wave, pos):
    db = envelope_db(wave)
    at = np.minimum(pos // 250, len(db)-1)
    slope = np.gradient(ndimage.uniform_filter1d(db, size=5))
    return np.stack((db[at], slope[at]), axis=1)


def extract(calls, i, wave, name, s, extent, pos):
    if name == "duration_count":
        events = intervals(calls, i, wave, s["segmentation"])
        return np.array([len(wave)/data.RATE, len(events)]), None
    if name in ("rms", "rms_slope"):
        return loudness(wave, pos)[:, :len(catalog.SIMPLE[name])], pos < len(wave)
    return acoustic(calls, i, wave, name, s, extent, pos)


def frames(x, pos, length):
    """Zero-extend edges while keeping centres in input sample coordinates."""
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (length//2, length-1-length//2)), length)[pos]


def voiced(events, times):
    values = np.zeros(len(times), bool)
    for start, end in events:
        values |= (times >= start) & (times < end)
    return values


def timing(wave, times, events):
    db = envelope_db(wave)
    x = np.full((len(times), 9), np.nan)
    x[:, 3:5] = loudness(wave, times)
    x[:, 5:7] = 0
    x[:, 8] = np.mean([voiced(detect(db, t, len(wave)), times) for t in (3, 6, 9)], axis=0)
    for j, (start, end) in enumerate(events):
        mask = (times >= start) & (times < end)
        x[mask, 0] = (times[mask]-start)/250
        x[mask, 1] = (times[mask]-start)/(end-start)
        if j:
            x[mask, 2] = (start-events[j-1][1])/250
        x[mask, 5:7] = (1, j+1)
        dist = np.minimum(abs(times-start), abs(times-end))/250
        x[:, 7] = np.fmin(x[:, 7], dist)
    return x


def spectrum(wave, pos):
    from scipy.fft import rfft, rfftfreq
    samples = frames(wave, pos, 2560) * signal.windows.hann(2560, sym=False)
    return np.abs(rfft(samples, n=4096))**2, rfftfreq(4096, 1/data.RATE)/1000


def powers(power, freq):
    # Include the Nyquist bin in the short last interval.
    edges = np.searchsorted(freq, np.arange(16) * 8)
    return np.add.reduceat(power, edges, axis=1)


def pcen(bands, settings):
    b = settings["smoothing"]
    smooth = signal.lfilter([b], [1, b-1], bands, axis=0, zi=((1-b)*bands[:1]))[0]
    return ((bands / (settings["eps"]+smooth)**settings["gain"] + settings["bias"])**settings["power"]
            - settings["bias"]**settings["power"])


def shape(power, freq):
    total = power.sum(1)
    silent = total <= 0
    p = power / np.where(silent, 1, total)[:, None]
    centre = p @ freq
    cum = np.cumsum(p, axis=1)
    logp = np.log(np.maximum(p, 1e-30))
    band = (freq >= 1) & (freq <= 100)
    offset = freq[band] - np.mean(freq[band])
    slope = (logp[:, band] @ offset) * (10 / (np.log(10)*np.dot(offset, offset)))
    quantiles = [freq[(cum >= q).argmax(1)] for q in (.25, .5, .75, .85)]
    flux = np.linalg.norm(np.maximum(np.diff(p, axis=0), 0), axis=1)
    fields = np.column_stack((centre, *quantiles[:3], -(p*logp).sum(1) / np.log(len(freq)),
                              np.exp(logp.mean(1))*len(freq), slope,
                              np.sqrt((p*(freq-centre[:, None])**2).sum(1)), quantiles[3],
                              np.r_[np.nan, flux]))
    fields[silent] = np.nan
    fields[1:, 9][silent[:-1]] = np.nan
    return fields


def modulation(wave, pos):
    env = signal.resample_poly(np.abs(signal.hilbert(filtered(wave))), 1, 125)
    window = frames(env, pos//125, 200)
    am = np.abs(np.fft.rfft((window-window.mean(1, keepdims=True))*np.hanning(200), n=400))
    rates = (np.argmax(am[:, 1:101], axis=1)+1) * 5.
    rates[am[:, 1:101].max(axis=1) == 0] = np.nan
    short = np.maximum(frames(env, pos//125, 40), 0)
    lo, hi = short.min(1), short.max(1)
    return rates, (hi-lo)/np.where(hi+lo == 0, np.nan, hi+lo)


def _lpc(wave, pos, count):
    from scipy.linalg import solve_toeplitz
    sr = 62500
    short = signal.resample_poly(wave, 1, 4)
    windows = frames(short, np.rint(pos/4).astype(int), 640)*np.hanning(640)
    out = np.full((len(pos), count*2), np.nan)
    for k, window in enumerate(windows):
        ac = np.correlate(window, window, mode="full")[639:664]
        if ac[0] <= 0:
            continue
        try:
            coeff = solve_toeplitz(ac[:-1], -ac[1:])
        except np.linalg.LinAlgError:
            continue
        roots = np.roots(np.r_[1, coeff])
        roots = roots[(roots.imag > 0) & (np.abs(roots) < 1)]
        freq = np.angle(roots) * sr/(2*np.pi*1000)
        bw = -np.log(np.abs(roots))*sr/(np.pi*1000)
        kept = np.column_stack((freq, bw))[np.argsort(freq)[:count]].ravel()
        out[k, :len(kept)] = kept
    return out


def frequency(wave, name, s, pos):
    if name == "lpc":
        return _lpc(wave, pos, s["count"])
    power, freq = spectrum(wave, pos)
    if name == "cepstrum":
        from scipy.fft import irfft
        cep = irfft(np.log(np.maximum(power, 1e-20)))[:, 1:s["count"]+1]
        cep[power.sum(1) == 0] = np.nan
        return cep
    if name == "peak":
        peak = freq[np.argmax(power, axis=1)]
        peak[power.sum(1) == 0] = np.nan
        return peak[:, None]
    if name in catalog.NATIVE or name == "modulation_log":
        bands = powers(power, freq)
        log = 10*np.log10(np.maximum(bands, 1e-20))
        if name == "energy":
            return log
        if name in ("pcen", "energy_pcen"):
            adjusted = pcen(bands, s)
            return adjusted if name == "pcen" else np.hstack((log, adjusted))
        flux = np.r_[np.nan, np.linalg.norm(np.diff(log, axis=0), axis=1)]
    else:
        values = shape(power, freq)
        if name == "change":
            return values[:, [0, 7, 5, 4, 9, 8]]
        if name.startswith("shape"):
            return values[:, :len(catalog.SPECTRAL[name])]
        flux = values[:, -1]
    return np.column_stack((*modulation(wave, pos), flux))


@lru_cache(maxsize=2)
def _prat_extractor(hop):
    import torchaudio
    return torchaudio.transforms.MFCC(sample_rate=data.RATE, n_mfcc=64,
        melkwargs=dict(n_mels=128, n_fft=5000, hop_length=hop, power=2.))


def prat(wave, pos, keep):
    import torch
    # Separate centre times preserve gaps. Subtract each coefficient's voiced mean per call.
    hop = int(pos[1]) if len(pos) > 1 else 250
    features = _prat_extractor(hop)(torch.from_numpy(wave)).T.numpy()[:len(pos)].copy()
    if keep.any():
        features[keep] -= features[keep].mean(0)
    features[~keep] = 0
    return features


@lru_cache(maxsize=1)
def _scattering(scales, filters, order, samples):
    from kymatio.numpy import Scattering1D
    return Scattering1D(J=scales, Q=filters, max_order=order, shape=samples)


def wavelet(wave, name, s, extent):
    if name == "wavelet":
        import pywt
        if s["level"] > pywt.dwt_max_level(len(wave), pywt.Wavelet(s["wavelet"]).dec_len):
            raise ValueError("Wavelet depth exceeds supported levels for a short call")
        parts = pywt.wavedec(wave, s["wavelet"], level=s["level"])
        def summary(x):
            if s["summary"] == "log_power":
                return np.log10(max(np.mean(x*x), 1e-20))
            return np.abs(x).mean()
        return np.asarray([summary(parts[i]) for i in s["paths"]])
    samples = 5*data.RATE if extent == "5s" else data.MAX_SAMPLES
    transform = _scattering(s["J"], s["Q"], s["order"], samples)
    out = transform(np.pad(wave, (0, samples-len(wave))))
    available = (np.arange(out.shape[1]) * 2**s["J"]) < len(wave)
    if max(s["paths"]) >= len(out):
        raise ValueError("Requested scattering path is absent from this filter bank")
    return out[s["paths"]][:, available].mean(axis=1)


def acoustic(calls, i, wave, name, s, extent, pos):
    if name in ("wavelet", "scattering"):
        return wavelet(wave, name, s, extent), None
    if pos is None:
        from .views import steps
        pos = steps("10ms", extent)[1]
    valid = pos < len(wave)
    active = pos[valid]
    events = intervals(calls, i, wave, s["segmentation"]) if "segmentation" in s else ()
    voice = voiced(events, active)
    if name.startswith("timing"):
        values = timing(wave, active, events)[:, :len(catalog.SIMPLE[name])]
    elif name in catalog.VOICED:
        values = prat(wave, active, voice)
        valid[valid] = voice
    elif name in (*catalog.SPECTRAL, *catalog.NATIVE, "lpc", "cepstrum"):
        values = frequency(wave, name, s, active)
    elif name in catalog.PITCHED or name in ("biosound", "peak_contour"):
        from .pitch import compute
        values = compute(wave, active, name, s, voice, events)
        if name in catalog.VECTOR:
            return values, None
    elif name == "masks":
        from .pitch import compute
        flags = dict(padding=~valid, no_coverage=valid & ((pos < 1280) | (pos+1280 > len(wave))),
                     silence=np.zeros(len(pos), bool),
                     unvoiced=np.zeros(len(pos), bool), pitch_missing=np.zeros(len(pos), bool))
        flags["silence"][valid] = np.sum(frames(wave, active, 2560)**2, axis=1) == 0
        flags["unvoiced"][valid] = ~voice
        if "pitch_missing" in s["indicators"]:
            flags["pitch_missing"][valid] = ~np.isfinite(compute(wave, active, "pitch1", s, voice, events)[:, 0])
        # The click mask is learned using the whole training partition in views.raw.
        flags["click"] = np.zeros(len(pos), bool)
        return np.column_stack([flags[k] for k in s["indicators"]]), np.ones(len(pos), bool)
    else:
        raise ValueError(f"Unknown BEANS measurement {name}")
    if name in (*catalog.SPECTRAL, *catalog.NATIVE, "lpc", "cepstrum"):
        # Never discard a measurable flux or depth because the longer
        # modulation-rate window is unavailable. Mark each missing feature
        # separately so the training-only replacement also covers short calls.
        if name.startswith("modulation"):
            for i, half in enumerate((12500, 2500)):
                values[(active < half) | (active + half > len(wave)), i] = np.nan
        valid &= (pos >= 1280) & (pos + 1280 <= len(wave))
    elif name in catalog.PITCHED:
        valid &= (pos >= 2048) & (pos + 2048 <= len(wave))
    out = np.zeros((len(pos), values.shape[1]), np.float32)
    out[:len(values)] = values
    return out, valid


def fit_clicks(calls, order, n, pos, extent):
    """Use the training 99th percentile and a run strictly shorter than one millisecond."""
    fluxes, impulses = [], []
    for i in order:
        wave = calls.wave(i)
        if extent == "5s":
            wave = wave[:5*data.RATE]
        grid = np.arange(0, len(wave), 2500)
        power, freq = spectrum(wave, grid)
        db = 10*np.log10(np.maximum(powers(power, freq), 1e-20))
        fluxes.append(np.r_[0, np.linalg.norm(np.diff(db, axis=0), axis=1)])
        # The detector's merged syllables last >=20 ms and cannot locate brief clicks.
        # Find sub-ms transients on the native clock before merging or minimum duration.
        env = np.abs(signal.hilbert(filtered(wave)))
        active = env > 2*np.percentile(env, 10)
        labels, _ = ndimage.label(active)
        run = np.bincount(labels)
        transient = active & (run[labels] < 250)
        impulses.append(np.maximum.reduceat(transient, grid))
    threshold = float(np.percentile(np.concatenate(fluxes[:n]), 99))
    mask = np.zeros((len(order), len(pos)), bool)
    for j, flux in enumerate(fluxes):
        where = pos//2500
        inside = where < len(flux)
        mask[j, inside] = (impulses[j] & (flux > threshold))[where[inside]]
    return mask, threshold
