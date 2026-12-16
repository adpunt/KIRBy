"""BEANS bats: fetching the audio, and the spectrogram-style grid of one call.

BEANS "bats" (Hagiwara et al. 2022, arXiv 2210.12300): which of 10 Egyptian
fruit bats made a call. One sample is one call, a float32 WAV at 250 kHz, cut
from Prat et al. 2017 (Scientific Data 4:170143). 10,000 calls, 1,000 per bat.

WHAT IS ON DISK, AND WHAT IS NOT (checked 2026-12-16 under
/Volumes/seagate/benchmarks_protocol/beans_bats/):

    calls.csv     present. 10,000 rows; columns file, label, split,
                  source_recording, recording_time, group_60s.
    prat_meta/    present. Annotations.csv and FileInfo.csv from Prat 2017.
    audio/        MISSING. So is egyptian_fruit_bats.zip, and so is any grid.

So BEANS bats needs two steps before its loader can return anything, in this
order, and both are resumable:

    python -m kirby.datasets.per_series_beans_bats fetch
    python -m kirby.datasets.per_series_beans_bats grid

`fetch` downloads 5,246,087,171 bytes (5.25 GB) and unzips 18.8 GB of WAV,
both under the benchmarks folder on the Seagate drive, never the boot disk.
`grid` reads every call once and writes a (10 000, 500, 20) float32 array,
400 MB, to views/mfcc_grid.npy. Neither is run by the loader: a missing file
raises with the command that makes it.

⛔ calls.csv is DATA TO KEEP, not a cache. Its group_60s column (7,634
values) is the only copy of the groups, and nothing in the repository rebuilds
that column: `calls_table` in tests/experiments/benchmarks/beans_bats_published.py
(lines 215-231) writes file, label and split only. Deleting or regenerating
calls.csv destroys the groups. This module only reads it.

THE GRID, AND WHERE ITS SETTINGS COME FROM

The source's own preprocessing before its summary statistics: torchaudio MFCC,
20 coefficients over 500 frames at 250 kHz, n_fft 0.05 s, hop 0.01 s, 128 mel
bands, power 2. That is `mfcc_stats` in
tests/experiments/benchmarks/beans_bats_published.py (lines 193-214), which is
itself the published `_get_spectrogram(return_mfcc=True)` plus `spec2feats`
from github.com/earthspecies/beans (commit b278b1d9).

`mfcc_stats` returns the 80 summary statistics (mean, SD, min and max of each
coefficient over the 500 frames), not the grid. `mfcc_grid` below stops one
step earlier and returns the intermediate spectrogram-style grid itself, with
the same settings, as (500 time steps, 20 features).

Three details of that code the grid inherits:

- A call shorter than 5 s is padded with zero FRAMES up to 500. The published
  code lets those zero frames enter its four statistics, so the grid keeps
  them. They are padding, not missing values: nothing imputes them.
- A call shorter than one FFT window (12,500 samples, 0.05 s) is zero-padded
  as a waveform first.
- A call longer than 5 s is cut, not resampled.

The benchmark scripts are never edited, so the audio reader and the MFCC
settings are copied here rather than imported.
"""

import argparse
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np

__all__ = ['BEANS_CALLS_COLUMNS', 'BEANS_GRID_FRAMES', 'BEANS_GRID_COEFFS',
           'BEANS_LABELS', 'BEANS_N_CALLS', 'ZIP_BYTES', 'ZIP_URL',
           'beans_bats_dir', 'build_grid', 'fetch_audio', 'grid_path',
           'load_calls', 'load_grid', 'mfcc_grid', 'read_call', 'unzip_audio']

# github.com/earthspecies/beans, the file the published --stage fetch reads.
ZIP_URL = ('https://storage.googleapis.com/ml-bioacoustics-datasets/'
           'egyptian_fruit_bats.zip')
ZIP_BYTES = 5246087171

# datasets.yml in the BEANS repository fixes this order; it is the order the
# published code maps a label through. The per-series loader does not use it
# for the class coding (one rule covers every per-series dataset), but the
# emitter ids are checked against it so a changed calls.csv is caught.
BEANS_LABELS = [111, 210, 211, 215, 216, 220, 226, 228, 230, 231]
BEANS_N_CALLS = 10000
BEANS_CALLS_COLUMNS = ('file', 'label', 'split', 'source_recording',
                       'recording_time', 'group_60s')

# beans_bats_published.py lines 70-73, and what they work out to.
SAMPLE_RATE = 250_000
MAX_DURATION = 5
FFT_SIZE_IN_SECS = 0.05
HOP_LENGTH_IN_SECS = 0.01
N_MELS = 128
BEANS_GRID_COEFFS = 20                                   # n_mfcc: the features
BEANS_GRID_FRAMES = int(MAX_DURATION * int(1 / HOP_LENGTH_IN_SECS))   # 500

_DEFAULT_DIR = Path('/Volumes/seagate/benchmarks_protocol/beans_bats')

# Built once per process, as in the published code's module-level singleton.
_MFCC = None


def beans_bats_dir(data_dir: Optional[str] = None) -> Path:
    """Where the BEANS bats files live. KIRBY_BEANS_DIR is the same variable
    the published script reads, so both see one folder."""
    env = os.environ.get('KIRBY_BEANS_DIR')
    if env:
        return Path(env)
    if data_dir is not None:
        return Path(data_dir)
    return _DEFAULT_DIR


def grid_path(data_dir: Optional[str] = None) -> Path:
    """The (10 000, 500, 20) float32 grid. A different file from the
    published views/mfcc_stats.npy, which holds the 80 statistics."""
    return beans_bats_dir(data_dir) / 'views' / 'mfcc_grid.npy'


def _log(msg):
    print('%s %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


# ── the audio ─────────────────────────────────────────────────────────────

def fetch_audio(data_dir: Optional[str] = None, unzip: bool = True) -> Path:
    """Download egyptian_fruit_bats.zip, resuming a part file, then unzip it.

    Resumable twice over: the download continues the .part file from its
    current size with an HTTP Range request, and the unzip skips any WAV
    already written at its full size. Nothing is deleted.

    Returns the audio folder. Needs 5.25 GB for the zip and 18.8 GB unzipped.
    """
    d = beans_bats_dir(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    zp = d / 'egyptian_fruit_bats.zip'
    if zp.exists() and zp.stat().st_size == ZIP_BYTES:
        _log('zip already complete at %s' % zp)
    else:
        part = zp.with_suffix('.zip.part')
        have = part.stat().st_size if part.exists() else 0
        if have > ZIP_BYTES:
            raise ValueError(
                '%s is %d bytes, larger than the published zip (%d). Delete it '
                'and fetch again.' % (part, have, ZIP_BYTES))
        while have < ZIP_BYTES:
            _log('downloading bytes %d-%d of %d (%.1f%% done) to %s'
                 % (have, ZIP_BYTES - 1, ZIP_BYTES, 100.0 * have / ZIP_BYTES,
                    part))
            req = urllib.request.Request(
                ZIP_URL, headers={'Range': 'bytes=%d-' % have})
            with urllib.request.urlopen(req, timeout=120) as r:
                status = getattr(r, 'status', None) or r.getcode()
                if have and status != 206:
                    raise OSError(
                        'the server answered %s, not 206, so it will not resume '
                        'a part download. Delete %s and fetch again from 0.'
                        % (status, part))
                with open(part, 'ab') as f:
                    while True:
                        chunk = r.read(1 << 22)
                        if not chunk:
                            break
                        f.write(chunk)
            got = part.stat().st_size
            if got == have:
                raise OSError('the download stopped at %d of %d bytes and made '
                              'no progress on this try.' % (got, ZIP_BYTES))
            have = got
        os.replace(part, zp)
        _log('zip written: %s' % zp)
    if unzip:
        unzip_audio(data_dir)
    return d / 'audio'


def unzip_audio(data_dir: Optional[str] = None) -> Path:
    """Extract the WAVs (and annotations.csv) from the zip, skipping files
    already written at their full size. Members with an absolute path or a
    '..' step are refused, so a changed archive cannot write outside the
    folder."""
    d = beans_bats_dir(data_dir)
    zp = d / 'egyptian_fruit_bats.zip'
    if not zp.exists():
        raise FileNotFoundError(
            '%s missing. Run: python -m kirby.datasets.per_series_beans_bats '
            'fetch' % zp)
    done = skipped = 0
    with zipfile.ZipFile(zp) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir():
                continue
            p = Path(name)
            if p.is_absolute() or '..' in p.parts:
                raise ValueError('%s holds a member outside the folder: %s'
                                 % (zp, name))
            target = d / p
            if target.exists() and target.stat().st_size == info.file_size:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, 'wb') as out:
                while True:
                    chunk = src.read(1 << 22)
                    if not chunk:
                        break
                    out.write(chunk)
            done += 1
            if done % 500 == 0:
                _log('  %d files written, %d already there' % (done, skipped))
    _log('unzipped: %d files written, %d already there, under %s'
         % (done, skipped, d))
    return d / 'audio'


def read_call(name: str, data_dir: Optional[str] = None) -> np.ndarray:
    """One call as a float32 mono waveform at 250 kHz.

    Copied from AudioSource.read (beans_bats_published.py lines 152-162):
    scipy.io.wavfile, the rate checked, and the channels averaged as the
    published loader's torch.mean(waveform, dim=0) does.
    """
    from scipy.io import wavfile
    d = beans_bats_dir(data_dir)
    sr, w = wavfile.read(str(d / 'audio' / name))
    if sr != SAMPLE_RATE:
        raise ValueError('%s: %d Hz, expected %d' % (name, sr, SAMPLE_RATE))
    w = np.asarray(w, np.float32)
    if w.ndim == 2:
        w = w.mean(axis=1)
    return w


# ── the grid ──────────────────────────────────────────────────────────────

def mfcc_grid(waveform: np.ndarray) -> np.ndarray:
    """One call's spectrogram-style grid: (500 time steps, 20 features).

    The settings and every padding step are `mfcc_stats`
    (beans_bats_published.py lines 193-214); this function returns the
    intermediate grid instead of the 80 summary statistics.
    """
    global _MFCC
    import torch
    import torch.nn.functional as F
    import torchaudio
    n_fft = int(FFT_SIZE_IN_SECS * SAMPLE_RATE)
    hop = int(HOP_LENGTH_IN_SECS * SAMPLE_RATE)
    if _MFCC is None:
        _MFCC = torchaudio.transforms.MFCC(
            sample_rate=SAMPLE_RATE, n_mfcc=BEANS_GRID_COEFFS,
            melkwargs={'n_mels': N_MELS, 'n_fft': n_fft, 'hop_length': hop,
                       'power': 2.0})
    x = torch.from_numpy(np.asarray(waveform, np.float32)).unsqueeze(0)
    if x.shape[1] < n_fft:
        x = F.pad(x, (0, n_fft - x.shape[1]))
    spec = _MFCC(x)
    spec = spec[0, :, :BEANS_GRID_FRAMES]
    if spec.shape[1] < BEANS_GRID_FRAMES:
        spec = F.pad(spec, (0, BEANS_GRID_FRAMES - spec.shape[1]))
    # (coefficients, frames) -> (time steps, features), features last.
    return np.ascontiguousarray(spec.numpy().T.astype(np.float32))


def load_calls(data_dir: Optional[str] = None):
    """calls.csv as a DataFrame, with its columns checked.

    Raises when group_60s is gone, because nothing rebuilds it.
    """
    import pandas as pd
    p = beans_bats_dir(data_dir) / 'calls.csv'
    if not p.exists():
        raise FileNotFoundError(
            '%s missing. It is the only copy of the BEANS bats groups '
            '(group_60s) and nothing in this repository rebuilds that column: '
            'calls_table in tests/experiments/benchmarks/beans_bats_published.py '
            'writes file, label and split only. Restore the file from a backup; '
            'do not regenerate it.' % p)
    calls = pd.read_csv(p)
    missing = [c for c in BEANS_CALLS_COLUMNS if c not in calls.columns]
    if missing:
        raise ValueError(
            '%s is missing the column(s) %s. group_60s is the only copy of the '
            'groups and nothing rebuilds it, so this file has been overwritten '
            'by a shorter one. Restore it from a backup.' % (p, missing))
    if len(calls) != BEANS_N_CALLS:
        raise ValueError('%s has %d rows, expected %d calls'
                         % (p, len(calls), BEANS_N_CALLS))
    got = sorted(int(v) for v in calls['label'].unique())
    if got != sorted(BEANS_LABELS):
        raise ValueError('%s holds emitters %s, expected the 10 BEANS emitters '
                         '%s' % (p, got, sorted(BEANS_LABELS)))
    return calls


def build_grid(data_dir: Optional[str] = None, save_every: int = 250) -> Path:
    """Write views/mfcc_grid.npy, (10 000, 500, 20) float32, one call at a time.

    Resumable: the array is a memory-mapped .npy written in place, and a
    companion .done.npy records which calls are finished. Re-running continues
    where it stopped. 400 MB on disk.
    """
    calls = load_calls(data_dir)
    out = grid_path(data_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name('mfcc_grid.partial.npy')
    done_p = out.with_name('mfcc_grid.done.npy')
    if out.exists():
        _log('grid already at %s' % out)
        return out
    n = len(calls)
    shape = (n, BEANS_GRID_FRAMES, BEANS_GRID_COEFFS)
    if part.exists():
        X = np.lib.format.open_memmap(part, mode='r+')
        if X.shape != shape:
            raise ValueError('%s has shape %s, expected %s. Delete it and build '
                             'again.' % (part, X.shape, shape))
    else:
        X = np.lib.format.open_memmap(part, mode='w+', dtype=np.float32,
                                      shape=shape)
    done = (np.load(done_p) if done_p.exists()
            else np.zeros(n, dtype=bool))
    if done.shape != (n,):
        raise ValueError('%s has shape %s, expected (%d,). Delete it and build '
                         'again.' % (done_p, done.shape, n))
    todo = np.where(~done)[0]
    _log('mfcc grid: %d of %d calls to do' % (len(todo), n))
    t0 = time.time()
    for k, i in enumerate(todo):
        X[i] = mfcc_grid(read_call(str(calls.file[i]), data_dir))
        done[i] = True
        if (k + 1) % save_every == 0:
            X.flush()
            np.save(done_p, done)
            _log('  %d / %d calls, %.0f s' % (k + 1, len(todo),
                                              time.time() - t0))
    X.flush()
    np.save(done_p, done)
    del X
    if not done.all():
        raise RuntimeError('%d calls still unread' % int((~done).sum()))
    os.replace(part, out)
    done_p.unlink()
    _log('grid written: %s' % out)
    return out


def load_grid(data_dir: Optional[str] = None, mmap: bool = False) -> np.ndarray:
    """The finished (10 000, 500, 20) float32 grid.

    Raises with the command that builds it when it is not there.
    """
    p = grid_path(data_dir)
    if not p.exists():
        d = beans_bats_dir(data_dir)
        have_audio = (d / 'audio').is_dir() and any((d / 'audio').iterdir())
        steps = ('python -m kirby.datasets.per_series_beans_bats grid'
                 if have_audio else
                 'python -m kirby.datasets.per_series_beans_bats fetch, then '
                 'python -m kirby.datasets.per_series_beans_bats grid')
        raise FileNotFoundError(
            '%s missing: BEANS bats has no input on disk until the audio is '
            'fetched and the grid is built. Run: %s' % (p, steps))
    X = np.load(p, mmap_mode='r' if mmap else None)
    want = (BEANS_N_CALLS, BEANS_GRID_FRAMES, BEANS_GRID_COEFFS)
    if X.shape != want:
        raise ValueError('%s has shape %s, expected %s' % (p, X.shape, want))
    return X


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('step', choices=['fetch', 'unzip', 'grid'])
    ap.add_argument('--data-dir', default=None)
    a = ap.parse_args(argv)
    if a.step == 'fetch':
        fetch_audio(a.data_dir)
    elif a.step == 'unzip':
        unzip_audio(a.data_dir)
    else:
        build_grid(a.data_dir)
    return 0


if __name__ == '__main__':
    sys.exit(_main())
