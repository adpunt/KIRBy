"""Read-only checks for ordered antibody views and their mutation inputs."""
import hashlib
import json
from numbers import Integral
from pathlib import Path
import re

from experiments.papers.representation_cache import _stamp, check_vector


def _chains(heavy, light):
    if not isinstance(heavy, (list, tuple)) or not heavy:
        raise ValueError('Missing ordered heavy chains')
    # The survey loader represents unpaired samples with empty light chains.
    if light is None:
        light = [''] * len(heavy)
    if not isinstance(light, (list, tuple)) or len(light) != len(heavy):
        raise ValueError('Expected one light chain entry per heavy chain')
    for seqs in (heavy, light):
        if any(not isinstance(s, str) or '\n' in s or '\r' in s for s in seqs):
            raise ValueError('Invalid antibody sequence in the ordered inputs')
    if not all(heavy):
        raise ValueError('Missing heavy chain')
    return heavy, light


def survey_path(cache, heavy_seqs, light_seqs, name):
    """Mirror antibody_baseline_survey._rep_cache_path without creating a directory."""
    heavy, light = _chains(heavy_seqs, light_seqs)
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError('Expected an antibody view name')
    content = '\n'.join(heavy) + '\n\n' + '\n'.join(light)
    key = hashlib.sha256(content.encode()).hexdigest()[:16]
    return Path(cache) / 'reps' / f'ab_{key}' / f'{name}.npy'


# Only the explicit compute-node check writes this record. The queue cannot
# reconstruct the survey name from the folder's different sample-order hash.
# The loader never reads this record to accept or replace an array.
SURVEY_RECORD = '_antibody_survey.json'


def ordered_record(settings, task, key, order, *, prefix):
    """Bind a scheduling hint to the exact first build and its ordered inputs."""
    from experiments.papers.representation_cache import first_build_request

    if not isinstance(key, str) or not re.fullmatch(re.escape(prefix) + '[0-9a-f]{16}', key):
        raise ValueError('Expected the ordered survey directory name')
    root = Path(settings['cache_dir']).parent
    request = first_build_request(root, settings, task)
    payload = json.dumps([request, key, order]).encode()
    return {'survey': key, 'request_and_order': hashlib.sha256(payload).hexdigest()}


def survey_record(settings, task, key, order):
    return ordered_record(settings, task, key, order, prefix='ab_')


def missing_survey_copies(settings, task, folder, names, *, record=None):
    return missing_ordered_copies(settings, task, folder, names, record=record,
                                  filename=SURVEY_RECORD, make_record=survey_record)


def _comparison_id(record, path, other):
    """Scheduling only. Mount device numbers may differ across ARC and HTC."""
    source, survey = _stamp(path), _stamp(other)
    if source is None or survey is None or source[:2] == survey[:2]:
        raise ValueError(f'Expected two independent copies for {path}')
    fields = [record['request_and_order'], path.name, source[1:], survey[1:]]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def different_copies(settings, folder, names, record, samples):
    """Compare on an allocated CPU, outside the ledger lock. Never modify a view."""
    import numpy as np
    from kirby.representations.antibody import ANTIBODY_REPS
    from kirby.representations.mutation import MUTATION_REPS

    different = {}
    for name in names:
        if name not in ANTIBODY_REPS or name in MUTATION_REPS or name == 'esm2_entropy_top20':
            continue
        path = folder / f'{name}.npy'
        other = Path(settings['shared_cache']) / 'reps' / record['survey'] / path.name
        before = _comparison_id(record, path, other)
        values = np.lib.format.open_memmap(path, mode='r')
        check_vector(path, values, samples)
        if not _same_values(values, other, samples):
            different[name] = before
        if before != _comparison_id(record, path, other):
            raise ValueError(f'Files changed while comparing {path}')
    return different


def missing_ordered_copies(settings, task, folder, names, *, record, filename, make_record):
    """An older link with no ordered survey copy requires a private build.

    Recheck the linked source, folder order and survey absence at dispatch.
    An optional CPU comparison identifies different copies without loading
    arrays in the queue. The build always verifies the values independently.
    """
    from experiments.papers import representation_cache as views

    if record is None:
        marker = folder / filename
        if not marker.is_file():
            return ()
        if (marker.is_symlink() or marker.stat().st_nlink != 1
                or marker.stat().st_size > 512):
            raise ValueError(f'Invalid survey record at {marker}')
        record = json.loads(marker.read_bytes())
    cache = Path(settings['cache_dir'])
    shared = Path(settings['shared_cache']).absolute()
    if (folder != cache / 'rep_cache' / task or cache.is_symlink()
            or folder.is_symlink() or folder.parent.is_symlink()
            or not isinstance(record, dict)):
        raise ValueError('Expected a private view folder and survey record')
    record = dict(record)
    different = record.pop('different_copies', {}) if filename == SURVEY_RECORD else {}
    if not isinstance(different, dict):
        raise ValueError('Invalid survey comparison record')
    key = record.get('survey')
    if record != make_record(settings, task, key, views._stored_order(folder)):
        raise ValueError(f'Changed survey request or sample order for {task}')
    missing = []
    for name in names:
        path = folder / f'{name}.npy'
        if name == 'esm2_entropy_top20' or not path.is_symlink():
            continue
        source, older = views._source(path)
        if source != shared / 'rep_cache' / task / path.name:
            raise ValueError(f'Check the shared folder of {path}')
        if older:
            other = shared / 'reps' / key / path.name
            try:
                other.lstat()
            except FileNotFoundError:
                missing.append(name)
            else:
                # An alias of the original cannot confirm its order.
                if other.is_symlink() or other.samefile(path):
                    missing.append(name)
                elif name in different and different[name] == _comparison_id(record, path, other):
                    missing.append(name)
    return tuple(missing)


def rebuild_reason(source, values, heavy, light):
    """Identify ambiguous older placeholders, never infer a failed fit from zeros alone."""
    import numpy as np

    name = source.stem
    if name == 'structural':
        if (values.shape[1] != 28 or not np.isfinite(values).all()
                or any(np.any(~np.any(values[:, start:end], axis=1))
                       for start, end in ((0, 15), (15, 20), (20, 28)))):
            return 'older structure or component predictions need verification'
        return None
    if name not in ('esm3', 'esm3_cdr', 'saprot', 'saprot_cdr'):
        return None
    heavy, light = _chains(heavy, light)
    width = 1536 if name.startswith('esm3') else 1280
    parts = [heavy, light] if any(light) else [heavy]
    if values.shape != (len(heavy), width * len(parts)):
        return 'embedding width or sample count differs from the sequence list'
    for offset, sequences in enumerate(parts):
        block = values[:, offset * width:(offset + 1) * width]
        valid = np.isfinite(block).all(axis=1) & np.any(block, axis=1)
        if any(seq and not ok for seq, ok in zip(sequences, valid)):
            return 'earlier embedding for a nonempty sequence needs verification'
    if name.startswith('saprot'):
        from kirby.representations.protein import _check_3di, _seq_hash

        # A valid-looking SaProt embedding can come from placeholder 3Di tokens.
        # Never call the builder while checking the source directory.
        folder = source.parents[2] / 'prostt5_3di'
        try:
            built = source.stat().st_mtime_ns
            for seq in {s.upper().strip() for s in (*heavy, *light) if s}:
                tokens = folder / f'{_seq_hash(seq)}.3di'
                before = _stamp(tokens)
                if (before is None or before[2] > 4096 or tokens.is_symlink()
                        or before[3] > built):
                    return 'missing or newer original ProstT5 predictions'
                _check_3di(tokens.read_text(), seq)
                if before != _stamp(tokens):
                    return 'ProstT5 predictions changed during verification'
        except (ValueError, OSError):
            return 'unverified original ProstT5 predictions'
    return None


def mutation_identity(heavy_seqs, light_seqs, mutations):
    """Bind the ordered chain pairs to the ordered mutation records used at build time.

    An empty list describes a sample without a mutation. Missing records cannot
    establish the inputs of an earlier build, even when both sequences match.
    """
    heavy, light = _chains(heavy_seqs, light_seqs)
    if not isinstance(mutations, (list, tuple)) or len(mutations) != len(heavy):
        raise ValueError('Expected mutation records for every antibody sample')
    digest = hashlib.sha256()
    for i, (h, l, records) in enumerate(zip(heavy, light, mutations)):
        if not isinstance(records, (list, tuple)):
            raise ValueError(f'Missing mutation records for sample {i}')
        normalized = []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f'Invalid mutation record for sample {i}')
            chain, pos = record.get('chain'), record.get('pos')
            if (not isinstance(chain, str) or chain not in ('heavy', 'light')
                    or not isinstance(pos, Integral) or isinstance(pos, bool) or pos < 0):
                raise ValueError(f'Invalid mutation chain or position for sample {i}')
            for key in ('wt_aa', 'mut_aa'):
                aa = record.get(key)
                if not isinstance(aa, str) or len(aa) != 1 or aa.isspace():
                    raise ValueError(f'Invalid mutation field {key} for sample {i}')
            sequence = h if chain == 'heavy' else l
            # FLAb can report deletions beyond the end of the mutant sequence.
            if not sequence or (pos >= len(sequence) and record['mut_aa'] != '-'):
                raise ValueError(f'Missing chain or invalid mutation position for sample {i}')
            # Preserve additional source fields such as pdb and experiment.
            normalized.append(dict(record, pos=int(pos)))
        try:
            sample = json.dumps([h, l, normalized], sort_keys=True, allow_nan=False,
                                separators=(',', ':'))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid mutation metadata for sample {i}') from exc
        digest.update(sample.encode() + b'\n')
    if not any(mutations):
        raise ValueError('No mutation records for this view')
    return digest.hexdigest()


def _same_values(values, other, samples):
    """Compare at the loader's precision with bounded temporary arrays."""
    import numpy as np
    from experiments._shared import as_rep_dtype

    stored = np.lib.format.open_memmap(other, mode='r')
    check_vector(other, stored, samples)
    if values.shape != stored.shape:
        return False
    sample_bytes = max(values.nbytes, stored.nbytes) // len(stored)
    batch = max(1, (4 * 1024 * 1024) // sample_bytes)
    for start in range(0, len(stored), batch):
        block = slice(start, start + batch)
        current = as_rep_dtype(values[block])
        earlier = as_rep_dtype(stored[block])
        if current.dtype != earlier.dtype or not np.array_equal(current, earlier, equal_nan=True):
            return False
    return True


def matches_survey(cache, path, values, heavy_seqs, light_seqs):
    """Check the loaded view against an independent survey file in the same order.

    This verifies array agreement only. The survey skips static entropy and
    its sequence key cannot verify the original mutation records.
    """
    from kirby.representations.antibody import ANTIBODY_REPS
    from kirby.representations.mutation import MUTATION_REPS

    path = Path(path)
    name = path.stem
    if (path.suffix != '.npy' or name not in ANTIBODY_REPS
            or name in MUTATION_REPS or name == 'esm2_entropy_top20'):
        return False
    try:
        other = survey_path(cache, heavy_seqs, light_seqs, name)
        if not path.is_file() or other.is_symlink() or not other.is_file():
            return False
        source, survey = _stamp(path), _stamp(other)
        if source is None or survey is None or source[:2] == survey[:2]:
            return False
        check_vector(path, values, len(heavy_seqs))
        if not _same_values(values, other, len(heavy_seqs)):
            return False
        return source == _stamp(path) and survey == _stamp(other)
    except (OSError, ValueError, EOFError, OverflowError):
        return False
