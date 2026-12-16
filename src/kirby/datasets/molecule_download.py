"""Download a file of molecules and write the one list a pretraining set reads.

Why this exists. Section 5 of PRETRAINING_IMPLEMENTATION_HANDOFF_2026-12-15.md
records two things as not wired: a download for the 11,000,000-molecule set, and
a set of molecules with no measured property. The second is
`pretrain_corpora.compose_unlabelled`, which reads its molecules from a file. This
module is what puts a file there.

What it does not do. It names no source. Which molecules the network pretrains on
is the owner's to name, and the two counts her table gives come from releases this
code has never held:

  2,084,472   section 9.2 records this as ChEMBL v30 whole, exactly SELFormer's
              published protocol. The ChEMBL code in this repository fetches IC50
              measurements from the top `max_targets` targets of one species at a
              time (src/kirby/datasets/chembl_bioactivity.py:208-231) and caps at
              `max_compounds` unique compounds per species (:299-305), so it
              selects molecules by having a measurement at a top-ranked target
              rather than by being in a release. It cannot produce this set.

 11,000,000   a ZINC15 download beside ChEMBL, which the GROVER and the ChemBERTa
              rows of her table both need.

So every argument that says where the molecules come from is required and has no
default. A wrong source is a set of molecules nobody can reconstruct later, and the
cost of noticing late is a rebuild of every representation.

Why the order of the written list matters. A representation is cached as one file
per representation under a hash of the joined SMILES list
(tests/find_best_hybrid_molecular.py:653), one row per molecule in that list's
order. Reordering the list changes the hash, so every representation is built
again. Her section 9.4 states the rule: each list is fixed and written down before
the first job runs. `write_molecule_list` therefore writes the list once, refuses
to overwrite it, and writes a companion record holding the count and the hash the
representation cache will key on, so a later run can check it is reading the same
list rather than a reordered one.

Nothing here is run by the test suite against the network.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, List, Optional

from kirby.paths import data_dir

#: How many bytes are read at a time while a download streams to disk.
_CHUNK_BYTES = 1 << 20


def download_dir(name: str) -> Path:
    """The folder a named molecule download lives in.

    Under the data root, never the cache root: src/kirby/paths.py:7-13 reserves
    $KIRBY_DATA_DIR for downloaded datasets on a large external volume, and these
    files are large. `name` is the caller's short name for the source, for example
    the release a list came from.
    """
    if not name or not str(name).strip():
        raise ValueError('download_dir needs a short name for the source.')
    return data_dir('molecule_downloads', str(name).strip())


def download_file(url: str, name: str, filename: Optional[str] = None,
                  timeout: int = 300, force: bool = False) -> Path:
    """Stream one file to `download_dir(name)` and return where it landed.

    Returns the cached file untouched when it is already there, unless `force`.
    Streams rather than holding the body in memory, because these files are large;
    writes to a temporary name and moves it into place, so an interrupted download
    never leaves a short file looking complete.

    No URL is built here and none is guessed. The caller passes the exact one.
    """
    if not url or not str(url).startswith(('http://', 'https://')):
        raise ValueError(
            f'download_file needs a full http or https URL; got {url!r}. This '
            f'module builds no URL and guesses no release.')
    if filename is None:
        filename = url.rstrip('/').split('/')[-1]
    if not filename:
        raise ValueError(f'no filename could be taken from {url!r}; pass one.')

    folder = download_dir(name)
    folder.mkdir(parents=True, exist_ok=True)
    cached = folder / filename
    if cached.exists() and not force:
        print(f'  [molecule_download] {name}: {cached} is already here '
              f'({cached.stat().st_size} bytes)')
        return cached

    import requests

    tmp = folder / (filename + f'.part.{os.getpid()}')
    print(f'  [molecule_download] {name}: fetching {url}')
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        written = 0
        with tmp.open('wb') as fh:
            for chunk in resp.iter_content(chunk_size=_CHUNK_BYTES):
                if chunk:
                    fh.write(chunk)
                    written += len(chunk)
    os.replace(tmp, cached)
    print(f'  [molecule_download] {name}: wrote {written} bytes to {cached}')
    return cached


def read_smiles_field(path, field: Optional[str] = None, sep: Optional[str] = None,
                      has_header: Optional[bool] = None) -> List[str]:
    """The SMILES of one downloaded file, in the file's own order.

    Reads plain text or gzip, by the suffix. Nothing is sorted, deduplicated or
    standardized: the file's order is kept, for the reason in this module's
    docstring.

    Args:
        field: which field of each line holds the SMILES, as a name when the file
            has a header or as a zero-based position when it does not. REQUIRED,
            no default: a ZINC tranche file and a ChEMBL export do not put it in
            the same place, and reading the wrong field yields a list of
            identifiers that still looks like a list.
        sep: the field separator. REQUIRED, no default, for the same reason.
            Pass None only for one SMILES per line, which is `sep=''`.
        has_header: whether the first line names the fields. REQUIRED, no default:
            guessing it either drops a molecule or keeps a header as one.
    """
    if field is None:
        raise ValueError(
            'read_smiles_field needs field: which field of each line holds the '
            'SMILES, by name with a header or by position without one. Reading '
            'the wrong field gives a list of identifiers that still looks like a '
            'list of molecules, so there is no default.')
    if sep is None:
        raise ValueError(
            "read_smiles_field needs sep: the field separator, or '' for one "
            'SMILES per line. There is no default.')
    if has_header is None:
        raise ValueError(
            'read_smiles_field needs has_header (True or False): whether the '
            'first line names the fields. Guessing it either drops a molecule or '
            'keeps a header as one.')

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'{p} does not exist.')
    opener = gzip.open if p.suffix.lower() == '.gz' else open

    out: List[str] = []
    index: Optional[int] = None
    with opener(p, 'rt') as fh:
        for i, raw in enumerate(fh):
            line = raw.rstrip('\n').rstrip('\r')
            if not line.strip():
                continue
            parts = [line] if sep == '' else line.split(sep)
            if i == 0 and has_header:
                names = [x.strip().strip('"').lower() for x in parts]
                if isinstance(field, int):
                    index = field
                else:
                    want = str(field).strip().lower()
                    if want not in names:
                        raise ValueError(
                            f'{p}: no field named {field!r} in its header '
                            f'{names}.')
                    index = names.index(want)
                continue
            if index is None:
                if isinstance(field, int):
                    index = field
                else:
                    raise ValueError(
                        f'{p}: field was given as the name {field!r} and '
                        f'has_header is False, so no header names it. Pass the '
                        f'position instead.')
            if index >= len(parts):
                raise ValueError(
                    f'{p} line {i + 1}: field {index} asked for, {len(parts)} '
                    f'fields present. Check sep={sep!r}.')
            value = parts[index].strip().strip('"')
            if value:
                out.append(value)
    if not out:
        raise ValueError(f'{p}: no SMILES read.')
    return out


def molecule_list_hash(smiles: Iterable[str]) -> str:
    """The key the representation cache will file this list under.

    The same computation as tests/find_best_hybrid_molecular.py:653: the first 16
    hex characters of a sha256 of the SMILES joined by newlines. It is recorded
    beside a written list so a later run can tell it is reading the same list in
    the same order, rather than a reordered one that would rebuild every
    representation.
    """
    joined = '\n'.join(smiles)
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


def write_molecule_list(smiles, path, source: str, force: bool = False) -> Path:
    """Write the fixed list of molecules, one SMILES per line, and its record.

    Refuses to overwrite an existing list unless `force`, because the list is what
    every representation of that set is cached under: rewriting it in a different
    order silently invalidates the whole build.

    Writes `<path>.record.json` beside it, holding the count, the hash the
    representation cache keys on, and the source name. Returns the list's path.
    """
    if not source or not str(source).strip():
        raise ValueError('write_molecule_list needs source: a short name for '
                         'where these molecules came from.')
    smiles = list(smiles)
    if not smiles:
        raise ValueError('write_molecule_list was given no molecules.')

    p = Path(path)
    if p.exists() and not force:
        raise FileExistsError(
            f'{p} already exists. The molecule list is what every representation '
            f'of this set is cached under (one file per representation, keyed by '
            f'a hash of the joined list), so rewriting it in a different order '
            f'invalidates the whole build. Pass force=True only when that rebuild '
            f'is intended.')
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f'.part.{os.getpid()}')
    tmp.write_text('\n'.join(smiles) + '\n')
    os.replace(tmp, p)

    record = {'source': str(source).strip(),
              'n_molecules': len(smiles),
              'rep_cache_key': molecule_list_hash(smiles),
              'path': str(p)}
    p.with_suffix(p.suffix + '.record.json').write_text(
        json.dumps(record, indent=1) + '\n')
    print(f"  [molecule_download] wrote {len(smiles)} molecules to {p} "
          f"(representation cache key {record['rep_cache_key']})")
    return p


def check_molecule_list(path) -> dict:
    """Read a written list back and check it against its own record.

    Raises when the count or the hash differs, naming both, because a list that
    has drifted from its record is a rebuild of every representation rather than
    a mismatch that can be patched.
    """
    p = Path(path)
    record_path = p.with_suffix(p.suffix + '.record.json')
    if not record_path.exists():
        raise FileNotFoundError(f'{record_path} does not exist, so {p} cannot be '
                                f'checked against anything.')
    record = json.loads(record_path.read_text())
    smiles = [line.strip() for line in p.read_text().splitlines() if line.strip()]
    found = {'n_molecules': len(smiles), 'rep_cache_key': molecule_list_hash(smiles)}
    for key in ('n_molecules', 'rep_cache_key'):
        if record.get(key) != found[key]:
            raise ValueError(
                f'{p} does not match its record: {key} is {found[key]!r} in the '
                f'file and {record.get(key)!r} in {record_path}. Every '
                f'representation of this set is cached under the list, so a list '
                f'that has changed is a rebuild, not a mismatch.')
    return record
