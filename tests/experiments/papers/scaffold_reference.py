"""Describe both FLAb reference calculations without selecting either one.

Positions are zero-based. The writer's columns index the joined sequence before
dropping nonstandard positions. Reference IDs include the chain and position of
each retained residue. The ordered input ID also distinguishes row order.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json


def _digest(values):
    return sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


def _chain(rows, saved, alphabet):
    counts = Counter(rows)
    mode, count = counts.most_common(1)[0]
    bad = Counter(i for row in rows for i, aa in enumerate(row) if aa not in alphabet)
    return mode, dict(lengths=sorted(set(map(len, rows))), missing=counts[''],
                      nonstandard_residues=sum(bad.values()), nonstandard_positions=sorted(bad),
                      mode_count=count, modes=sum(n == count for n in counts.values()),
                      matches_loader_reference=None if saved is None else mode == saved)


def _summary(changes, annotations, distances, alphabet):
    counts = Counter(len(row) for row in changes)
    singles = defaultdict(set)
    for row in changes:
        if len(row) == 1:
            chain, pos, wt, aa = row[0]
            if wt in alphabet and aa in alphabet and aa != wt:
                singles[chain, pos].add(aa)
    return dict(unchanged=counts[0], single=counts[1], multiple=len(changes) - counts[0] - counts[1],
                mutation_counts=dict(sorted(counts.items())), single_positions=len(singles),
                positions_with_19_alternates=sum(len(s) == 19 for s in singles.values()),
                annotation_mismatches=None if annotations is None else
                sum(sorted(a) != sorted(b) for a, b in zip(changes, annotations, strict=True)),
                distance_mismatches=None if distances is None else
                sum(int(len(a) != d) for a, d in zip(changes, distances, strict=True)))


def report(data):
    """Read a FLAb or antibody survey dictionary without returning raw sequences.

    Aligned means both chains are complete and have fixed lengths. No consensus
    is reported when the writer cannot align even the heavy chains. If chain
    boundaries shift, the joined columns have no common chain coordinates.
    """
    from experiments.similarity_metrics import scaffold_reps as sr
    from kirby.datasets.flab import _extract_mutations

    heavy = [s or '' for s in data['heavy_seqs']]
    light = [s or '' for s in data['light_seqs']] if data.get('light_seqs') is not None else []
    if not heavy or (light and len(heavy) != len(light)):
        raise ValueError('Expected one heavy sequence per sample and matching light rows if supplied')
    rows = {'heavy': heavy, 'light': light or [''] * len(heavy)}
    modes = {}
    result = dict(samples=len(heavy), ordered_input_id=_digest([heavy, light]), consensus=None)
    for chain, values in rows.items():
        modes[chain], result[chain] = _chain(values, data.get('wildtype_' + chain), sr.AAI)
    result['aligned'] = all(len(result[c]['lengths']) == 1 and not result[c]['missing'] for c in rows)

    annotations = data.get('mutations')
    if annotations is not None:
        annotations = [[(m['chain'], m['pos'], m['wt_aa'], m['mut_aa']) for m in row]
                       for row in annotations]
    distances = data.get('edit_distances')
    changes = [[(c, m['pos'], m['wt_aa'], m['mut_aa']) for c in rows
                for m in _extract_mutations(rows[c][i], modes[c])] for i in range(len(heavy))]
    reference = [(c, i, aa) for c in rows for i, aa in enumerate(modes[c])]
    result['whole_chain'] = dict(_summary(changes, annotations, distances, sr.AAI),
                                 reference_id=_digest(reference))

    joined = [h + l for h, l in zip(heavy, rows['light'])]
    uses_light = bool(light and len(set(map(len, joined))) == 1)
    seqs = joined if uses_light else heavy
    if result['heavy']['missing'] or len(set(map(len, seqs))) != 1:
        return result
    # Use the actual writer, including its tie order, heavy-only fallback and dropped columns.
    matrix, wt, mutations = sr.encode_sequences({'heavy_seqs': heavy, 'light_seqs': light})
    kept, dropped, ties = [], [], []
    for i, column in enumerate(zip(*seqs)):
        counts = Counter(column)
        if any(aa not in sr.AAI for aa in counts):
            dropped.append(i)
            continue
        kept.append(i)
        if list(counts.values()).count(max(counts.values())) > 1:
            ties.append(i)
    if len(kept) != matrix.shape[1]:
        raise ValueError('Retained positions disagree with the scaffold encoder')
    width = len(sr.PROP_SCALES)
    writer = result['consensus'] = dict(uses_light=uses_light, retained_positions=kept,
                                       dropped_positions=dropped, tied_positions=ties,
                                       widths=dict(dphyschem=width, dphyschem_pos=width * len(kept)))
    # Equal joined lengths need not imply a fixed boundary between the two chains.
    if len(result['heavy']['lengths']) != 1:
        return result
    split = len(heavy[0])
    positions = [('heavy', i) if i < split else ('light', i - split) for i in kept]
    aa = {code: residue for residue, code in sr.AAI.items()}
    reference = [(c, pos, aa[wt[i]]) for i, (c, pos) in enumerate(positions)]
    writer['reference_id'] = _digest(reference)
    writer['mode_difference_positions'] = {
        chain: [p for c, p, a in reference if c == chain and a != modes[c][p]] for chain in rows}
    changes = [[(*positions[i], aa[old], aa[new]) for i, old, new in row] for row in mutations]
    writer.update(_summary(changes, annotations, distances, sr.AAI))
    return result
