"""UCR Crop word counts before classification, fitted with aeon 1.3.0."""
from copy import copy

import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack


def _counts(train, test):
    """Count training words. Unseen prediction words contribute no counts."""
    vocabulary = np.unique(train)

    def count(x):
        values = x.ravel()
        ids = np.searchsorted(vocabulary, values)
        take = np.flatnonzero(ids < len(vocabulary))
        take = take[vocabulary[ids[take]] == values[take]]
        cases = take // x.shape[1]
        return csr_matrix((np.ones(len(take), np.uint32), (cases, ids[take])),
                          shape=(len(x), len(vocabulary)))

    return count(train), count(test), vocabulary


def _bigrams(words, window, bits):
    """Two adjacent non-overlapping windows, kept apart from single words."""
    raw = words.astype(np.uint64, copy=False)
    return (raw[:, :-window] << bits) | raw[:, window:]


def _bigram_name(code, bits):
    first, second = divmod(int(code), 2**bits)
    return f'bigram{first}_{second}'


def _member(i, f, source='raw'):
    length = getattr(f, 'word_length_actual', f.word_length)
    return (f'member{i}_{source}_w{f.window_size}_len{length}_norm{int(f.norm)}'
            f'_{f.binning_method}_dilation{getattr(f, "dilation", 0)}')


def _fast_names(f, prefix):
    """Read the exact fitted mapping, including the reserved repeat marker."""
    names = [None] * f.feature_count
    for word, index in f.relevant_features.items():
        names[index] = f'{prefix}_word{word}'
    if f.remove_repeat_words and names.count(None) == 1:
        names[names.index(None)] = f'{prefix}_suppressed_repeat'
    if None in names:
        raise ValueError('Incomplete fitted SFA feature mapping')
    return names


def _sparse_transform(fitted, x):
    # aeon allocates a dense intermediate even for sparse SFAFast output.
    return vstack([csr_matrix(fitted.transform(x[i:i + 128]))
                   for i in range(0, len(x), 128)], format='csr')


def _tde(fitted, prefix, train, test):
    from sklearn.feature_extraction import DictVectorizer

    # A bigram starting with code zero can have the same packed code as a
    # single word. Recover the two identities from the original sliding words.
    f = copy(fitted)
    f.save_words, f.bigrams = True, False

    def extract(x):
        bags = f.transform(x)[0]

        def labelled_bags():
            for bag in bags:
                if f.levels == 1:
                    yield {f'word{k}': v for k, v in bag.items()}
                elif f._typed_dict:
                    yield {f'word{k}_quadrant{q}': v for (k, q), v in bag.items()}
                else:
                    yield {f'word{k >> f.level_bits}_quadrant{k & f.level_max}': v
                           for k, v in bag.items()}

        return labelled_bags(), f.words

    vectorizer = DictVectorizer(dtype=np.uint32)
    bags, words = extract(train)
    a = vectorizer.fit_transform(bags)
    bags, other = extract(test)
    b = vectorizer.transform(bags)
    yield a, b, [f'{prefix}_{name}' for name in vectorizer.get_feature_names_out()]
    if fitted.bigrams and words.shape[1] > f.window_size:
        a, b, codes = _counts(_bigrams(words, f.window_size, f.word_bits),
                              _bigrams(other, f.window_size, f.word_bits))
        yield a, b, [f'{prefix}_{_bigram_name(c, f.word_bits)}' for c in codes]


def _ensemble(name, s, train, y, test, seed):
    from aeon.classification.dictionary_based import (
        BOSSEnsemble, ContractableBOSS, TemporalDictionaryEnsemble)
    # TDE retries until a 70% training subsample contains two distinct labels.
    if name == 'tde' and (int(0.7 * len(y)) < 2 or len(np.unique(y)) < 2):
        raise ValueError('TDE needs two distinct classes in its training subsample')
    cls = {'boss': BOSSEnsemble, 'cboss': ContractableBOSS,
           'tde': TemporalDictionaryEnsemble}[name]
    ensemble = cls(n_jobs=1, random_state=seed, **s).fit(train, y)
    for i, estimator in enumerate(ensemble.estimators_):
        if name == 'tde':
            f = estimator._transformers[0]
            yield from _tde(f, _member(i, f), train, test)
        else:
            f = estimator._transformer
            yield _sparse_transform(f, train), _sparse_transform(f, test), _fast_names(f, _member(i, f))


def _sliding(f, x):
    from aeon.transformations.collection.dictionary_based._sfa_fast import generate_words
    return generate_words(f.transform_mft(x[:, 0]), False, False, f.window_size,
                          f.breakpoints, f.word_length_actual, f.letter_bits)


def _weasel(s, train, y, test, seed):
    """Respect the requested increment even on sequences shorter than 100."""
    from aeon.classification.dictionary_based import MUSE
    from aeon.transformations.collection.dictionary_based import SFAFast
    from sklearn.feature_selection import chi2
    muse = s.get('use_first_order_differences', False)
    if muse:
        transform = MUSE()._add_first_order_differences
        train, test = transform(train), transform(test)

    member = 0
    for dim in range(train.shape[1]):
        x, z = train[:, dim:dim+1], test[:, dim:dim+1]
        rng = np.random.RandomState((seed + dim) % 2**32)
        for window in range(6, train.shape[2], s['window_inc']):
            if not muse:
                rng = np.random.RandomState(window)
            f = SFAFast(word_length=rng.choice([4, 6]), alphabet_size=s['alphabet_size'],
                        window_size=window, norm=rng.choice([False]), anova=s['anova'],
                        binning_method=(rng.choice(['equi-width', 'equi-depth']) if muse
                                        else 'information-gain'), lower_bounding=not muse,
                        random_state=seed, return_sparse=False, n_jobs=1).fit(x, y)
            prefix = _member(member, f, 'diff1' if dim else 'raw')
            member += 1
            words, other = _sliding(f, x), _sliding(f, z)
            bits = int(f.word_length_actual * f.letter_bits)
            for pair in (False, True):
                if pair:
                    if not s['bigrams'] or words.shape[1] <= window:
                        continue
                    words, other = _bigrams(words, window, bits), _bigrams(other, window, bits)
                a, b, codes = _counts(words, other)
                keep = chi2(a, y)[1] <= s['p_threshold']
                names = [_bigram_name(c, bits) if pair else f'word{c}' for c in codes[keep]]
                yield a[:, keep], b[:, keep], [f'{prefix}_{n}' for n in names]


def _shared_limit(a, b, names, y, limit):
    from sklearn.feature_selection import chi2
    if len(names) <= limit:
        return a, b, names
    # Keep the original feature order. Exact ties follow the fitted SFA order.
    positions = np.sort(np.argsort(chi2(a, y)[1], kind='stable')[:limit])
    return a[:, positions], b[:, positions], [names[i] for i in positions]


def _weasel2(name, s, train, y, test, seed):
    from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2
    fitted = WEASELTransformerV2(n_jobs=1, random_state=seed, **s)
    a = csr_matrix(fitted.fit_transform(train, y))
    names = []
    for i, f in enumerate(fitted.SFA_transformers):
        prefix = _member(i, f, 'diff1' if f.first_difference else 'raw')
        names.extend(_fast_names(f, prefix))
    b = _sparse_transform(fitted, test)
    if name == 'weasel2_shared':
        return _shared_limit(a, b, names, y, s['max_feature_count'])
    return a, b, names


def histograms(name, settings, train, y, test, seed):
    if name in ('weasel2', 'weasel2_shared'):
        return _weasel2(name, settings, train, y, test, seed)
    if name in ('weasel', 'muse'):
        features = _weasel(settings, train, y, test, seed)
    else:
        features = _ensemble(name, settings, train, y, test, seed)
    train_parts, test_parts, names = [], [], []
    for a, b, ids in features:
        train_parts.append(a)
        test_parts.append(b)
        names.extend(ids)
    if not names:
        raise ValueError(f'{name} selected no training words')
    return hstack(train_parts, format='csr'), hstack(test_parts, format='csr'), names
