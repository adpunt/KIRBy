"""Training-fold word histograms. Keep fitted members and channels separate."""
import numpy as np


def candidates():
    def view(name, **settings):
        return dict(name=name, kind="vector", settings=settings, sparse=True,
                    source=("https://github.com/aeon-toolkit/aeon/tree/v1.3.0/"
                            "aeon/classification/dictionary_based"))

    sampled = dict(n_parameter_samples=250, max_ensemble_size=50, min_window=10)
    windows = dict(anova=True, bigrams=True, min_window=6, window_inc=2,
                   alphabet_size=4, word_lengths=[4, 6], p_threshold=.05,
                   feature_selection="chi2", bigram_identity="separate")
    return [
        view("boss", min_window=10, alphabet_size=4, threshold=.92, max_ensemble_size=500),
        view("cboss", **sampled),
        view("tde", **sampled, randomly_selected_params=50),
        view("weasel", **windows, binning=["information-gain"]),
        view("muse", **windows, binning=["equi-width", "equi-depth"], first_differences=True),
        view("weasel_v2", min_window=4, word_lengths=[7, 8], use_first_differences=[True, False],
             feature_selection="chi2_top_k", max_feature_count=30000),
    ]


def _sfa_names(sfa, member, channel):
    prefix = (f"channel{channel}_member{member}_window{sfa.window_size}_"
              f"length{sfa.word_length_actual}_dilation{sfa.dilation}_"
              f"{'difference' if sfa.first_difference else 'flux'}")
    if sfa.relevant_features is None:
        words = range(sfa.feature_count)
    else:
        words = ["0_suppressed"] * sfa.feature_count
        for key, index in sfa.relevant_features.items():
            words[index] = key
    return [f"{prefix}_word{word}" for word in words]


def _tde(x, y, z, settings, seed):
    from aeon.classification.dictionary_based import TemporalDictionaryEnsemble
    from sklearn.feature_extraction import DictVectorizer

    ensemble = TemporalDictionaryEnsemble(**settings, random_state=seed, n_jobs=1).fit(x, y)
    for i, member in enumerate(ensemble.estimators_):
        for c, sfa in zip(member._dims, member._transformers):
            def words(data):
                return [{str(k): v for k, v in bag.items()}
                        for bag in sfa.transform(data[:, [c]])[0]]

            vocabulary = DictVectorizer(dtype=np.float64)
            train = vocabulary.fit_transform(words(x))
            test = vocabulary.transform(words(z))
            prefix = f"channel{c}_member{i}_window{sfa.window_size}_levels{sfa.levels}_word"
            yield train, test, [prefix + word for word in vocabulary.feature_names_]


def _windows(sfa, data):
    from aeon.transformations.collection.dictionary_based._sfa_fast import generate_words

    words = generate_words(sfa.transform_mft(data), True, False, sfa.window_size,
                           sfa.breakpoints, sfa.word_length_actual, sfa.letter_bits)
    # aeon packs adjacent words into an integer. A leading zero would collide
    # with the second word alone. Reserve a separate bit for every bigram.
    bits = int(sfa.word_length_actual * sfa.letter_bits)
    words[:, data.shape[-1] - sfa.window_size + 1:] |= 1 << (2 * bits)
    return words


def _counts(words, vocabulary):
    from scipy.sparse import csr_matrix

    entries = words.ravel()
    indices = np.searchsorted(vocabulary, entries)
    keep = (indices < len(vocabulary)) & (vocabulary.take(indices, mode="clip") == entries)
    cases = np.repeat(np.arange(len(words)), words.shape[1])
    return csr_matrix((np.ones(keep.sum()), (cases[keep], indices[keep])),
                      shape=(len(words), len(vocabulary)))


def _weasel(name, x, y, z, cfg, seed):
    from aeon.classification.dictionary_based import MUSE
    from aeon.transformations.collection.dictionary_based import SFAFast
    from sklearn.feature_selection import chi2

    if name == "muse":
        x, z = (MUSE()._add_first_order_differences(v) for v in (x, z))
    for c in range(x.shape[1]):
        rng = np.random.RandomState((seed + c) % 2**32)
        for i, window in enumerate(range(cfg["min_window"], x.shape[-1], cfg["window_inc"])):
            if name == "weasel":
                rng = np.random.RandomState(window)
            length = int(rng.choice(cfg["word_lengths"]))
            sfa = SFAFast(word_length=length, alphabet_size=cfg["alphabet_size"],
                          window_size=window, norm=False, anova=cfg["anova"],
                          binning_method=rng.choice(cfg["binning"]), bigrams=cfg["bigrams"],
                          lower_bounding=name == "weasel", remove_repeat_words=False,
                          return_sparse=False, n_jobs=1).fit(x[:, [c]], y)
            words = _windows(sfa, np.ascontiguousarray(x[:, c]))
            vocabulary = np.unique(words)
            counts = _counts(words, vocabulary)
            keep = chi2(counts, y)[1] <= cfg["p_threshold"]
            if not keep.any():
                continue
            selected = vocabulary[keep]
            test = _counts(_windows(sfa, np.ascontiguousarray(z[:, c])), selected)
            prefix = (f"channel{c % 6}_{'difference' if c >= 6 else 'flux'}_"
                      f"member{i}_window{window}_length{length}_")
            size = cfg["alphabet_size"] ** length
            labels = [f"word{k}" if k < size else f"bigram{k // size % size}_{k % size}"
                      for k in map(int, selected)]
            yield counts[:, keep], test, [prefix + s for s in labels]


def _univariate(name, x, y, z, cfg, seed):
    from aeon.classification.dictionary_based import BOSSEnsemble, ContractableBOSS
    from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2

    for c in range(6):
        a, b = x[:, [c]], z[:, [c]]
        if name == "weasel_v2":
            extractor = WEASELTransformerV2(**cfg, n_jobs=1, random_state=seed)
            train = extractor.fit_transform(a, y)
            test = extractor.transform(b)
            labels = [s for i, obj in enumerate(extractor.SFA_transformers)
                      for s in _sfa_names(obj, i, c)]
            yield train, test, labels
        else:
            cls = {"boss": BOSSEnsemble, "cboss": ContractableBOSS}[name]
            ensemble = cls(**cfg, n_jobs=1, random_state=seed).fit(a, y)
            for i, member in enumerate(ensemble.estimators_):
                obj = member._transformer
                yield obj.transform(a), obj.transform(b), _sfa_names(obj, i, c)


def histograms(candidate, x, y, z, seed):
    from scipy.sparse import csr_matrix, hstack

    name, cfg = candidate["name"], candidate["settings"]
    if name == "tde":
        members = _tde(x, y, z, cfg, seed)
    elif name in ("weasel", "muse"):
        members = _weasel(name, x, y, z, cfg, seed)
    else:
        members = _univariate(name, x, y, z, cfg, seed)
    a, b, names = [], [], []
    for train, test, labels in members:
        if len(labels) != train.shape[1] or test.shape[1] != train.shape[1]:
            raise ValueError(f"Inconsistent {name} vocabulary")
        a.append(csr_matrix(train))
        b.append(csr_matrix(test))
        names.extend(labels)
    if not names:
        raise ValueError(f"{name} selected no words on these training samples")
    return hstack(a, format="csr"), hstack(b, format="csr"), names
