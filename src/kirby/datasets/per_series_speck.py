"""Speck32/64 real-or-random pairs: Gohr's generator, copied into src/kirby.

Line-for-line copy of `tests/experiments/benchmarks/b11_speck_published.py`
lines 57-128 (`_ror`, `_rol`, `enc_one_round`, `expand_key`, `encrypt`,
`check_testvector`, `make_pairs`, `to_bits`), which is itself a port of
`speck.make_train_data` and `speck.convert_to_binary` from
github.com/agohr/deep_speck (Gohr, CRYPTO 2019). The benchmark script is a
framework experiment and is never edited, so its code is copied here instead
of imported.

One sample is one ciphertext pair (C, C') of r-round Speck32/64 under one
random key. Label 1: the two plaintexts differ by 0x0040/0000. Label 0: the
second plaintext is random. Each pair carries its own key, so no two samples
share anything but the cipher.

Gohr draws every value from os.urandom, so his data carries no seed. Here the
same draws come from numpy's default_rng(seed), as in the benchmark script.
`check_testvector` checks the port against the Speck32/64 test vector before
any pair is generated.

The only change from the lines in the benchmark script is two `# noqa`
comments on names the script also uses; every value this module draws is the
value that script draws from the same seed.
"""

import numpy as np

__all__ = ['DIFF', 'MASK', 'check_testvector', 'enc_one_round', 'encrypt',
           'expand_key', 'make_pairs', 'to_bits']

# The input difference Gohr's real pairs carry, and the 16-bit word mask.
DIFF = (0x0040, 0x0000)
MASK = 0xFFFF


def _ror(x, k):
    return ((x >> k) | (x << (16 - k))) & MASK


def _rol(x, k):
    return ((x << k) | (x >> (16 - k))) & MASK


def enc_one_round(x, y, k):
    x = _ror(x, 7)
    x = (x + y) & MASK
    x = x ^ k
    y = _rol(y, 2)
    y = y ^ x
    return x, y


def expand_key(k, rounds):
    """k: four uint32 arrays (k[0] is the most significant word), as speck.py."""
    ks = [None] * rounds
    ks[0] = k[3]
    l = [k[2], k[1], k[0]]  # noqa: E741  (the source's own name)
    for i in range(rounds - 1):
        l[i % 3], ks[i + 1] = enc_one_round(l[i % 3], ks[i], i)
    return ks


def encrypt(x, y, ks):
    for k in ks:
        x, y = enc_one_round(x, y, k)
    return x, y


def check_testvector():
    """True when this port reproduces the Speck32/64 test vector."""
    key = [np.array([v], dtype=np.uint32) for v in (0x1918, 0x1110, 0x0908, 0x0100)]
    ks = expand_key(key, 22)
    x, y = encrypt(np.array([0x6574], dtype=np.uint32),
                   np.array([0x694c], dtype=np.uint32), ks)
    return int(x[0]) == 0xa868 and int(y[0]) == 0x42f2


def make_pairs(n, rounds, seed):
    """Port of speck.make_train_data. Returns the four ciphertext words
    (L0, R0, L1, R1) as uint32 arrays and the label."""
    rng = np.random.default_rng(seed)
    w = lambda m: rng.integers(0, 1 << 16, size=m, dtype=np.uint32)  # noqa: E731
    y = rng.integers(0, 2, size=n, dtype=np.uint8)
    keys = [w(n) for _ in range(4)]
    p0l, p0r = w(n), w(n)
    p1l, p1r = p0l ^ DIFF[0], p0r ^ DIFF[1]
    nr = int(np.sum(y == 0))
    p1l[y == 0] = w(nr)
    p1r[y == 0] = w(nr)
    ks = expand_key(keys, rounds)
    c0l, c0r = encrypt(p0l, p0r, ks)
    c1l, c1r = encrypt(p1l, p1r, ks)
    return (c0l, c0r, c1l, c1r), y


def to_bits(words):
    """Most significant bit first per word, words in the given order, as
    speck.convert_to_binary. Returns (samples, 64) uint8: word 0 bits 15..0,
    word 1 bits 15..0, and so on."""
    cols = []
    for a in words:
        a = np.asarray(a, dtype=np.uint32)
        for off in range(15, -1, -1):
            cols.append(((a >> off) & 1).astype(np.uint8))
    return np.stack(cols, axis=1)
