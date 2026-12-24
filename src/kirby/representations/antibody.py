"""
Antibody representations — simple LM embeddings + sequence encodings.

Each function takes heavy_seqs + light_seqs (lists of str) and returns
an (N, D) numpy array. LM functions mean-pool hidden states over residues.
For single-chain models, H and L are embedded separately and concatenated.
For paired models, a single forward pass handles both chains.

Usage:
    from kirby.representations.antibody import ANTIBODY_REPS, embed_esm2

    X = embed_esm2(heavy_seqs, light_seqs)  # (N, 2560)

    # Iterate all reps:
    for name, func in ANTIBODY_REPS.items():
        X = func(heavy_seqs, light_seqs)
"""

import functools
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from typing import List, Optional

# Amino acid alphabet (standard 20)
AA_ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

# BLOSUM62 matrix (standard 20 AA, symmetric)
_BLOSUM62 = {
    'A': {'A': 4,'C': 0,'D':-2,'E':-1,'F':-2,'G': 0,'H':-2,'I':-1,'K':-1,'L':-1,'M':-1,'N':-2,'P':-1,'Q':-1,'R':-1,'S': 1,'T': 0,'V': 0,'W':-3,'Y':-2},
    'C': {'A': 0,'C': 9,'D':-3,'E':-4,'F':-2,'G':-3,'H':-3,'I':-1,'K':-3,'L':-1,'M':-1,'N':-3,'P':-3,'Q':-3,'R':-3,'S':-1,'T':-1,'V':-1,'W':-2,'Y':-2},
    'D': {'A':-2,'C':-3,'D': 6,'E': 2,'F':-3,'G':-1,'H':-1,'I':-3,'K':-1,'L':-4,'M':-3,'N': 1,'P':-1,'Q': 0,'R':-2,'S': 0,'T':-1,'V':-3,'W':-4,'Y':-3},
    'E': {'A':-1,'C':-4,'D': 2,'E': 5,'F':-3,'G':-2,'H': 0,'I':-3,'K': 1,'L':-3,'M':-2,'N': 0,'P':-1,'Q': 2,'R': 0,'S': 0,'T':-1,'V':-2,'W':-3,'Y':-2},
    'F': {'A':-2,'C':-2,'D':-3,'E':-3,'F': 6,'G':-3,'H':-1,'I': 0,'K':-3,'L': 0,'M': 0,'N':-3,'P':-4,'Q':-3,'R':-3,'S':-2,'T':-2,'V':-1,'W': 1,'Y': 3},
    'G': {'A': 0,'C':-3,'D':-1,'E':-2,'F':-3,'G': 6,'H':-2,'I':-4,'K':-2,'L':-4,'M':-3,'N': 0,'P':-2,'Q':-2,'R':-2,'S': 0,'T':-2,'V':-3,'W':-2,'Y':-3},
    'H': {'A':-2,'C':-3,'D':-1,'E': 0,'F':-1,'G':-2,'H': 8,'I':-3,'K':-1,'L':-3,'M':-2,'N': 1,'P':-2,'Q': 0,'R': 0,'S':-1,'T':-2,'V':-3,'W':-2,'Y': 2},
    'I': {'A':-1,'C':-1,'D':-3,'E':-3,'F': 0,'G':-4,'H':-3,'I': 4,'K':-3,'L': 2,'M': 1,'N':-3,'P':-3,'Q':-3,'R':-3,'S':-2,'T':-1,'V': 3,'W':-3,'Y':-1},
    'K': {'A':-1,'C':-3,'D':-1,'E': 1,'F':-3,'G':-2,'H':-1,'I':-3,'K': 5,'L':-2,'M':-1,'N': 0,'P':-1,'Q': 1,'R': 2,'S': 0,'T':-1,'V':-2,'W':-3,'Y':-2},
    'L': {'A':-1,'C':-1,'D':-4,'E':-3,'F': 0,'G':-4,'H':-3,'I': 2,'K':-2,'L': 4,'M': 2,'N':-3,'P':-3,'Q':-2,'R':-2,'S':-2,'T':-1,'V': 1,'W':-2,'Y':-1},
    'M': {'A':-1,'C':-1,'D':-3,'E':-2,'F': 0,'G':-3,'H':-2,'I': 1,'K':-1,'L': 2,'M': 5,'N':-2,'P':-2,'Q': 0,'R':-1,'S':-1,'T':-1,'V': 1,'W':-1,'Y':-1},
    'N': {'A':-2,'C':-3,'D': 1,'E': 0,'F':-3,'G': 0,'H': 1,'I':-3,'K': 0,'L':-3,'M':-2,'N': 6,'P':-2,'Q': 0,'R': 0,'S': 1,'T': 0,'V':-3,'W':-4,'Y':-2},
    'P': {'A':-1,'C':-3,'D':-1,'E':-1,'F':-4,'G':-2,'H':-2,'I':-3,'K':-1,'L':-3,'M':-2,'N':-2,'P': 7,'Q':-1,'R':-2,'S':-1,'T':-1,'V':-2,'W':-4,'Y':-3},
    'Q': {'A':-1,'C':-3,'D': 0,'E': 2,'F':-3,'G':-2,'H': 0,'I':-3,'K': 1,'L':-2,'M': 0,'N': 0,'P':-1,'Q': 5,'R': 1,'S': 0,'T':-1,'V':-2,'W':-2,'Y':-1},
    'R': {'A':-1,'C':-3,'D':-2,'E': 0,'F':-3,'G':-2,'H': 0,'I':-3,'K': 2,'L':-2,'M':-1,'N': 0,'P':-2,'Q': 1,'R': 5,'S':-1,'T':-1,'V':-3,'W':-3,'Y':-2},
    'S': {'A': 1,'C':-1,'D': 0,'E': 0,'F':-2,'G': 0,'H':-1,'I':-2,'K': 0,'L':-2,'M':-1,'N': 1,'P':-1,'Q': 0,'R':-1,'S': 4,'T': 1,'V':-2,'W':-3,'Y':-2},
    'T': {'A': 0,'C':-1,'D':-1,'E':-1,'F':-2,'G':-2,'H':-2,'I':-1,'K':-1,'L':-1,'M':-1,'N': 0,'P':-1,'Q':-1,'R':-1,'S': 1,'T': 5,'V': 0,'W':-2,'Y':-2},
    'V': {'A': 0,'C':-1,'D':-3,'E':-2,'F':-1,'G':-3,'H':-3,'I': 3,'K':-2,'L': 1,'M': 1,'N':-3,'P':-2,'Q':-2,'R':-3,'S':-2,'T': 0,'V': 4,'W':-3,'Y':-1},
    'W': {'A':-3,'C':-2,'D':-4,'E':-3,'F': 1,'G':-2,'H':-2,'I':-3,'K':-3,'L':-2,'M':-1,'N':-4,'P':-4,'Q':-2,'R':-3,'S':-3,'T':-2,'V':-3,'W':11,'Y': 2},
    'Y': {'A':-2,'C':-2,'D':-3,'E':-2,'F': 3,'G':-3,'H': 2,'I':-1,'K':-2,'L':-1,'M':-1,'N':-2,'P':-3,'Q':-1,'R':-2,'S':-2,'T':-2,'V':-1,'W': 2,'Y': 7},
}


# ── Sequence encodings (no dependencies) ─────────────────────────────────────

def aac_encode(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """Amino acid composition: 20 frequencies per chain → (N, 40)."""
    n = len(heavy_seqs)
    X = np.zeros((n, 40), dtype=np.float32)
    for i in range(n):
        for j, seq in enumerate([heavy_seqs[i], light_seqs[i]]):
            L = len(seq)
            if L == 0:
                continue
            offset = j * 20
            for aa in seq:
                idx = AA_TO_IDX.get(aa)
                if idx is not None:
                    X[i, offset + idx] += 1.0
            X[i, offset:offset + 20] /= L
    return X


def onehot_encode(
    heavy_seqs: List[str],
    light_seqs: List[str],
    max_heavy: int = 150,
    max_light: int = 130,
) -> np.ndarray:
    """One-hot encoding: pad/truncate to fixed length → (N, (max_heavy+max_light)*20)."""
    n = len(heavy_seqs)
    n_aa = len(AA_ALPHABET)
    total_dim = (max_heavy + max_light) * n_aa
    X = np.zeros((n, total_dim), dtype=np.float32)

    for i in range(n):
        for j, (seq, maxlen) in enumerate([
            (heavy_seqs[i], max_heavy),
            (light_seqs[i], max_light),
        ]):
            offset = j * max_heavy * n_aa if j == 0 else max_heavy * n_aa
            for pos, aa in enumerate(seq[:maxlen]):
                idx = AA_TO_IDX.get(aa)
                if idx is not None:
                    X[i, offset + pos * n_aa + idx] = 1.0
    return X


def blosum_encode(
    heavy_seqs: List[str],
    light_seqs: List[str],
    max_heavy: int = 150,
    max_light: int = 130,
) -> np.ndarray:
    """BLOSUM62 encoding: each residue → 20D BLOSUM row → (N, (max_heavy+max_light)*20)."""
    n = len(heavy_seqs)
    n_aa = len(AA_ALPHABET)
    total_dim = (max_heavy + max_light) * n_aa
    X = np.zeros((n, total_dim), dtype=np.float32)

    for i in range(n):
        for j, (seq, maxlen) in enumerate([
            (heavy_seqs[i], max_heavy),
            (light_seqs[i], max_light),
        ]):
            offset = j * max_heavy * n_aa if j == 0 else max_heavy * n_aa
            for pos, aa in enumerate(seq[:maxlen]):
                if aa in _BLOSUM62:
                    row = _BLOSUM62[aa]
                    for k, target_aa in enumerate(AA_ALPHABET):
                        X[i, offset + pos * n_aa + k] = row.get(target_aa, 0)
    return X


# ── CDR extraction ────────────────────────────────────────────────────────────

# IMGT CDR boundaries (inclusive)
_IMGT_CDR_RANGES = {
    'CDR1': (27, 38),
    'CDR2': (56, 65),
    'CDR3': (105, 117),
}


def get_cdr_residue_indices(sequence: str) -> List[int]:
    """Get 0-based residue indices of CDR positions in a sequence using ANARCI/IMGT.

    Returns indices into the raw sequence (not tokenized). If ANARCI fails to
    number the sequence, returns all residue indices (falls back to full pooling).
    """
    try:
        from anarci import anarci as run_anarci
    except ImportError:
        return list(range(len(sequence)))

    results = run_anarci([('q', sequence)], scheme='imgt')
    numbering = results[0]

    if not numbering or not numbering[0]:
        return list(range(len(sequence)))

    positions = numbering[0][0][0]  # first domain of first query

    # Walk through numbered positions, tracking raw sequence index
    cdr_indices = []
    raw_idx = 0
    for (pos_num, _insertion), aa in positions:
        if aa == '-':
            continue
        if any(lo <= pos_num <= hi for lo, hi in _IMGT_CDR_RANGES.values()):
            cdr_indices.append(raw_idx)
        raw_idx += 1

    if not cdr_indices:
        return list(range(len(sequence)))

    return cdr_indices


# IMGT region boundaries (inclusive) — all 7 regions of a variable domain
_IMGT_REGION_RANGES = {
    'FR1': (1, 26), 'CDR1': (27, 38), 'FR2': (39, 55),
    'CDR2': (56, 65), 'FR3': (66, 104), 'CDR3': (105, 117), 'FR4': (118, 128),
}


def get_region_indices(sequence: str) -> dict:
    """Get 0-based residue indices for each of the 7 IMGT regions.

    Returns dict mapping region name → list of 0-based raw sequence indices.
    Falls back to {'FULL': list(range(len(sequence)))} if ANARCI fails.
    """
    try:
        from anarci import anarci as run_anarci
    except ImportError:
        return {'FULL': list(range(len(sequence)))}

    results = run_anarci([('q', sequence)], scheme='imgt')
    numbering = results[0]

    if not numbering or not numbering[0]:
        return {'FULL': list(range(len(sequence)))}

    positions = numbering[0][0][0]

    region_indices = {r: [] for r in _IMGT_REGION_RANGES}
    raw_idx = 0
    for (pos_num, _insertion), aa in positions:
        if aa == '-':
            continue
        for region, (lo, hi) in _IMGT_REGION_RANGES.items():
            if lo <= pos_num <= hi:
                region_indices[region].append(raw_idx)
                break
        raw_idx += 1

    # If no regions matched at all, fall back
    if not any(region_indices.values()):
        return {'FULL': list(range(len(sequence)))}

    return region_indices


def get_imgt_position_map(sequence: str) -> dict:
    """Map IMGT position numbers to 0-based raw sequence indices.

    Returns dict {imgt_pos: raw_idx}. Insertion codes are collapsed
    (e.g., 111A → 111). If ANARCI fails, returns empty dict.
    """
    try:
        from anarci import anarci as run_anarci
    except ImportError:
        return {}

    results = run_anarci([('q', sequence)], scheme='imgt')
    numbering = results[0]

    if not numbering or not numbering[0]:
        return {}

    positions = numbering[0][0][0]

    pos_map = {}
    raw_idx = 0
    for (pos_num, _insertion), aa in positions:
        if aa == '-':
            continue
        # Store first occurrence for each IMGT position number
        if pos_num not in pos_map:
            pos_map[pos_num] = raw_idx
        raw_idx += 1

    return pos_map


# ── LM embeddings ────────────────────────────────────────────────────────────


def _has_light(light_seqs: List[str]) -> bool:
    """Return True if light_seqs contains at least one non-empty sequence."""
    return any(s != '' for s in light_seqs)


def _concat_hl(h_embs: np.ndarray, l_embs: np.ndarray,
               light_seqs: List[str]) -> np.ndarray:
    """Concatenate H and L embeddings, returning H-only when L is all empty."""
    if _has_light(light_seqs):
        return np.hstack([h_embs, l_embs]).astype(np.float32)
    return h_embs.astype(np.float32)


def _mean_pool(outputs, attention_mask, exclude_bos=False, exclude_eos=False):
    """Mean-pool last hidden state over non-padding tokens.

    Args:
        outputs: Model outputs with .last_hidden_state (B, L, D).
        attention_mask: (B, L) attention mask.
        exclude_bos: Zero out position 0 (BOS/CLS token) before pooling.
        exclude_eos: Zero out last non-pad position (EOS/SEP) before pooling.
    """
    import torch
    hidden = outputs.last_hidden_state  # (B, L, D)
    mask = attention_mask.clone()
    if exclude_eos:
        # Find EOS position from ORIGINAL mask (before BOS zeroing)
        for j in range(mask.shape[0]):
            n_tokens = attention_mask[j].sum().item()  # use original, not clone
            if n_tokens > 0:
                mask[j, int(n_tokens) - 1] = 0
    if exclude_bos:
        mask[:, 0] = 0
    mask = mask.unsqueeze(-1).float()  # (B, L, 1)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return pooled.cpu().numpy()


def _cdr_pool(hidden_states, cdr_indices_list, bos_offset: int = 1):
    """Mean-pool hidden states over CDR residue positions only.

    Args:
        hidden_states: (B, L, D) tensor of hidden states
        cdr_indices_list: list of lists of 0-based residue indices per sequence
        bos_offset: number of special tokens before residues (1 for BOS/CLS)

    Returns:
        np.ndarray: (B, D) CDR-pooled embeddings
    """
    import torch
    B, L, D = hidden_states.shape
    pooled = []
    for i in range(B):
        # Offset indices to account for BOS/CLS token
        token_indices = [idx + bos_offset for idx in cdr_indices_list[i]
                        if idx + bos_offset < L]
        if not token_indices:
            # Fallback: mean over all non-special tokens
            pooled.append(hidden_states[i, bos_offset:, :].mean(dim=0))
        else:
            pooled.append(hidden_states[i, token_indices, :].mean(dim=0))
    return torch.stack(pooled).cpu().numpy()


def _embed_single_chain_model(
    heavy_seqs: List[str],
    light_seqs: List[str],
    model_name: str,
    batch_size: int = 8,
    max_length: int = 512,
) -> np.ndarray:
    """Embed H and L separately with a single-chain model, concatenate."""
    import torch
    from transformers import AutoTokenizer, AutoModel

    # AMPLIFY's remote code requires newer PyTorch flash attention APIs.
    import torch.backends.cuda as _cuda_backend
    if not hasattr(_cuda_backend, 'is_flash_attention_available'):
        _cuda_backend.is_flash_attention_available = lambda: False
    import torch.utils.flop_counter as _flop_counter
    if not hasattr(_flop_counter, '_unpack_flash_attention_nested_shapes'):
        _flop_counter._unpack_flash_attention_nested_shapes = lambda *a, **kw: ()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True).eval().to(device)

    def _embed_seqs(seqs):
        all_embs = []
        for start in range(0, len(seqs), batch_size):
            batch = seqs[start:start + batch_size]
            inputs = tokenizer(batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=max_length).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            all_embs.append(_mean_pool(outputs, inputs['attention_mask'],
                                       exclude_bos=True, exclude_eos=True))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs)
    if not _has_light(light_seqs):
        return h_embs.astype(np.float32)
    l_embs = _embed_seqs(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_esm2(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 650M embeddings: H+L concatenated → (N, 2560)."""
    return _embed_single_chain_model(
        heavy_seqs, light_seqs,
        'facebook/esm2_t33_650M_UR50D',
    )


def embed_antiberty(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """AntiBERTy embeddings: H+L concatenated → (N, 1024).

    Uses the `antiberty` pip package (jeffreyruffolo/AntiBERTy).
    Install: pip install antiberty
    """
    from antiberty import AntiBERTyRunner

    runner = AntiBERTyRunner()
    h_embs = np.vstack([e.cpu().numpy().mean(axis=0) for e in runner.embed(list(heavy_seqs))])
    if not _has_light(light_seqs):
        return h_embs.astype(np.float32)
    l_embs = np.vstack([e.cpu().numpy().mean(axis=0) for e in runner.embed(list(light_seqs))])
    return np.hstack([h_embs, l_embs]).astype(np.float32)


def embed_prot_t5(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ProtT5-XL-U50 embeddings: H+L concatenated → (N, 2048).

    ProtT5 expects space-separated amino acid sequences.
    Uses the encoder only (no decoder).
    """
    import torch
    from transformers import T5Tokenizer, T5EncoderModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = 'Rostlab/prot_t5_xl_uniref50'
    tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_name).eval().to(device)
    batch_size = 4  # ProtT5 is large

    def _embed_seqs(seqs):
        # ProtT5 expects space-separated AA sequences
        spaced = [' '.join(list(s)) for s in seqs]
        all_embs = []
        for start in range(0, len(spaced), batch_size):
            batch = spaced[start:start + batch_size]
            inputs = tokenizer(batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=512).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            # T5: no BOS token, only EOS (</s>)
            all_embs.append(_mean_pool(outputs, inputs['attention_mask'],
                                       exclude_bos=False, exclude_eos=True))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs)
    l_embs = _embed_seqs(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_ablang2(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """AbLang2 paired embeddings → (N, 768).

    AbLang2 is a paired heavy+light antibody language model.
    Single forward pass for both chains.
    """
    import torch
    import ablang2

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ablang2.pretrained(model_to_use='ablang2-paired', random_init=False,
                               device=device)
    model.freeze()

    # AbLang2 takes list of (heavy, light) tuples
    seqs = list(zip(heavy_seqs, light_seqs))
    batch_size = 8
    all_embs = []

    for start in range(0, len(seqs), batch_size):
        batch = seqs[start:start + batch_size]
        # ablang2.encode returns (B, D) with rescoding="mean"
        embs = model(batch, mode='seqcoding')
        if isinstance(embs, torch.Tensor):
            embs = embs.cpu().numpy()
        all_embs.append(embs)

    return np.vstack(all_embs).astype(np.float32)


def embed_igbert(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """IgBert paired embeddings → (N, 768).

    IgBert is a paired antibody language model based on RoFormer.
    Uses tokenizer text-pair handling for proper [SEP] insertion.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = 'Exscientia/IgBert'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval().to(device)
    batch_size = 8
    all_embs = []

    # IgBert is a paired model — when light chains are absent, use heavy-only
    has_light_chains = _has_light(light_seqs)

    for start in range(0, len(heavy_seqs), batch_size):
        h_batch = heavy_seqs[start:start + batch_size]
        if has_light_chains:
            l_batch = light_seqs[start:start + batch_size]
            inputs = tokenizer(h_batch, l_batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=512).to(device)
        else:
            inputs = tokenizer(h_batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        all_embs.append(_mean_pool(outputs, inputs['attention_mask'],
                                   exclude_bos=True, exclude_eos=True))

    return np.vstack(all_embs).astype(np.float32)


def embed_igbert_cls(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """IgBert [CLS] pooling variant → (N, 768).

    Extracts position-0 hidden state ([CLS] token) instead of mean-pooling.
    Useful comparison: [CLS] captures global sequence representation
    without dilution from padding/separator tokens.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = 'Exscientia/IgBert'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval().to(device)
    batch_size = 8
    all_embs = []

    has_light_chains = _has_light(light_seqs)

    for start in range(0, len(heavy_seqs), batch_size):
        h_batch = heavy_seqs[start:start + batch_size]
        if has_light_chains:
            l_batch = light_seqs[start:start + batch_size]
            inputs = tokenizer(h_batch, l_batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=512).to(device)
        else:
            inputs = tokenizer(h_batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        # Extract [CLS] token (position 0)
        cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        all_embs.append(cls_emb)

    return np.vstack(all_embs).astype(np.float32)


def _esmc_progress(label, completed, total):
    """Use the same sequence reporting interval as ProstT5 in Papers."""
    if (completed == total or completed % 20 == 0) and os.environ.get('KIRBY_PAPERS_RUN'):
        print(f'    {label} progress: {completed}/{total}', flush=True)


def embed_esmc(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-C 600M embeddings: H+L concatenated → (N, 2304).

    Drop-in ESM-2 replacement. Matches ESM-2 3B quality at 5x fewer params.
    Uses EvolutionaryScale's `esm` package (not HuggingFace transformers).

    Note: Non-commercial license (EvolutionaryScale Cambrian).

    Requires: pip install esm
    """
    import torch
    from esm.models.esmc import ESMC
    from esm.sdk.api import ESMProtein, LogitsConfig

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ESMC.from_pretrained("esmc_600m")
    if device == 'cpu' or (device == 'cuda' and not torch.cuda.is_bf16_supported()):
        model = model.float()
    model = model.to(device)
    model.eval()

    config = LogitsConfig(sequence=True, return_embeddings=True)
    batch_size = 8

    def _embed_seqs(seqs, label):
        _esmc_progress(label, 0, len(seqs))
        all_embs = []
        for start in range(0, len(seqs), batch_size):
            batch = seqs[start:start + batch_size]
            batch_embs = []
            for seq in batch:
                protein = ESMProtein(sequence=seq)
                protein_tensor = model.encode(protein)
                with torch.no_grad():
                    output = model.logits(protein_tensor, config)
                # output.embeddings: (1, L, 1152) — mean-pool excluding BOS/EOS
                emb = output.embeddings[:, 1:-1, :].mean(dim=1).squeeze(0).cpu().numpy()
                batch_embs.append(emb)
                _esmc_progress(label, start + len(batch_embs), len(seqs))
            all_embs.append(np.vstack(batch_embs))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs, 'ESM-C-heavy')
    l_embs = _embed_seqs(light_seqs, 'ESM-C-light')
    return _concat_hl(h_embs, l_embs, light_seqs)


# ── CDR-specific LM embeddings ───────────────────────────────────────────────


def _embed_single_chain_cdr(
    heavy_seqs: List[str],
    light_seqs: List[str],
    model_name: str,
    batch_size: int = 8,
    max_length: int = 512,
) -> np.ndarray:
    """Embed H and L with CDR-only pooling, concatenate.

    Same as _embed_single_chain_model but mean-pools only over CDR residues
    (IMGT positions 27-38, 56-65, 105-117) instead of all residues.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    # AMPLIFY checks torch.backends.cuda.is_flash_attention_available()
    import torch.backends.cuda as _cuda_backend
    if not hasattr(_cuda_backend, 'is_flash_attention_available'):
        _cuda_backend.is_flash_attention_available = lambda: False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True).eval().to(device)

    def _embed_seqs(seqs):
        # Pre-compute CDR indices for all sequences
        all_cdr_indices = [get_cdr_residue_indices(s) for s in seqs]

        all_embs = []
        for start in range(0, len(seqs), batch_size):
            batch = seqs[start:start + batch_size]
            batch_cdr = all_cdr_indices[start:start + batch_size]
            inputs = tokenizer(batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=max_length).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            # CDR-pool instead of mean-pool
            all_embs.append(_cdr_pool(outputs.last_hidden_state, batch_cdr))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs)
    l_embs = _embed_seqs(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_esm2_cdr(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 CDR-only pooled: H+L concatenated → (N, 2560)."""
    return _embed_single_chain_cdr(
        heavy_seqs, light_seqs,
        'facebook/esm2_t33_650M_UR50D',
    )


def embed_antiberty_cdr(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """AntiBERTy CDR-only pooled: H+L concatenated → (N, 1024).

    Uses the `antiberty` pip package. CDR residues identified by ANARCI,
    then pooled from AntiBERTy's per-residue embeddings.
    """
    from antiberty import AntiBERTyRunner

    runner = AntiBERTyRunner()

    def _cdr_pool_antiberty(seqs):
        all_cdr_indices = [get_cdr_residue_indices(s) for s in seqs]
        per_residue = runner.embed(list(seqs))  # list of (L_i, 512) tensors
        pooled = []
        for emb, cdr_idx in zip(per_residue, all_cdr_indices):
            arr = emb.cpu().numpy()
            valid = [i for i in cdr_idx if i < arr.shape[0]]
            if valid:
                pooled.append(arr[valid].mean(axis=0))
            else:
                pooled.append(arr.mean(axis=0))
        return np.vstack(pooled)

    h_embs = _cdr_pool_antiberty(heavy_seqs)
    l_embs = _cdr_pool_antiberty(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_prot_t5_cdr(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ProtT5 CDR-only pooled: H+L concatenated → (N, 2048).

    ProtT5 uses space-separated sequences and T5EncoderModel (no decoder).
    BOS offset = 0 for T5 (no CLS token, uses pad_token at start).
    """
    import torch
    from transformers import T5Tokenizer, T5EncoderModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = 'Rostlab/prot_t5_xl_uniref50'
    tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_name).eval().to(device)
    batch_size = 4

    def _embed_seqs(seqs):
        all_cdr_indices = [get_cdr_residue_indices(s) for s in seqs]
        spaced = [' '.join(list(s)) for s in seqs]
        all_embs = []
        for start in range(0, len(spaced), batch_size):
            batch = spaced[start:start + batch_size]
            batch_cdr = all_cdr_indices[start:start + batch_size]
            inputs = tokenizer(batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=512).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            # T5 has no BOS token; residues start at position 0
            all_embs.append(_cdr_pool(outputs.last_hidden_state, batch_cdr,
                                      bos_offset=0))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs)
    l_embs = _embed_seqs(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_esmc_cdr(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-C 600M CDR-only pooled: H+L concatenated → (N, 2304)."""
    import torch
    from esm.models.esmc import ESMC
    from esm.sdk.api import ESMProtein, LogitsConfig

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ESMC.from_pretrained("esmc_600m")
    if device == 'cpu' or (device == 'cuda' and not torch.cuda.is_bf16_supported()):
        model = model.float()
    model = model.to(device)
    model.eval()

    config = LogitsConfig(sequence=True, return_embeddings=True)

    def _embed_seqs(seqs, label):
        all_cdr_indices = [get_cdr_residue_indices(s) for s in seqs]
        _esmc_progress(label, 0, len(seqs))
        all_embs = []
        for i, seq in enumerate(seqs):
            protein = ESMProtein(sequence=seq)
            protein_tensor = model.encode(protein)
            with torch.no_grad():
                output = model.logits(protein_tensor, config)
            # CDR-pool over embeddings (1, L, 1152)
            emb = _cdr_pool(output.embeddings, [all_cdr_indices[i]])[0]
            all_embs.append(emb)
            _esmc_progress(label, i + 1, len(seqs))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs, 'ESM-C-CDR-heavy')
    l_embs = _embed_seqs(light_seqs, 'ESM-C-CDR-light')
    return _concat_hl(h_embs, l_embs, light_seqs)


# ── ESM3 (multimodal protein LM, 1536D per chain) ────────────────────────────


def _checked_embedding(embedding, sequence, model):
    """Do not let downstream imputation hide a failed prediction on a real chain."""
    if os.environ.get('KIRBY_PAPERS_RUN') and sequence:
        if not embedding.size or not np.isfinite(embedding).all():
            raise ValueError(f'Invalid {model} embedding for a nonempty chain')
    return embedding


def embed_esm3(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM3 embeddings: H+L concatenated → (N, 3072).

    ESM3 is a multimodal protein language model from EvolutionaryScale that
    reasons over sequence, structure, and function simultaneously.
    Uses the same `esm` package as ESM-C.

    Requires: pip install esm (Python >= 3.10)
    """
    import torch
    from esm.models.esm3 import ESM3
    from esm.sdk.api import ESMProtein, LogitsConfig

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ESM3.from_pretrained("esm3_sm_open_v1")
    if device == 'cuda' and not torch.cuda.is_bf16_supported():
        model = model.half()
    model = model.to(device).eval()

    config = LogitsConfig(sequence=True, return_embeddings=True)

    def _embed_seqs(seqs):
        all_embs = []
        for seq in seqs:
            try:
                protein = ESMProtein(sequence=seq)
                protein_tensor = model.encode(protein)
                with torch.no_grad():
                    output = model.logits(protein_tensor, config)
                # output.embeddings: (1, L, 1536) — mean-pool excluding BOS/EOS
                emb = output.embeddings[:, 1:-1, :].mean(dim=1).squeeze(0).cpu().numpy()
                all_embs.append(_checked_embedding(emb, seq, 'ESM3'))
            except Exception as e:
                if seq and os.environ.get('KIRBY_PAPERS_RUN'):
                    raise
                print(f"    WARNING: ESM3 failed on seq (len={len(seq)}): {e}")
                all_embs.append(np.zeros(1536, dtype=np.float32))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs)
    l_embs = _embed_seqs(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_esm3_cdr(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM3 CDR-only pooled: H+L concatenated → (N, 3072)."""
    import torch
    from esm.models.esm3 import ESM3
    from esm.sdk.api import ESMProtein, LogitsConfig

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ESM3.from_pretrained("esm3_sm_open_v1")
    if device == 'cuda' and not torch.cuda.is_bf16_supported():
        model = model.half()
    model = model.to(device).eval()

    config = LogitsConfig(sequence=True, return_embeddings=True)

    def _embed_seqs(seqs):
        all_cdr_indices = [get_cdr_residue_indices(s) for s in seqs]
        all_embs = []
        for i, seq in enumerate(seqs):
            try:
                protein = ESMProtein(sequence=seq)
                protein_tensor = model.encode(protein)
                with torch.no_grad():
                    output = model.logits(protein_tensor, config)
                # CDR-pool over embeddings (1, L, 1536)
                emb = _cdr_pool(output.embeddings, [all_cdr_indices[i]])[0]
                all_embs.append(_checked_embedding(emb, seq, 'ESM3 CDR'))
            except Exception as e:
                if seq and os.environ.get('KIRBY_PAPERS_RUN'):
                    raise
                print(f"    WARNING: ESM3 CDR failed on seq (len={len(seq)}): {e}")
                all_embs.append(np.zeros(1536, dtype=np.float32))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs)
    l_embs = _embed_seqs(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


# ── SaProt (structure-aware protein LM, 1280D per chain) ─────────────────────


def embed_saprot(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """SaProt 650M embeddings: H+L concatenated → (N, 2560).

    SaProt uses Foldseek 3Di structural tokens interleaved with amino acid
    sequences. 3Di tokens are predicted using ProstT5 (pure Python).

    Requires: pip install transformers
    Models: westlake-repl/SaProt_650M_AF2 (~2.5GB), Rostlab/ProstT5 (~5.5GB)
    """
    import torch
    import kirby.representations.protein as _prot_mod
    from kirby.representations.protein import _predict_3di_with_prostt5, _interleave_aa_3di

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Predict 3Di for all chains at once
    all_seqs = list(heavy_seqs) + list(light_seqs)
    all_3di = _predict_3di_with_prostt5(all_seqs, device)
    h_3di = all_3di[:len(heavy_seqs)]
    l_3di = all_3di[len(heavy_seqs):]

    # Interleave AA + 3Di
    h_sa = [_interleave_aa_3di(s.upper().strip(), di) for s, di in zip(heavy_seqs, h_3di)]
    l_sa = [_interleave_aa_3di(s.upper().strip(), di) for s, di in zip(light_seqs, l_3di)]

    # Load SaProt model (reuse singleton from protein.py)
    if _prot_mod._SAPROT_MODEL is None:
        from transformers import EsmTokenizer, EsmModel
        print("  Loading SaProt (westlake-repl/SaProt_650M_AF2)...")
        _prot_mod._SAPROT_TOKENIZER = EsmTokenizer.from_pretrained(
            'westlake-repl/SaProt_650M_AF2'
        )
        _prot_mod._SAPROT_MODEL = EsmModel.from_pretrained(
            'westlake-repl/SaProt_650M_AF2'
        ).to(device).eval()

    model = _prot_mod._SAPROT_MODEL
    tokenizer = _prot_mod._SAPROT_TOKENIZER

    def _embed_seqs(sa_seqs):
        all_embs = []
        for sa_seq in sa_seqs:
            try:
                inputs = tokenizer(
                    sa_seq, return_tensors='pt', padding=False,
                    truncation=True, max_length=2048,
                ).to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                emb = outputs.last_hidden_state[:, 1:-1, :].mean(dim=1)
                all_embs.append(_checked_embedding(emb.squeeze(0).cpu().numpy(), sa_seq, 'SaProt'))
            except Exception as e:
                if sa_seq and os.environ.get('KIRBY_PAPERS_RUN'):
                    raise
                print(f"    WARNING: SaProt failed: {e}")
                all_embs.append(np.zeros(1280, dtype=np.float32))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(h_sa)
    l_embs = _embed_seqs(l_sa)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_saprot_cdr(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """SaProt 650M CDR-only pooled: H+L concatenated → (N, 2560).

    SaProt tokenizer maps each AA+3Di pair to one token, so token positions
    correspond 1:1 with residue positions (same CDR index mapping as ESM-2).
    """
    import torch
    import kirby.representations.protein as _prot_mod
    from kirby.representations.protein import _predict_3di_with_prostt5, _interleave_aa_3di

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Predict 3Di for all chains at once
    all_seqs = list(heavy_seqs) + list(light_seqs)
    all_3di = _predict_3di_with_prostt5(all_seqs, device)
    h_3di = all_3di[:len(heavy_seqs)]
    l_3di = all_3di[len(heavy_seqs):]

    # Interleave AA + 3Di
    h_sa = [_interleave_aa_3di(s.upper().strip(), di) for s, di in zip(heavy_seqs, h_3di)]
    l_sa = [_interleave_aa_3di(s.upper().strip(), di) for s, di in zip(light_seqs, l_3di)]

    # Load SaProt model (reuse singleton from protein.py)
    if _prot_mod._SAPROT_MODEL is None:
        from transformers import EsmTokenizer, EsmModel
        print("  Loading SaProt (westlake-repl/SaProt_650M_AF2)...")
        _prot_mod._SAPROT_TOKENIZER = EsmTokenizer.from_pretrained(
            'westlake-repl/SaProt_650M_AF2'
        )
        _prot_mod._SAPROT_MODEL = EsmModel.from_pretrained(
            'westlake-repl/SaProt_650M_AF2'
        ).to(device).eval()

    model = _prot_mod._SAPROT_MODEL
    tokenizer = _prot_mod._SAPROT_TOKENIZER

    def _embed_seqs(sa_seqs, orig_seqs):
        all_cdr_indices = [get_cdr_residue_indices(s) for s in orig_seqs]
        all_embs = []
        for i, sa_seq in enumerate(sa_seqs):
            try:
                inputs = tokenizer(
                    sa_seq, return_tensors='pt', padding=False,
                    truncation=True, max_length=2048,
                ).to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                # CDR-pool: token positions = residue positions for SaProt
                emb = _cdr_pool(outputs.last_hidden_state, [all_cdr_indices[i]])[0]
                all_embs.append(_checked_embedding(emb, orig_seqs[i], 'SaProt CDR'))
            except Exception as e:
                if orig_seqs[i] and os.environ.get('KIRBY_PAPERS_RUN'):
                    raise
                print(f"    WARNING: SaProt CDR failed: {e}")
                all_embs.append(np.zeros(1280, dtype=np.float32))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(h_sa, heavy_seqs)
    l_embs = _embed_seqs(l_sa, light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


# ── MINT (protein foundation model, 1280D per chain) ────────────────────────

def embed_mint(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """MINT embeddings: H+L concatenated -> (N, 2560). 1280D per chain."""
    from kirby.representations.protein import create_mint_protein_embeddings
    h_embs = create_mint_protein_embeddings(heavy_seqs)
    l_embs = create_mint_protein_embeddings(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


# ── AIDO.Protein-16B (MoE protein foundation model, 2304D per chain) ─────────

def embed_aido_protein(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """AIDO.Protein-16B embeddings: H+L concatenated -> (N, 4608). 2304D per chain.

    WARNING: Requires ~32GB VRAM in float16. CUDA strongly recommended.
    """
    from kirby.representations.protein import create_aido_protein_embeddings
    h_embs = create_aido_protein_embeddings(heavy_seqs)
    l_embs = create_aido_protein_embeddings(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


# ── xTrimoPGLM-1B (BioMap, 1B MLM, ~2048D per chain) ────────────────────────

def embed_xtrimopglm(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """xTrimoPGLM-1B embeddings: H+L concatenated -> (N, ~4096). ~2048D per chain."""
    from kirby.representations.protein import create_xtrimopglm_protein_embeddings
    h_embs = create_xtrimopglm_protein_embeddings(heavy_seqs)
    l_embs = create_xtrimopglm_protein_embeddings(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


# ── Intermediate layer extraction ────────────────────────────────────────────


def _embed_single_chain_midlayers(
    heavy_seqs: List[str],
    light_seqs: List[str],
    model_name: str,
    layer_start: int,
    layer_end: int,
    batch_size: int = 8,
) -> np.ndarray:
    """Embed H and L by averaging intermediate hidden layers, concatenate.

    Instead of using the last layer (which may be too task-specific for the
    pretraining objective), average layers [layer_start, layer_end] inclusive.
    For ESM-2 650M (33 layers): averaging layers 20-33 improved unsupervised
    clustering ARI from 0.268 → 0.354.

    Args:
        layer_start: First layer to include (0-indexed, layer 0 = embedding layer)
        layer_end: Last layer to include (inclusive)
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True, trust_remote_code=True).eval().to(device)

    def _embed_seqs(seqs):
        all_embs = []
        for start in range(0, len(seqs), batch_size):
            batch = seqs[start:start + batch_size]
            inputs = tokenizer(batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=512).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            # outputs.hidden_states: tuple of (B, L, D), one per layer + embedding
            # Average selected layers
            selected = torch.stack(
                outputs.hidden_states[layer_start:layer_end + 1], dim=0
            ).mean(dim=0)  # (B, L, D)
            # Mean-pool over non-padding tokens
            mask = inputs['attention_mask'].unsqueeze(-1).float()
            pooled = (selected * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            all_embs.append(pooled.cpu().numpy())
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs)
    l_embs = _embed_seqs(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_esm2_midlayers(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 650M mid-layer averaged (layers 20-33): H+L → (N, 2560)."""
    return _embed_single_chain_midlayers(
        heavy_seqs, light_seqs,
        'facebook/esm2_t33_650M_UR50D',
        layer_start=20, layer_end=33,
    )


def embed_esm2_layer24(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 650M single layer 24: H+L → (N, 2560).

    Literature suggests middle-late layers capture the best fitness-relevant
    signal for unsupervised variant effect prediction. Layer 24 of 33
    is in the sweet spot between task-specific final layers and generic early layers.
    """
    return _embed_single_chain_midlayers(
        heavy_seqs, light_seqs,
        'facebook/esm2_t33_650M_UR50D',
        layer_start=24, layer_end=24,
    )


def embed_esm2_early(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 650M early layers averaged (layers 0-16): H+L → (N, 2560).

    Early layers capture different information than late layers — more local,
    syntax-level patterns vs. global evolutionary signal. Gives the hybrid
    search a complementary ESM-2 representation.
    """
    return _embed_single_chain_midlayers(
        heavy_seqs, light_seqs,
        'facebook/esm2_t33_650M_UR50D',
        layer_start=0, layer_end=16,
    )


# ── ESM-2 concat-chain (paired-aware) ────────────────────────────────────────


def embed_esm2_concat(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 concat-chain: embed H+L as a single sequence → (N, 1280).

    Instead of embedding H and L separately and concatenating (losing
    cross-chain context), concatenates the sequences and passes them
    through ESM-2 as one input. Typical VH+VL = ~230 residues, well
    within ESM-2's 1022-token limit.

    Returns 1280D (single embedding, not H+L concat).
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = 'facebook/esm2_t33_650M_UR50D'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval().to(device)
    batch_size = 8

    # Concatenate H+L into single sequences
    concat_seqs = [h + l for h, l in zip(heavy_seqs, light_seqs)]

    all_embs = []
    for start in range(0, len(concat_seqs), batch_size):
        batch = concat_seqs[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors='pt', padding=True,
                           truncation=True, max_length=1022).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        all_embs.append(_mean_pool(outputs, inputs['attention_mask'],
                                   exclude_bos=True, exclude_eos=True))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(all_embs).astype(np.float32)


# ── ESM-2 CDR3-only pooling ──────────────────────────────────────────────────


def get_cdr3_residue_indices(sequence: str) -> List[int]:
    """Get 0-based residue indices of CDR3 positions (IMGT 105-117) using ANARCI.

    CDR3 is the most variable region and most important for binding specificity.
    Falls back to full pooling if ANARCI fails.
    """
    try:
        from anarci import anarci as run_anarci
    except ImportError:
        return list(range(len(sequence)))

    results = run_anarci([('q', sequence)], scheme='imgt')
    numbering = results[0]

    if not numbering or not numbering[0]:
        return list(range(len(sequence)))

    positions = numbering[0][0][0]

    cdr3_lo, cdr3_hi = 105, 117
    cdr3_indices = []
    raw_idx = 0
    for (pos_num, _insertion), aa in positions:
        if aa == '-':
            continue
        if cdr3_lo <= pos_num <= cdr3_hi:
            cdr3_indices.append(raw_idx)
        raw_idx += 1

    if not cdr3_indices:
        return list(range(len(sequence)))

    return cdr3_indices


def embed_esm2_cdr3(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 CDR3-only pooled: H+L concatenated → (N, 2560).

    Pools ESM-2 per-residue embeddings only over CDR3 residues (IMGT 105-117).
    CDR3 is the most variable region and dominant determinant of binding
    specificity. Complementary to full CDR pooling (CDR1+2+3).
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = 'facebook/esm2_t33_650M_UR50D'
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True).eval().to(device)
    batch_size = 8

    def _embed_seqs(seqs):
        all_cdr3_indices = [get_cdr3_residue_indices(s) for s in seqs]
        all_embs = []
        for start in range(0, len(seqs), batch_size):
            batch = seqs[start:start + batch_size]
            batch_cdr3 = all_cdr3_indices[start:start + batch_size]
            inputs = tokenizer(batch, return_tensors='pt', padding=True,
                               truncation=True, max_length=512).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            all_embs.append(_cdr_pool(outputs.last_hidden_state, batch_cdr3))
        return np.vstack(all_embs)

    h_embs = _embed_seqs(heavy_seqs)
    l_embs = _embed_seqs(light_seqs)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _concat_hl(h_embs, l_embs, light_seqs)


# ── Ab-RoBERTa (mogam-ai/Ab-RoBERTa) ────────────────────────────────────────


def embed_abroberta(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """Ab-RoBERTa embeddings: H+L concatenated → (N, 1536).

    Ab-RoBERTa is a RoBERTa-based antibody language model (125M params)
    trained on antibody sequences. Uses standard HuggingFace transformers API.
    max_position_embeddings=152, so truncate to 150 (+ 2 special tokens).

    HF model: mogam-ai/Ab-RoBERTa
    """
    return _embed_single_chain_model(
        heavy_seqs, light_seqs,
        'mogam-ai/Ab-RoBERTa',
        max_length=150,
    )


def embed_abroberta_cdr(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """Ab-RoBERTa CDR-only pooled: H+L concatenated → (N, 1536)."""
    return _embed_single_chain_cdr(
        heavy_seqs, light_seqs,
        'mogam-ai/Ab-RoBERTa',
        max_length=150,
    )


# ── AMPLIFY 350M ──────────────────────────────────────────────────────────────


def embed_amplify(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """AMPLIFY 350M embeddings: H+L concatenated → (N, 1920).

    Drop-in ESM-2 alternative. 350M parameter protein language model
    from Mila/Chandar Lab.

    Requires: pip install transformers
    HF model: chandar-lab/AMPLIFY_350M
    """
    return _embed_single_chain_model(
        heavy_seqs, light_seqs,
        'chandar-lab/AMPLIFY_350M',
    )


def embed_amplify_cdr(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """AMPLIFY 350M CDR-only pooled: H+L concatenated → (N, 1920)."""
    return _embed_single_chain_cdr(
        heavy_seqs, light_seqs,
        'chandar-lab/AMPLIFY_350M',
    )


def embed_igt5(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """IgT5 paired embeddings → (N, 1024).

    IgT5 is a T5-based paired antibody language model from Exscientia.
    Uses T5EncoderModel (encoder-only) for embedding extraction.

    Input format: space-separated residues, chains joined by ' </s> '.
    Pooling: mean over non-special tokens (excludes separator and EOS).

    Requires: pip install transformers sentencepiece
    HF model: Exscientia/IgT5
    """
    import torch
    from transformers import T5Tokenizer, T5EncoderModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = 'Exscientia/IgT5'
    tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_name).eval().to(device)
    batch_size = 4  # T5 is larger than BERT

    all_embs = []

    has_light_chains = _has_light(light_seqs)

    for start in range(0, len(heavy_seqs), batch_size):
        h_batch = heavy_seqs[start:start + batch_size]
        l_batch = light_seqs[start:start + batch_size]
        # IgT5 expects: space-separated AAs, chains joined by ' </s> '
        if has_light_chains:
            paired = [
                ' '.join(list(h)) + ' </s> ' + ' '.join(list(l))
                for h, l in zip(h_batch, l_batch)
            ]
        else:
            paired = [' '.join(list(h)) for h in h_batch]
        inputs = tokenizer(
            paired, return_tensors='pt', padding=True,
            truncation=True, max_length=512,
            add_special_tokens=True,
        ).to(device)
        # Build special_tokens_mask: 1 for pad/EOS/separator tokens, 0 for residues
        # IgT5 special token IDs: pad=0, eos=1, unk=2
        special_ids = {tokenizer.pad_token_id, tokenizer.eos_token_id}
        special_mask = torch.isin(inputs['input_ids'],
                                   torch.tensor(list(special_ids), device=device)).long()
        with torch.no_grad():
            outputs = model(**inputs)
        # Pool over non-special tokens (excludes </s> separator + final EOS)
        hidden = outputs.last_hidden_state  # (B, L, 1024)
        # special_mask: 1 = special, 0 = residue
        residue_mask = (1 - special_mask).unsqueeze(-1).float()  # (B, L, 1)
        pooled = (hidden * residue_mask).sum(dim=1) / residue_mask.sum(dim=1).clamp(min=1)
        all_embs.append(pooled.cpu().numpy())

    return np.vstack(all_embs).astype(np.float32)


def embed_s2alm(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """S2ALM antibody language model embeddings — SCAFFOLD.

    S2ALM (sequence-structure antibody LM) — public weights are not confirmed
    available. This is a graceful-skip shell: it raises a clear error so the
    per-rep loader skips it (flagged, not dropped). Wire the real model here
    once weights are confirmed.
    NOTE: not runnable — needs confirmed S2ALM weights.
    """
    try:
        import s2alm  # noqa: F401
    except ImportError:
        pass
    raise NotImplementedError(
        "S2ALM embedding is not wired: public weights are unconfirmed. "
        "Confirm the model + weights source, then implement here."
    )


def embed_prosst(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ProSST embeddings: H+L concatenated → (N, 2*hidden_size).

    Structure-aware protein LM (NeurIPS 2024). Reuses the protein-side
    `create_prosst_protein_embeddings`, which runs sequence-only (neutral
    structure tokens) unless real per-residue structure tokens are supplied —
    see that function's docstring for the structure-quantizer step needed for
    the intended structure-aware embeddings.

    Requires: pip install transformers (model AI4Protein/ProSST-2048 auto-downloads).
    Status: code wired; sequence-only path (structure track uninformative).
    """
    from kirby.representations.protein import create_prosst_protein_embeddings
    h_embs = create_prosst_protein_embeddings(list(heavy_seqs))
    if not _has_light(light_seqs):
        return h_embs.astype(np.float32)
    l_embs = create_prosst_protein_embeddings(list(light_seqs))
    return _concat_hl(h_embs, l_embs, light_seqs)



# ── Structural features (from structural.py) ─────────────────────────────────


def embed_structural(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """Combined structural features: SASA + confidence + paratope → (N, 28).

    Uses ABodyBuilder2 (ImmuneBuilder) for structure prediction.
    Outside Papers, falls back to paratope-only (8D, zero-padded to 28D) if unavailable.

    Requires: pip install ImmuneBuilder biopython
    """
    from kirby.representations.structural import compute_structural_features
    return compute_structural_features(heavy_seqs, list(light_seqs)).astype(np.float32)


def embed_paratope(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """Sequence-based paratope features → (N, 8).

    No structure prediction needed — purely from CDR boundaries.
    Fast, CPU-only, no dependencies beyond BioPython.
    """
    from kirby.representations.structural import compute_paratope_features
    n = len(heavy_seqs)
    features = np.zeros((n, 8), dtype=np.float32)
    for i in range(n):
        light = light_seqs[i] if light_seqs else None
        features[i] = compute_paratope_features(heavy_seqs[i], light)
    return features


# ── Per-residue helpers for entropy/region pooling ────────────────────────

_ENTROPY_MODEL = 'facebook/esm2_t33_650M_UR50D'
_ENTROPY_RECIPE = 'imgt-first-entropy20-v1'


def _extract_per_residue_esm2_chain(
    sequences: List[str],
    batch_size: int = 4,
) -> List[np.ndarray]:
    """Extract per-residue ESM-2 hidden states. Returns list of (L_i, 1280)."""
    return list(_iter_per_residue_esm2_chain(sequences, batch_size))


def _iter_per_residue_esm2_chain(sequences, batch_size=4, *, revision=None):
    """Keep one batch in memory when writing a per-residue table."""
    import torch
    from transformers import AutoTokenizer, AutoModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    options = {'revision': revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(_ENTROPY_MODEL, **options)
    if revision == 'main':  # The first tokenizer download resolves the revision.
        revision = _entropy_revision()
        if not revision:
            raise ValueError('Cannot verify the downloaded ESM-2 revision')
        options['revision'] = revision
    model = AutoModel.from_pretrained(_ENTROPY_MODEL, **options).eval().to(device)
    if revision and getattr(model.config, '_commit_hash', None) != revision:
        raise ValueError('Loaded ESM-2 revision differs from the requested revision')

    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors='pt', padding=True,
                           truncation=True, max_length=512).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        hidden = outputs.last_hidden_state
        for j in range(len(batch)):
            seq_len = len(batch[j])
            emb = hidden[j, 1:seq_len + 1, :].cpu().numpy().astype(np.float32)
            yield emb

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _compute_entropy_from_maps(
    sequences: List[str],
    pos_maps_list: List[dict],
) -> dict:
    """Compute Shannon entropy at each IMGT position across sequences."""
    from collections import Counter, defaultdict

    position_aas = defaultdict(list)
    for seq, pos_map in zip(sequences, pos_maps_list):
        for imgt_pos, raw_idx in pos_map.items():
            if raw_idx < len(seq):
                position_aas[imgt_pos].append(seq[raw_idx])

    entropy_map = {}
    for imgt_pos, aas in position_aas.items():
        counts = Counter(aas)
        total = len(aas)
        if total == 0:
            entropy_map[imgt_pos] = 0.0
            continue
        probs = np.array([c / total for c in counts.values()])
        probs = probs[probs > 0]
        entropy_map[imgt_pos] = float(-np.sum(probs * np.log2(probs)))

    return entropy_map


def _get_top_k_variable_indices(
    pos_map: dict,
    entropy_map: dict,
    k: int,
    seq_len: int,
) -> List[int]:
    """Get 0-based raw indices of top-k highest-entropy IMGT positions."""
    if not pos_map:
        return list(range(min(k, seq_len)))

    scored = [(entropy_map.get(imgt_pos, 0.0), raw_idx)
              for imgt_pos, raw_idx in pos_map.items()]
    scored.sort(key=lambda x: -x[0])
    indices = sorted([raw_idx for _, raw_idx in scored[:k]])
    return indices if indices else list(range(min(k, seq_len)))


def _pool_indices(token_embs: np.ndarray, indices: List[int]) -> np.ndarray:
    """Mean-pool token embeddings at given indices. Returns (D,) vector."""
    if not indices:
        return token_embs.mean(axis=0)
    valid = [i for i in indices if i < token_embs.shape[0]]
    if not valid:
        return token_embs.mean(axis=0)
    return token_embs[valid].mean(axis=0)


# ── Entropy/region-aware pooling reps ─────────────────────────────────────


def embed_esm2_entropy_top20(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 entropy-guided pooling: top-20 variable positions → (N, 2560).

    Computes per-position Shannon entropy across the dataset using IMGT
    numbering, then pools ESM-2 per-residue embeddings at the 20
    highest-entropy positions per chain.
    """
    def _process_chain(sequences):
        if not sequences or all(s == '' for s in sequences):
            return np.zeros((len(heavy_seqs), 1280), dtype=np.float32)

        print(f"    Extracting per-residue ESM-2...", flush=True)
        token_embs = _extract_per_residue_esm2_chain(sequences)

        print(f"    Computing IMGT position maps...", flush=True)
        pos_maps = [get_imgt_position_map(s) for s in sequences]

        print(f"    Computing positional entropy...", flush=True)
        entropy_map = _compute_entropy_from_maps(sequences, pos_maps)

        pooled = []
        for i in range(len(sequences)):
            indices = _get_top_k_variable_indices(
                pos_maps[i], entropy_map, k=20, seq_len=token_embs[i].shape[0])
            pooled.append(_pool_indices(token_embs[i], indices))

        return np.vstack(pooled)

    h_embs = _process_chain(heavy_seqs)
    l_embs = _process_chain(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_esm2_per_cdr(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 per-CDR pooling: CDR1, CDR2, CDR3 separately → (N, 7680).

    Unlike esm2_cdr which pools ALL CDR tokens together into one vector,
    this keeps each CDR region separate and concatenates them.
    """
    cdr_regions = ['CDR1', 'CDR2', 'CDR3']

    def _process_chain(sequences):
        if not sequences or all(s == '' for s in sequences):
            return np.zeros((len(heavy_seqs), 1280 * 3), dtype=np.float32)

        print(f"    Extracting per-residue ESM-2...", flush=True)
        token_embs = _extract_per_residue_esm2_chain(sequences)

        print(f"    Computing IMGT regions...", flush=True)
        regions_list = [get_region_indices(s) for s in sequences]

        pooled = []
        for i in range(len(sequences)):
            parts = []
            for r in cdr_regions:
                indices = regions_list[i].get(r, [])
                parts.append(_pool_indices(token_embs[i], indices))
            pooled.append(np.concatenate(parts))

        return np.vstack(pooled)

    h_embs = _process_chain(heavy_seqs)
    l_embs = _process_chain(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


def embed_esm2_per_region(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 per-region pooling: all 7 IMGT regions separately → (N, 17920).

    Pools FR1, CDR1, FR2, CDR2, FR3, CDR3, FR4 separately per chain,
    then concatenates H + L.
    """
    region_order = ['FR1', 'CDR1', 'FR2', 'CDR2', 'FR3', 'CDR3', 'FR4']

    def _process_chain(sequences):
        if not sequences or all(s == '' for s in sequences):
            return np.zeros((len(heavy_seqs), 1280 * 7), dtype=np.float32)

        print(f"    Extracting per-residue ESM-2...", flush=True)
        token_embs = _extract_per_residue_esm2_chain(sequences)

        print(f"    Computing IMGT regions...", flush=True)
        regions_list = [get_region_indices(s) for s in sequences]

        pooled = []
        for i in range(len(sequences)):
            parts = []
            for r in region_order:
                indices = regions_list[i].get(r, [])
                parts.append(_pool_indices(token_embs[i], indices))
            pooled.append(np.concatenate(parts))

        return np.vstack(pooled)

    h_embs = _process_chain(heavy_seqs)
    l_embs = _process_chain(light_seqs)
    return _concat_hl(h_embs, l_embs, light_seqs)


# ── Registry ──────────────────────────────────────────────────────────────────

# =============================================================================
# PER-FOLD FACTORIES (no data leakage — fit on train, transform both)
# =============================================================================


def _entropy_digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def _entropy_revision():
    """Read the local Hugging Face revision without importing the model."""
    home = os.getenv('HF_HOME', os.path.join(os.getenv('XDG_CACHE_HOME', '~/.cache'), 'huggingface'))
    hub = os.getenv('TRANSFORMERS_CACHE') or os.getenv('HF_HUB_CACHE') or os.getenv(
        'HUGGINGFACE_HUB_CACHE', os.path.join(home, 'hub'))
    ref = Path(hub).expanduser() / ('models--' + _ENTROPY_MODEL.replace('/', '--')) / 'refs/main'
    if not ref.exists():
        return None  # First download can populate the cache during extraction.
    revision = ref.read_text().strip()
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError(f'Invalid ESM-2 revision in {ref}')
    return revision


def _entropy_inputs(heavy_seqs, light_seqs):
    heavy = tuple(heavy_seqs)
    light = tuple(light_seqs) if light_seqs is not None else ()
    if not heavy or (light and len(light) != len(heavy)):
        raise ValueError('Expected ordered heavy sequences and matching light sequences')
    chains = (heavy, light) if _has_light(light) else (heavy,)
    unique = list(dict.fromkeys(seq for chain in chains for seq in chain))
    # The tokenizer reserves two of its 512 tokens for BOS and EOS.
    if any(not isinstance(seq, str) or not 0 < len(seq) <= 510
           or '\n' in seq or '\r' in seq for seq in unique):
        raise ValueError('ESM-2 requires nonempty chains of at most 510 residues')
    revision = _entropy_revision()
    key = _entropy_digest([_ENTROPY_RECIPE, _ENTROPY_MODEL, revision, chains])
    return chains, unique, revision, key


def _entropy_folder(cache_dir, key):
    path = Path(cache_dir).absolute() / ('esm2-' + key)
    if '..' in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f'Expected a private ESM-2 cache without links at {path}')
    return path


def _entropy_maps(unique, records):
    if len(unique) != len(records):
        raise ValueError('ESM-2 numbering does not match the ordered sequences')
    maps = {}
    for seq, pairs in zip(unique, records):
        mapping = dict(pairs)
        indices = list(mapping.values())
        if (not mapping or len(mapping) != len(pairs)
                or any(type(p) is not int or p <= 0 for p in mapping)
                or any(type(i) is not int or not 0 <= i < len(seq) for i in indices)
                or indices != sorted(set(indices))):
            raise ValueError('Missing or invalid IMGT numbering for ESM-2 entropy')
        maps[seq] = mapping
    return maps


def _entropy_file_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


class _ESM2EntropyTable:
    """Only the frozen residue vectors and IMGT numbering are shared across folds."""

    def __init__(self, chains, maps, values, identity):
        self.identity = identity
        self.shape = (len(chains[0]), 1280 * len(chains))
        self._chains = chains
        self._maps = maps
        self._residues = {}
        start = 0
        for seq, mapping in maps.items():
            end = start + len(mapping)
            # The cache omits residues without a numbered position. Preserve
            # the original ordering for both tie breaking and float32 pooling.
            self._residues[seq] = ({p: i for i, p in enumerate(mapping)}, values[start:end])
            start = end
        self._last_entropy = (None, None)

    def _indices(self, indices):
        idx = np.asarray(indices)
        if idx.ndim != 1 or (idx.size and (idx.dtype.kind not in 'iu'
                or idx.min() < 0 or idx.max() >= len(self._chains[0]))):
            raise ValueError('Expected valid sample indices for ESM-2 entropy')
        return tuple(idx.tolist())

    def _entropy(self, train_indices):
        train = self._indices(train_indices)
        if not train:
            raise ValueError('ESM-2 entropy requires training samples')
        previous, rankings = self._last_entropy
        if train != previous:
            rankings = []
            for chain in self._chains:
                sequences = [chain[i] for i in train]
                rankings.append(_compute_entropy_from_maps(
                    sequences, [self._maps[seq] for seq in sequences]))
            self._last_entropy = (train, rankings)
        return rankings

    def vocabulary(self, train_indices):
        """Top 20 training positions per chain, before individual sequence gaps."""
        return tuple((role, pos)
                     for role, scores in zip('HL', self._entropy(train_indices))
                     for pos in sorted(scores, key=lambda p: -scores[p])[:20])

    def view(self, train_indices, sample_indices=None):
        """Use the factory's per-sequence top 20. Unseen positions score zero."""
        rows = (range(len(self._chains[0])) if sample_indices is None
                else self._indices(sample_indices))
        values = np.empty((len(rows), self.shape[1]), dtype=np.float32)
        for j, scores in enumerate(self._entropy(train_indices)):
            chain = self._chains[j]
            for row, i in enumerate(rows):
                positions, tokens = self._residues[chain[i]]
                selected = _get_top_k_variable_indices(positions, scores, 20, len(tokens))
                values[row, j * 1280:(j + 1) * 1280] = _pool_indices(tokens, selected)
        return values


def _entropy_record(folder, key):
    # The queue checks this small record under the ledger lock. Only a search
    # or build needs to parse the much larger list of numbered positions.
    index, data, positions = folder / 'index.json', folder / 'residues.npy', folder / 'positions.json'
    if any(path.is_symlink() or not path.is_file() for path in (index, data, positions)):
        raise ValueError(f'Missing or linked ESM-2 residue cache in {folder}')
    record = json.loads(index.read_text())
    if not isinstance(record, dict) or record.get('inputs') != key:
        raise ValueError(f'Invalid ESM-2 inputs in {folder}')
    checksum = record.pop('checksum', None)
    if (record.get('stamp') != _entropy_file_stamp(data)
            or record.get('positions_stamp') != _entropy_file_stamp(positions)
            or checksum != _entropy_digest(record)):
        raise ValueError(f'Invalid ESM-2 residue record in {folder}')
    return record


def _load_entropy_table(folder, chains, unique, key):
    record = _entropy_record(folder, key)
    records = json.loads((folder / 'positions.json').read_text())
    if _entropy_digest([key, records, record['digest']]) != record['identity']:
        raise ValueError(f'Invalid ESM-2 position maps in {folder}')
    maps = _entropy_maps(unique, records)
    values = np.load(folder / 'residues.npy', mmap_mode='r', allow_pickle=False)
    if values.dtype != np.float32 or values.shape != (sum(map(len, maps.values())), 1280):
        raise ValueError(f'Invalid ESM-2 residue array in {folder}')
    return _ESM2EntropyTable(chains, maps, values, record['identity'])


def esm2_entropy_cache_info(cache_dir):
    """Return the unique current table's scheduling information without raw sequences."""
    try:
        root = _entropy_folder(cache_dir, '').parent
        revision = _entropy_revision()
        found = []
        for child in root.glob('esm2-*'):
            key = child.name[5:]
            record = _entropy_record(_entropy_folder(root, key), key)
            if (record['revision'] == revision and record['model'] == _ENTROPY_MODEL
                    and record['recipe'] == _ENTROPY_RECIPE):
                found.append({k: record[k] for k in (
                    'n_samples', 'identity', 'inputs', 'ordered_sequences', 'order_sha1', 'width')})
        return found[0] if len(found) == 1 else None
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        return None


def esm2_entropy_cache_exists(heavy_seqs, light_seqs, cache_dir):
    """Check the ordered inputs, numbering and array header without loading ESM-2."""
    try:
        esm2_entropy_table(heavy_seqs, light_seqs, cache_dir, read_only=True)
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        return False
    return True


def esm2_entropy_table(heavy_seqs, light_seqs, cache_dir=None, *, read_only=False):
    """Build one table per ordered task. Searches use read_only=True on the private cache."""
    chains, unique, revision, key = _entropy_inputs(heavy_seqs, light_seqs)
    folder = _entropy_folder(cache_dir, key) if cache_dir is not None else None
    if folder is not None and folder.exists():
        return _load_entropy_table(folder, chains, unique, key)
    if read_only:
        raise FileNotFoundError(f'Build ESM-2 training inputs before searching. Missing {folder}')

    records = [list(get_imgt_position_map(seq).items()) for seq in unique]
    maps = _entropy_maps(unique, records)
    shape = (sum(map(len, maps.values())), 1280)

    def fill(values):
        digest = hashlib.sha256()
        start = 0
        vectors = iter(_iter_per_residue_esm2_chain(unique, revision=revision or 'main'))
        for seq in unique:
            tokens = next(vectors, None)
            if (tokens is None or tokens.shape != (len(seq), 1280) or tokens.dtype != np.float32
                    or not np.isfinite(tokens).all()):
                raise ValueError('Invalid ESM-2 residue vectors')
            end = start + len(maps[seq])
            values[start:end] = tokens[list(maps[seq].values())]
            digest.update(values[start:end])
            start = end
        if next(vectors, None) is not None:
            raise ValueError('Unexpected extra ESM-2 residue vectors')
        return digest.hexdigest()

    if folder is None:
        values = np.empty(shape, dtype=np.float32)
        identity = _entropy_digest([key, records, fill(values)])
        return _ESM2EntropyTable(chains, maps, values, identity)

    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix='.esm2-') as temp:
        data = Path(temp) / 'residues.npy'
        values = np.lib.format.open_memmap(data, mode='w+', dtype=np.float32, shape=shape)
        digest = fill(values)
        values.flush()
        del values
        if revision is None:  # Bind the completed first download to its cached revision.
            _, _, revision, key = _entropy_inputs(chains[0], chains[1] if len(chains) == 2 else None)
            folder = _entropy_folder(cache_dir, key)
        light = chains[1] if len(chains) == 2 else [''] * len(chains[0])
        content = '\n'.join(chains[0]) + '\n\n' + '\n'.join(light)
        order = hashlib.sha1()
        for h, l in zip(chains[0], light):
            order.update(f'{h}|{l}'.encode('utf-8', 'replace') + b'\x00')
        positions = Path(temp) / 'positions.json'
        positions.write_text(json.dumps(records, separators=(',', ':')))
        record = dict(inputs=key, recipe=_ENTROPY_RECIPE, digest=digest, stamp=_entropy_file_stamp(data),
                      positions_stamp=_entropy_file_stamp(positions),
                      model=_ENTROPY_MODEL, revision=revision, n_samples=len(chains[0]),
                      width=1280 * len(chains), order_sha1=order.hexdigest(),
                      ordered_sequences=hashlib.sha256(content.encode()).hexdigest())
        record['identity'] = _entropy_digest([key, records, digest])
        record['checksum'] = _entropy_digest(record)
        (Path(temp) / 'index.json').write_text(json.dumps(record, separators=(',', ':')))
        try:
            os.rename(temp, folder)
        except OSError:
            if not folder.is_dir() or folder.is_symlink():
                raise
            # Another builder published first. Validate the winning cache below.
    return _load_entropy_table(folder, chains, unique, key)


def make_esm2_entropy_factory(heavy_seqs: List[str], light_seqs: List[str]):
    """Factory for per-fold ESM-2 entropy-guided pooling (no data leakage).

    Computes positional entropy on training sequences only per fold,
    then pools ESM-2 per-residue embeddings at the top-20 variable positions.

    Returns:
        Callable: factory(train_idx, val_idx, train_labels) -> (train, val)
    """
    def factory(train_idx, val_idx, train_labels):
        def _process_chain(sequences, all_indices, train_idx, val_idx):
            if not sequences or all(s == '' for s in sequences):
                n_total = len(train_idx) + len(val_idx)
                return (np.zeros((len(train_idx), 1280), dtype=np.float32),
                        np.zeros((len(val_idx), 1280), dtype=np.float32))

            # Extract per-residue ESM-2 for ALL sequences (expensive, do once)
            token_embs = _extract_per_residue_esm2_chain(sequences)

            # Compute IMGT position maps for ALL sequences
            pos_maps = [get_imgt_position_map(s) for s in sequences]

            # Compute entropy on TRAINING sequences only (prevents leakage)
            train_seqs = [sequences[i] for i in train_idx]
            train_pos_maps = [pos_maps[i] for i in train_idx]
            entropy_map = _compute_entropy_from_maps(train_seqs, train_pos_maps)

            # Pool both train and val using train-derived entropy
            def _pool_subset(indices):
                pooled = []
                for i in indices:
                    top_indices = _get_top_k_variable_indices(
                        pos_maps[i], entropy_map, k=20,
                        seq_len=token_embs[i].shape[0])
                    pooled.append(_pool_indices(token_embs[i], top_indices))
                return np.vstack(pooled)

            return _pool_subset(train_idx), _pool_subset(val_idx)

        h_train, h_val = _process_chain(heavy_seqs, None, train_idx, val_idx)
        if _has_light(light_seqs):
            l_train, l_val = _process_chain(light_seqs, None, train_idx, val_idx)
            train_embs = np.hstack([h_train, l_train]).astype(np.float32)
            val_embs = np.hstack([h_val, l_val]).astype(np.float32)
        else:
            train_embs = h_train.astype(np.float32)
            val_embs = h_val.astype(np.float32)
        return train_embs, val_embs

    return factory


# ── Antibody LM fine-tuning (LoRA) ───────────────────────────────────────────
#
# Real per-fold, leakage-safe fine-tuning lives in
# `kirby.finetuning.antibody_lora.make_antibody_lora_factory`: it LoRA-adapts a
# protein/antibody LM on the TRAIN sequences+labels of each fold and extracts
# mean-pooled embeddings for both train and val from the fine-tuned model. The
# heavy weights / GPU / `transformers` / `peft` deps are NOT available in every
# environment, so the wiring below mirrors the `embed_s2alm` graceful-skip
# convention: the code path exists and is registered, but raises a clear,
# actionable error (rather than crashing) when a dependency is missing, so the
# per-rep loader flags-and-skips the rep instead of dropping it silently.

# Supported fine-tune base models and the embedding-fitness rep dimension each
# fine-tuned heavy-chain extractor produces (see antibody_lora._MODEL_CONFIGS).
_FT_BASE_MODELS = {
    'esm2': 1280,
    'esmc': 1152,
    'esm3': 1536,
    'saprot': 1280,
    'prott5': 1024,
    'amplify': 960,
    'abroberta': 768,
    'mint': 1280,
}


def _require_ft_deps(base_model: str) -> None:
    """Raise a clear, actionable error if antibody LM fine-tuning can't run.

    Graceful-skip gate (mirrors `embed_s2alm`): the per-rep loader catches this
    and flags-and-skips the rep rather than crashing the whole survey. Triggers
    when torch / transformers / peft are not importable, when no GPU is present
    (LoRA fine-tuning per fold is GPU-bound), or when the requested base model
    is unknown / its weights are unavailable.
    """
    if base_model not in _FT_BASE_MODELS:
        raise NotImplementedError(
            f"Antibody LM fine-tuning base_model '{base_model}' is not wired. "
            f"Available base models: {sorted(_FT_BASE_MODELS)}."
        )
    missing = []
    try:
        import torch  # noqa: F401
    except ImportError:
        missing.append('torch')
    try:
        import transformers  # noqa: F401
    except ImportError:
        missing.append('transformers')
    try:
        import peft  # noqa: F401
    except ImportError:
        missing.append('peft')
    if missing:
        raise ImportError(
            f"Antibody LM fine-tuning (base_model='{base_model}') needs "
            f"{', '.join(missing)}. Install with `pip install {' '.join(missing)}` "
            f"on a GPU node, then re-run. Skipping this rep until available."
        )
    # GPU check — per-fold LoRA fine-tuning is not feasible on CPU.
    import torch
    if not torch.cuda.is_available():
        raise NotImplementedError(
            f"Antibody LM fine-tuning (base_model='{base_model}') requires a "
            f"CUDA GPU (per-fold LoRA fine-tune of a protein LM is GPU-bound); "
            f"none detected. Run on a GPU node. Skipping this rep until available."
        )


def make_antibody_ft_factory(
    heavy_seqs: List[str],
    light_seqs: List[str],
    dataset_name: str,
    base_model: str = 'esm2',
    lora_rank: int = 8,
    lora_alpha: int = 16,
    epochs: int = 5,
    lr: float = 2e-5,
    batch_size: int = 8,
    cache: bool = True,
):
    """Per-fold, leakage-safe antibody LM fine-tuning factory.

    Returns a factory `(train_idx, val_idx, train_labels) -> (train_embs,
    val_embs)` that LoRA fine-tunes `base_model` on the fold's TRAIN sequences +
    labels ONLY, then extracts mean-pooled embeddings for train and val from the
    fine-tuned model. Leakage is avoided because the fit only ever sees
    `train_idx` (val sequences are embedded by the already-fitted model, never
    used for the gradient step or early-stopping holdout); each fold trains a
    fresh adapter keyed on `train_idx` in the disk cache.

    Fine-tuning is parameter-efficient (LoRA on attention query/value
    projections) rather than full fine-tune — far cheaper per fold and the
    convention already established by `kirby.finetuning.antibody_lora`.

    Graceful-skip: raises ImportError (torch/transformers/peft missing) or
    NotImplementedError (no CUDA GPU, or unknown base_model / unavailable
    weights) with an actionable message — the per-rep loader flags-and-skips.

    Supported base_model values: esm2 (1280D), esmc (1152D), esm3 (1536D),
    saprot (1280D), prott5 (1024D), amplify (960D), abroberta (768D),
    mint (1280D).
    """
    _require_ft_deps(base_model)
    from kirby.finetuning.antibody_lora import make_antibody_lora_factory
    return make_antibody_lora_factory(
        heavy_seqs=heavy_seqs,
        light_seqs=light_seqs,
        dataset_name=dataset_name,
        base_model=base_model,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        cache=cache,
    )


def embed_esm2_ft(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """ESM-2 fine-tuning antibody rep (`esm2_ft`) — graceful-skip stub.

    Fine-tuning is inherently per-fold (fit on train only), so the real path is
    the factory `make_antibody_ft_factory(base_model='esm2')`, which the
    experiment harness must call with fold indices. The plain
    `(heavy_seqs, light_seqs)->(N,D)` signature used by `ANTIBODY_REPS` has no
    train/val split, so calling it here always raises — mirroring `embed_s2alm`
    so the per-rep loader flags-and-skips the static-embedding path and routes
    fine-tuning through the factory instead.

    See `make_antibody_ft_factory` for the runnable, leakage-safe entry point
    and its dependency / GPU graceful-skip behaviour.
    """
    _require_ft_deps('esm2')
    raise NotImplementedError(
        "esm2_ft is a fine-tuning rep and must be run per-fold via "
        "make_antibody_ft_factory(base_model='esm2'); it has no static "
        "(heavy_seqs, light_seqs)->embedding path."
    )


def embed_ablang2_ft(heavy_seqs: List[str], light_seqs: List[str]) -> np.ndarray:
    """AbLang2 fine-tuning antibody rep (`ablang2_ft`) — graceful-skip stub.

    AbLang2 is a paired antibody LM exposed through the `ablang2` package rather
    than a `transformers` AutoModel, so it is not yet in the LoRA factory's
    model table. This stub raises a clear error until an AbLang2 LoRA/adapter
    fine-tune path is wired (mirrors `embed_s2alm`); the per-rep loader
    flags-and-skips it meanwhile.
    """
    try:
        import ablang2  # noqa: F401
    except ImportError:
        pass
    raise NotImplementedError(
        "ablang2_ft (AbLang2 fine-tuning) is not wired: AbLang2 is served via "
        "the `ablang2` package, not a transformers/peft AutoModel, so it is "
        "absent from antibody_lora._MODEL_CONFIGS. Add an AbLang2 LoRA/adapter "
        "fine-tune path there, then route this through make_antibody_ft_factory."
    )


# ── Pair-level deduplication wrapper ──────────────────────────────────────────

def _dedup_embed(fn):
    """Wrap an (heavy_seqs, light_seqs)->ndarray function with pair dedup.

    Datasets like graphinity have ~250x duplication (50K mutations from ~200
    PDB structures sharing the same VH/VL). This embeds only unique pairs
    and maps results back, saving ~99% of inference time.
    """
    @functools.wraps(fn)
    def wrapper(heavy_seqs, light_seqs):
        n = len(heavy_seqs)
        seen = {}
        orig_to_unique = np.empty(n, dtype=np.intp)
        unique_h, unique_l = [], []
        for i in range(n):
            key = (heavy_seqs[i], light_seqs[i])
            if key not in seen:
                seen[key] = len(unique_h)
                unique_h.append(heavy_seqs[i])
                unique_l.append(light_seqs[i])
            orig_to_unique[i] = seen[key]

        n_unique = len(unique_h)
        if n_unique == n:
            return fn(heavy_seqs, light_seqs)

        print(f"  [dedup] {fn.__name__}: {n} -> {n_unique} unique pairs "
              f"({n / n_unique:.0f}x)")
        X_unique = fn(unique_h, unique_l)
        return X_unique[orig_to_unique]

    return wrapper


ANTIBODY_REPS = {
    'esm2': embed_esm2,                # 2560D
    'esmc': embed_esmc,                # 2304D
    'ablang2': embed_ablang2,           # 768D
    'antiberty': embed_antiberty,       # 1024D
    'prot_t5': embed_prot_t5,           # 2048D
    'onehot': onehot_encode,            # 5600D
    'blosum': blosum_encode,            # 5600D
    'aac': aac_encode,                  # 40D
    # CDR-specific (same dims, pooled over CDR residues only)
    'esm2_cdr': embed_esm2_cdr,        # 2560D
    'esmc_cdr': embed_esmc_cdr,        # 2304D
    'antiberty_cdr': embed_antiberty_cdr,  # 1024D
    'prot_t5_cdr': embed_prot_t5_cdr,  # 2048D
    # Intermediate layer averaged
    'esm2_midlayers': embed_esm2_midlayers,  # 2560D (layers 20-33 avg)
    # AMPLIFY 350M (Mila/Chandar Lab)
    'amplify': embed_amplify,                # 1920D (960 × 2)
    'amplify_cdr': embed_amplify_cdr,        # 1920D (CDR-pooled)
    # IgT5 (Exscientia, T5-based paired antibody LM)
    'igt5': embed_igt5,                      # paired T5 encoder
    # Structural (from structural.py, requires ImmuneBuilder for full 28D)
    'structural': embed_structural,          # 28D (SASA + confidence + paratope)
    'paratope': embed_paratope,              # 8D (sequence-based, no deps)
    # ESM3 (EvolutionaryScale, multimodal, 1536D per chain)
    'esm3': embed_esm3,                      # 3072D (1536 × 2)
    'esm3_cdr': embed_esm3_cdr,              # 3072D (CDR-pooled)
    # SaProt (structure-aware, ProstT5 for 3Di, 1280D per chain)
    'saprot': embed_saprot,                  # 2560D (1280 × 2)
    'saprot_cdr': embed_saprot_cdr,          # 2560D (CDR-pooled)
    # Entropy/region-aware pooling
    'esm2_entropy_top20': embed_esm2_entropy_top20,  # 2560D
    'esm2_per_cdr': embed_esm2_per_cdr,              # 7680D
    'esm2_per_region': embed_esm2_per_region,        # 17920D
    # ESM-2 layer selection variants (Issue 26)
    'esm2_layer24': embed_esm2_layer24,              # 2560D (single layer 24)
    'esm2_early': embed_esm2_early,                  # 2560D (layers 0-16 avg)
    # ESM-2 paired-aware and CDR3-only
    'esm2_concat': embed_esm2_concat,                # 1280D (H+L as single seq)
    'esm2_cdr3': embed_esm2_cdr3,                    # 2560D (CDR3-only pooled)
    # Ab-RoBERTa (mogam-ai, RoBERTa-based, 768D per chain)
    'abroberta': embed_abroberta,                    # 1536D (768 × 2)
    'abroberta_cdr': embed_abroberta_cdr,            # 1536D (CDR-pooled)
    # ProSST (structure-aware, NeurIPS 2024; sequence-only path until
    # structure tokens supplied — see embed_prosst docstring)
    'prosst': embed_prosst,                          # 2*hidden (H+L)
    # Antibody LM fine-tuning (LoRA, per-fold leakage-safe). Static-embedding
    # entries are graceful-skip stubs (raise until deps+GPU present, so the
    # loader flags-and-skips); the runnable path is make_antibody_ft_factory.
    'esm2_ft': embed_esm2_ft,                        # 1280D (LoRA ESM-2)
    'ablang2_ft': embed_ablang2_ft,                  # AbLang2 LoRA (not yet wired)
}

# LM reps (require GPU / torch / transformers)
ANTIBODY_LM_REPS = {
    'esm2', 'esmc', 'ablang2', 'antiberty', 'prot_t5',
    'esm2_cdr', 'esmc_cdr', 'antiberty_cdr', 'prot_t5_cdr',
    'esm2_midlayers', 'amplify', 'amplify_cdr',
    'igt5',
    'esm3', 'esm3_cdr',
    'saprot', 'saprot_cdr',
    'esm2_entropy_top20', 'esm2_per_cdr', 'esm2_per_region',
    'esm2_layer24', 'esm2_early',
    'esm2_concat', 'esm2_cdr3',
    'abroberta', 'abroberta_cdr',
    'prosst',
    # Fine-tuning reps (LoRA; need torch+transformers+peft+GPU — graceful-skip
    # otherwise). Runnable path is make_antibody_ft_factory; static stubs raise.
    'esm2_ft', 'ablang2_ft',
}

# Structural reps (require ImmuneBuilder + biopython, CPU-heavy)
ANTIBODY_STRUCTURAL_REPS = {'structural'}

# Fast reps (no dependencies beyond numpy/biopython)
ANTIBODY_FAST_REPS = {'onehot', 'blosum', 'aac', 'paratope'}

# ── Forward-compatibility candidates (c13) ──────────────────────────────────
# Registered here, before the dedup loop below, so they get the same pair-level
# dedup wrapper every other expensive rep gets.
#
# 'igbert' and 'mint' here REPLACE embed_igbert (line ~443) and embed_mint
# (line ~921) above, which are the two reps recorded dead at
# tests/experiments/complexity/complexity_helpers.py:338 and :395. Measured on
# the real weights 2026-09-10: the old igbert fed un-spaced sequences to a
# whitespace tokenizer whose vocabulary is 30 single characters, so every
# antibody tokenised to a single [UNK] and every row came back byte-identical.
# The old mint called model.get_embedding(seq), a method MINTWrapper does not
# have, so every row was zero-filled. The old functions are left in place and
# untouched; only the registry name points at the new ones.
from kirby.representations.forward_compat_antibody import (
    embed_ism as _fc_embed_ism,
    embed_igbert as _fc_embed_igbert,
    embed_mint as _fc_embed_mint,
    embed_abcdr_esmc as _fc_embed_abcdr_esmc,
    embed_antifold as _fc_embed_antifold,
    embed_abmpnn as _fc_embed_abmpnn,
    embed_p_iggen as _fc_embed_p_iggen,
    embed_antiberta2 as _fc_embed_antiberta2,
    embed_currab as _fc_embed_currab,
)

ANTIBODY_REPS.update({
    'ism': _fc_embed_ism,                  # 2560D (1280 x 2)
    'igbert': _fc_embed_igbert,            # 1024D (paired, one pass)
    'mint': _fc_embed_mint,                # 2560D (1280 x 2, sep_chains)
    'abcdr_esmc': _fc_embed_abcdr_esmc,    # 1152D (paired, one pass)
    'antifold': _fc_embed_antifold,        #   40D (20 log-probs x 2 chains)
    'abmpnn': _fc_embed_abmpnn,            # STUB - raises NotImplementedError
    'p_iggen': _fc_embed_p_iggen,          #  768D (paired, one pass)
    'antiberta2': _fc_embed_antiberta2,    # 2048D (1024 x 2)
    'currab': _fc_embed_currab,            # 1280D (paired, one pass)
})

ANTIBODY_LM_REPS.update({
    'ism', 'igbert', 'mint', 'abcdr_esmc', 'p_iggen', 'antiberta2', 'currab',
})

# Need a built structure per antibody (ImmuneBuilder), like 'structural'
ANTIBODY_STRUCTURAL_REPS.update({'antifold', 'abmpnn'})


# Apply pair-level dedup to expensive reps (LM + structural).
# Fast reps (onehot, blosum, aac, paratope) skip — too cheap to benefit.
for _name in list(ANTIBODY_REPS):
    if _name not in ANTIBODY_FAST_REPS:
        ANTIBODY_REPS[_name] = _dedup_embed(ANTIBODY_REPS[_name])
