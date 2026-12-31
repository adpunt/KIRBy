"""V8 on the 36 UEA positions. Archive inputs use passband order ugrizy."""
import hashlib

import numpy as np

from . import view_embeddings


BANDS = "ugrizy"
_STEPS = 36
_LENGTH = 512
_SOURCE = "PAPER2_DATASETS/feature_reports/lsst.md#v8-learned-tokens-d"
_MANTIS = "322b0644c9fbf7d58a3248585c7226a8d35120a5"
_MANTIS_SOURCE = f"https://github.com/vfeofanov/mantis/blob/{_MANTIS}/README.md"
_AEON = "https://github.com/aeon-toolkit/aeon/blob/v1.3.0/aeon/transformations/collection/convolution_based"


def candidates():
    """The proposed comparisons include the extraction and alignment settings."""
    def patches(family, width, length, revision, interpolation, padding, alignment, layer=-1):
        repo, weights, digest = view_embeddings._CHECKPOINTS[family]
        settings = dict(family=family, repo=repo, revision=weights, sha256=digest,
                        filename="model.safetensors", source_revision=revision,
                        layer=layer, input_length=_LENGTH, interpolation=interpolation,
                        left_padding=padding, patch_size=length, token_width=width,
                        alignment=alignment, channels="independent", pca_components=8,
                        pca_fit="training_aligned_valid_positions_per_band",
                        output_dims=6 * (8 + int(bool(padding))))
        entry = dict(name=family + "_grid", kind="grid", settings=settings,
                     source=_SOURCE, learned_grid=True)
        if family in ("mantis", "moment"):
            entry["archive_only"] = True
        else:
            entry["source"] = _MANTIS_SOURCE
            settings.update(class_token_index=32 if family == "mantisv2" else 0,
                            convolution_size=41 if family == "mantisv2" else 17,
                            check_output="combined")
        return entry

    def kernels(family, radii, **options):
        settings = dict(family=family, n_kernels=10000, radii=radii,
                        alignment="centre", padding="aeon_native", selection="all",
                        output_dims=(10000 if family == "rocket" else 9996) + len(radii),
                        **options)
        return dict(name=family + "_grid", kind="grid", settings=settings,
                    source=f"{_AEON}/_{family}.py", learned_grid=True)

    return [
        patches("mantis", 256, 16, _MANTIS, "linear_endpoints", 0, "overlap"),
        patches("moment", 1024, 8, "38f7310ad594100747ca2a8357e9c7ca7d323e0e",
                "none", 476, "repeat_complete_patches"),
        kernels("rocket", [3, 4, 5, 6, 8, 9, 10, 12, 15, 16], normalise=True),
        kernels("minirocket", [4, 8, 12, 16], max_dilations_per_kernel=32),
        patches("mantisplus", 256, 16, _MANTIS, "linear_centres", 0, "overlap", layer=1),
        patches("mantisv2", 256, 16, _MANTIS, "linear_centres", 0, "overlap", layer=2),
    ]


def estimated_width(view):
    """Number of features per position, including the distinct validity masks."""
    return view["settings"]["output_dims"]


def mantis_alignment():
    """Overlap of 36 equal archive intervals and 32 equal token intervals."""
    left = 32 * np.arange(_STEPS)[:, None]
    patch = _STEPS * np.arange(32)[None, :]
    overlap = np.minimum(left + 32, patch + _STEPS) - np.maximum(left, patch)
    return np.maximum(overlap, 0) / 32.


def _mantis_support(cfg):
    """Direct input ranges before band-wide scaling or attention, end exclusive."""
    start = 16 * np.arange(32)
    radius = cfg.get("convolution_size", 17) // 2
    # The forward difference reads one more position on the right.
    lo = np.maximum(0, start - radius)
    hi = np.minimum(511, start + 15 + radius + 1)
    if cfg["interpolation"] == "linear_centres":
        # (index + 1/2) * 36 / 512 - 1/2, clamped to endpoints.
        left = np.maximum(0, (72 * lo - 476) // 1024)
        right = np.minimum(35, (72 * hi - 476 + 1023) // 1024)
    else:
        left, right = 35 * lo // 511, (35 * hi + 510) // 511
    return dict(resized=np.stack([lo, hi + 1], 1).tolist(),
                archive=np.stack([left, right + 1], 1).tolist())


def moment_alignment():
    """Patch IDs among 64 input patches. A partial patch has no valid output."""
    position = np.arange(_STEPS) + (_LENGTH - _STEPS)
    patch = position // 8
    return np.where(8 * patch >= _LENGTH - _STEPS, patch, -1)


def _load_mantis(cfg, device):
    if cfg["family"] == "mantis":
        from .model_predict import load_mantis_v1

        return load_mantis_v1(dict(cfg, checkpoint=cfg["repo"]), device)
    from mantis.architecture import MantisV1, MantisV2

    cls = MantisV2 if cfg["family"] == "mantisv2" else MantisV1
    network = cls(device=device, return_transf_layer=cfg["layer"], output_token=cfg["check_output"])
    return network.from_pretrained(str(view_embeddings._source(cfg)), strict=True)


def _mantis(cfg, device):
    net = _load_mantis(cfg, device).to(device).eval()
    v2 = cfg["family"] == "mantisv2"
    expected = (32, cfg["layer"], cfg.get("check_output", "cls_token"))
    if (net.num_patches, net.return_transf_layer, net.output_token) != expected:
        raise ValueError("Unexpected Mantis patch count, layer or output")
    if any(conv.conv.kernel_size != (cfg.get("convolution_size", 17),)
           for conv in net.tokgen_unit.convs):
        raise ValueError("Unexpected Mantis convolution width")

    def encode(values):
        # Capture the requested layer before the public token reduction.
        outputs = []
        handle = net.transf_unit.transformer.register_forward_hook(
            lambda module, inputs, out: outputs.append(out))
        try:
            public = net(values)
        finally:
            handle.remove()
        tokens, = outputs
        shape = (len(values), 1, 33, 256) if v2 else (len(values), 33, 256)
        if tokens.shape != shape:
            raise ValueError(f"Expected Mantis transformer output of shape {shape}")
        if v2:
            tokens = tokens[:, 0]
        cls = tokens[:, cfg.get("class_token_index", 0)]
        patches = tokens[:, :-1] if v2 else tokens[:, 1:]
        if not cls.equal(public[:, :256]):
            raise ValueError("Mantis classification token disagrees with public output")
        if net.output_token == "combined" and not patches.mean(1).equal(public[:, 256:]):
            raise ValueError("Mantis patch mean disagrees with public output")
        return patches

    return encode


def _moment(cfg, device):
    import torch
    from momentfm import MOMENTPipeline
    from momentfm.utils.masking import Masking

    root = view_embeddings._source(cfg)
    net = MOMENTPipeline.from_pretrained(str(root), model_kwargs={"task_name": "embedding"})
    net.init()
    net.to(device).eval()
    if net.patch_len != 8 or net.config.d_model != 1024:
        raise ValueError("Unexpected MOMENT-1-large patch size or width")
    observed = torch.arange(_LENGTH, device=device) >= cfg["left_padding"]
    valid = Masking.convert_seq_to_patch_view(observed[None], net.patch_len)[0].bool()
    if not valid.equal(torch.arange(64, device=device) >= 60):
        raise ValueError("MOMENT did not mask the incomplete leading patch")

    def encode(values):
        # RevIN uses all 36 real values. Attention can use only the last four
        # complete patches. Unused query outputs must never enter PCA.
        x = torch.nn.functional.pad(values, (cfg["left_padding"], 0))
        mask = observed.long().expand(len(values), -1)
        out = net.embed(x_enc=x, input_mask=mask, reduction="none").embeddings
        if out.shape != (len(values), 1, 64, 1024):
            raise ValueError("Expected 64 MOMENT patch tokens per band")
        return out[:, 0, valid, :]

    return encode


def _tokens(x, cfg, encode, device):
    import torch

    count = 4 if cfg["family"] == "moment" else 32
    result = np.empty((len(x), 6, count, cfg["token_width"]), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(x), 4):
            part = x[start:start + 4]
            values = torch.as_tensor(view_embeddings._resize(part, cfg), device=device)
            output = encode(values).detach().cpu().float().numpy()
            if output.shape != (6 * len(part), count, cfg["token_width"]):
                raise ValueError(f"Unexpected {cfg['family']} output shape {output.shape}")
            result[start:start + len(part)] = output.reshape(len(part), 6, count, -1)
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite {cfg['family']} patch tokens")
    return result


def mantis_tokens(X, device, *, name="mantis_grid"):
    """Return unprojected layer states [curve, band, patch, feature]."""
    cfg = next(v["settings"] for v in candidates() if v["name"] == name)
    if not cfg["family"].startswith("mantis"):
        raise ValueError("Expected a Mantis grid")
    return _tokens(X, cfg, _mantis(cfg, device), device)


def _project(cfg, train, test):
    from sklearn.decomposition import PCA

    family, k = cfg["family"], cfg["pca_components"]
    mantis = family.startswith("mantis")
    if mantis:
        weights = mantis_alignment()
        alignment = dict(weights=weights.tolist(), valid_positions=list(range(_STEPS)),
                         direct_support=_mantis_support(cfg), context=[0, _STEPS])
    else:
        patch = moment_alignment()
        valid = patch >= 0
        alignment = dict(patch_ids=patch.tolist(), valid_positions=np.flatnonzero(valid).tolist(),
                         attention=[4, _STEPS], normalisation=[0, _STEPS])
    names = [f"{band}.{family}_pc{j+1}" for band in BANDS for j in range(k)]
    if not mantis:
        names.extend(f"{band}.moment_valid" for band in BANDS)
    a, b = (np.zeros((len(data), _STEPS, len(names)), dtype=np.float32)
            for data in (train, test))
    params = {}
    for c, band in enumerate(BANDS):
        def design(data):
            tokens = data[:, c].astype(np.float64)
            # Every complete MOMENT patch represents exactly eight positions.
            # Using each once gives the same PCA directions as repeating eight times.
            aligned = weights @ tokens if mantis else tokens
            return aligned.reshape(-1, cfg["token_width"])

        training = design(train)
        if len(training) <= k:
            raise ValueError(f"{family} PCA requires more than {k} training token vectors per band")
        pca = PCA(n_components=k, svd_solver="full").fit(training)
        params[band] = dict(mean=pca.mean_.tolist(), components=pca.components_.tolist(),
                            training_vectors=len(training), variance=pca.explained_variance_.tolist())
        for values, matrix in ((training, a), (design(test), b)):
            projected = pca.transform(values).reshape(len(matrix), -1, k)
            features = slice(c*k, (c+1)*k)
            if mantis:
                matrix[:, :, features] = projected
            else:
                matrix[:, valid, features] = projected[:, patch[valid] - 60]
                matrix[:, :, 6*k+c] = valid
    return a, b, names, dict(pca=params, alignment=alignment,
                             checkpoint_sha256=cfg["sha256"], revision=cfg["revision"])


def _rocket_values(data, params, output):
    """Record each centre before aeon's maximum and positive proportion."""
    weights, lengths, biases, dilations, paddings, counts, channels = params
    for sample in range(len(data)):
        offset, start = 0, 0
        for j in range(len(lengths)):
            length, step, count = lengths[j], dilations[j], counts[j]
            radius = (length // 2) * step
            trim = radius - paddings[j]
            for centre in range(trim, _STEPS - trim):
                value = biases[j]
                for tap in range(length):
                    position = centre - radius + tap * step
                    if 0 <= position < _STEPS:
                        for i in range(count):
                            weight = weights[offset + i * length + tap]
                            value += weight * data[sample, channels[start + i], position]
                output[sample, centre, j] = value
            offset += length * count
            start += count


def _mini_values(data, params, indices, output):
    """Float32 addition order follows aeon's multivariate MiniRocket transform."""
    counts, channels, dilations, repeats, biases = params
    feature, channel, pair = 0, 0, 0
    for h, (d, repeat) in enumerate(zip(dilations, repeats)):
        radius = 4 * d
        padded = np.pad(data, ((0, 0), (0, 0), (radius, radius)))
        taps = [padded[:, :, i*d:i*d + _STEPS] for i in range(9)]
        alpha = -data
        for i in (0, 1, 2, 3, 5, 6, 7, 8):
            alpha -= taps[i]
        gamma = [3 * tap for tap in taps]
        for kernel, high in enumerate(indices):
            end = channel + counts[pair]
            active = channels[channel:end]
            value = alpha[:, active]
            for i in high:
                value += gamma[i][:, active]
            response = value.sum(axis=1)
            trim = radius if (h + kernel) % 2 else 0
            valid = slice(trim, _STEPS - trim)
            block = slice(feature, feature + repeat)
            output[:, valid, block] = response[:, valid, None] - biases[block]
            feature, channel, pair = feature + repeat, end, pair + 1


def _geometry(family, model):
    """Yield one radius and the number of unavailable centres per end."""
    if family == "rocket":
        _, lengths, _, steps, pads, *_ = model.kernels
        for length, step, pad in zip(lengths, steps, pads):
            radius = int(length // 2 * step)
            yield radius, radius - int(pad)
    else:
        _, _, steps, repeats, _ = model.parameters
        for h, (step, repeat) in enumerate(zip(steps, repeats)):
            radius = int(4 * step)
            for j in range(len(model._indices)):
                for _ in range(repeat):
                    yield radius, radius if (h+j) % 2 else 0


def _convolutions(cfg, x, z, seed):
    from aeon.transformations.collection import Normalizer
    from aeon.transformations.collection.convolution_based import MiniRocket, Rocket

    family, radii = cfg["family"], cfg["radii"]
    train, test = (np.ascontiguousarray(data.transpose(0, 2, 1), dtype=np.float64)
                   for data in (x, z))
    common = dict(n_kernels=cfg["n_kernels"], random_state=int(seed), n_jobs=1)
    if family == "rocket":
        from numba import njit
        model = Rocket(normalise=cfg["normalise"], **common).fit(train)
        params = model.kernels
        calculate = njit(fastmath=True, cache=True)(_rocket_values)
    else:
        model = MiniRocket(max_dilations_per_kernel=cfg["max_dilations_per_kernel"],
                           **common).fit(train)
        params = model.parameters

    geometry = list(_geometry(family, model))
    if any(r not in radii or t not in (0, r) for r, t in geometry):
        raise ValueError(f"Unexpected {family} dilation or padding")
    names = [f"{family}{i}.radius{r}.trim{t}" for i, (r, t) in enumerate(geometry)]
    names.extend(f"radius{r}_valid" for r in radii)

    def activations(data):
        out = np.zeros((len(data), _STEPS, len(names)), dtype=np.float32)
        if family == "rocket":
            normalised = Normalizer().fit_transform(data) if cfg["normalise"] else data
            calculate(normalised, params, out)
        else:
            _mini_values(data.astype(np.float32), params, model._indices, out)
        for i, radius in enumerate(radii):
            out[:, radius:_STEPS-radius, len(geometry)+i] = 1
        return out

    digest = hashlib.sha256()
    for array in params:
        digest.update(array.tobytes())
    info = dict(parameters_sha256=digest.hexdigest(), activations=len(geometry),
                mask_rule="trim0 valid everywhere, trimR uses radiusR_valid",
                trimmed_per_end=[t for _, t in geometry])
    return activations(train), activations(test), names, info


def transform(view, x, y, z, seed, device):
    """No labels enter these features. Fit the projection or kernels on x only."""
    cfg = view["settings"]
    if cfg["family"].startswith("mantis") or cfg["family"] == "moment":
        encoder = (_moment if cfg["family"] == "moment" else _mantis)(cfg, device)
        train = _tokens(x, cfg, encoder, device)
        test = _tokens(z, cfg, encoder, device)
        result = _project(cfg, train, test)
    else:
        result = _convolutions(cfg, x, z, seed)
    a, b, names, info = result
    info["channels"] = list(BANDS)
    if cfg["family"].startswith("mantis"):
        radius = cfg.get("convolution_size", 17) // 2
        info["padding"] = f"difference_right_1_convolution_both_{radius}"
    else:
        info["padding"] = ("left_476_incomplete_patch_masked" if cfg["family"] == "moment"
                           else "aeon_native_per_kernel")
    if len(names) != estimated_width(view):
        raise ValueError(f"Unexpected number of features for {view['name']}")
    missing = {}
    if cfg["family"] == "moment":
        missing = {name: 4 for name in names[:6 * cfg["pca_components"]]}
    elif "trimmed_per_end" in info:
        missing = {name: 2 * trim for name, trim in zip(names, info["trimmed_per_end"]) if trim}
    info["undefined"] = {}
    for split, values in (("train", a), ("heldout", b)):
        for start in range(0, len(values), 32):
            if not np.isfinite(values[start:start+32]).all():
                raise ValueError(f"Nonfinite values for {view['name']}")
        info["undefined"][split] = {view["name"] + "__" + key: n * len(values)
                                    for key, n in missing.items()}
    return result
