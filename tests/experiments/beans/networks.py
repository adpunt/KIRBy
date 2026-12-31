"""Train one explicitly configured classifier. No selection or validation-based stopping."""
from copy import deepcopy
from pathlib import Path
import os
import time

import numpy as np

from . import catalog, data
from .catalog import require, positive

VECTOR = {"linear", "prototype", "avex_mlp"}
FUSION = {"band_mean", "band_gate", "band_attention", "experts", "hybrid_fusion"}
IMAGE = {"resnet18", "resnet50", "resnet152"}
WAVE = {"aves_tune", "biolingual_tune", "clap_tune"}
FIXED = IMAGE | WAVE | {"vggish", "vggish_s"}
LOCAL = {"patch_attention", "layer_linear", "layer_attention", "spatial_prototype"}
ORDERED = {"time_mean", "time_weight", "avex_lstm", "avex_transformer", "avex_attention",
           "gru_last_observed", "lstm_last_observed", "tcn", "cnn", "cross_attention"}
HEADS = {"band_attention", "patch_attention", "layer_attention", "avex_transformer",
         "avex_attention", "cross_attention"}


def validate_model(model, view, paired):
    name, s, req = model["name"], model["settings"], view["request"]
    require(model["family"] == "audio" and name in VECTOR | FUSION | FIXED | LOCAL | ORDERED,
            "Unknown audio classifier")
    keys = {"epochs", "batch", "lr", "optimizer"}
    require(positive(s["epochs"]) and positive(s["batch"]) and type(s["lr"]) in (float, int)
            and np.isfinite(s["lr"]) and s["lr"] > 0 and s["optimizer"] in ("adam", "adamw"),
            "Specify audio classifier training settings")
    if "weight_decay" in s:
        keys.add("weight_decay")
        require(type(s["weight_decay"]) in (float, int) and np.isfinite(s["weight_decay"])
                and s["weight_decay"] >= 0, "Specify a nonnegative weight decay")
    require(view["kind"] == ("vector" if name in VECTOR | FUSION else "sequence"),
            "Check sequence versus call vector")
    require(not paired or name in VECTOR | (ORDERED - {"cross_attention"}),
            "Fixed feature geometry cannot receive an arbitrary addition")
    if name in HEADS:
        keys.add("heads")
        require(positive(s["heads"]), "Positive head count required")
    if name in {"prototype", "spatial_prototype"}:
        keys.update(("prototypes", "temperature"))
        require(positive(s["prototypes"]) and s["temperature"] > 0, "Specify prototype count and temperature")
    if name in ("avex_lstm", "gru_last_observed", "lstm_last_observed", "tcn", "cnn",
                "cross_attention", "hybrid_fusion", "avex_attention", "avex_transformer"):
        keys.add("hidden")
        require(positive(s["hidden"]), "Positive hidden width required")
    if name == "avex_mlp":
        keys.add("widths")
        require(isinstance(s["widths"], list) and s["widths"] and all(map(positive, s["widths"])),
                "Specify the hidden widths")
    if name in ("avex_transformer", "band_attention", "avex_attention", "layer_attention"):
        keys.update(("layers", "dropout"))
        require(positive(s["layers"]) and 0 <= s["dropout"] < 1, "Specify attention layers and dropout")
    if name in ("band_gate", "experts", "hybrid_fusion"):
        keys.add("temperature")
        require(s["temperature"] > 0, "Positive gating temperature required")
    if name in FUSION | LOCAL:
        source = req["settings"]
        require(req["name"] == ("band_embeddings" if name in FUSION else "frames"),
                "Classifier needs the original interval or layer outputs")
        if name in FUSION:
            require(len(source["layers"]) == 1, "Use a single layer with 16 ordered embeddings")
        attention_width = source["channels"]
        if source["extraction"] == "blocks":
            from .esp import block_sizes
            require(name.startswith("layer_"), "EfficientNet blocks have heterogeneous widths")
            attention_width = max(block_sizes(source["layers"])[0])
        if name.startswith("layer_"):
            require(len(source["layers"]) > 1, "Supply separate, aligned layers")
        if name == "spatial_prototype":
            require(source["extraction"] == "spatial" and source["regions"] > 1,
                    "The spatial classifier needs time and frequency positions")
        if name in HEADS:
            require(attention_width % s["heads"] == 0, "Channels must divide evenly among attention heads")
    elif name in HEADS:
        require(s["hidden"] % s["heads"] == 0, "Hidden width must divide evenly among heads")
    if name in ("cross_attention", "hybrid_fusion"):
        keys.add("second_view")
        other = catalog.describe(s["second_view"])
        require(other["extent"] == req["extent"], "Both sequences need the same original call coverage")
        if name == "hybrid_fusion":
            keys.add("scores")
            require(s["scores"] in ("observed", "constant") and s["second_view"]["name"] == "band_scores",
                    "Specify measured or constant entropy and flux")
        else:
            require(other["kind"] == "sequence" and other["clock"] != view["clock"],
                    "Cross-attention needs two different clocks")
    if name in IMAGE:
        keys.add("initialization")
        require(req["name"] == "mel" and not req["settings"] and req["extent"] == "5s"
                and s["initialization"] in ("scratch", "imagenet"), "Use the complete published mel input")
        keys.add("scaling")
        require(s["scaling"] in ("published_batch", "training_max"), "Specify image scaling")
    if name in ("vggish", "vggish_s"):
        require(req["name"] == "frontend" and req["settings"]["encoder"] == "vggish"
                and req["settings"]["mode"] == "ordinary" and req["settings"]["alignment"] == "source"
                and req["settings"]["steps"] % 96 == 0, "Use complete 96-frame VGGish examples")
    if name in WAVE:
        require(req["name"] == "wave" and not req["settings"], "Fine-tuning needs the original waveform")
    if name in ("biolingual_tune", "clap_tune", "vggish_s"):
        keys.add("sha256")
        require(len(s["sha256"]) == 64, "Pin the audio checkpoint")
    require(set(s) == keys, f"Check {name} settings. Expected {sorted(keys)}")


def vggish():
    """TorchVGGish embedding before PCA. Same order as the public 10086976 weights."""
    from torch import nn

    class VGGish(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            dim = 1
            for block in ((64,), (128,), (256, 256), (512, 512)):
                for c in block:
                    layers.extend((nn.Conv2d(dim, c, 3, padding=1), nn.ReLU(inplace=True)))
                    dim = c
                layers.append(nn.MaxPool2d(2, 2))
            self.features = nn.Sequential(*layers)
            self.embeddings = nn.Sequential(nn.Linear(512*6*4, 4096), nn.ReLU(True),
                                            nn.Linear(4096, 4096), nn.ReLU(True),
                                            nn.Linear(4096, 128), nn.ReLU(True))

        def forward(self, x):
            z = self.features(x).permute(0, 2, 3, 1)
            return self.embeddings(z.reshape(len(x), -1))

    return VGGish()


def _fuser(name, d, s):
    import multiband_audio as mb
    if name == "band_mean":
        return mb.MeanPoolFusion()
    if name == "band_gate":
        return mb.GatedPoolFusion(embed_dim=d, temperature=s["temperature"])
    if name == "band_attention":
        return mb.SelfAttentionFusion(embed_dim=d, max_bands=16, num_heads=s["heads"],
                                      num_layers=s["layers"], dropout=s["dropout"])
    if name == "experts":
        return mb.MoEFusion(embed_dim=d, num_classes=10, num_bands=16, temperature=s["temperature"])
    return mb.HybridFusion(embed_dim=d, hidden_dim=s["hidden"], temperature=s["temperature"])


def _fixed(name, s):
    import torch
    from torch import nn
    from . import encoders
    if name in IMAGE:
        import torchvision.models as vision
        encoder = vision.get_model(name, weights=None)
        if s["initialization"] == "imagenet":
            filename = Path(vision.get_model_weights(name).DEFAULT.url).name
            path = Path(os.environ["KIRBY_BEANS_MODELS"]) / filename
            if not path.is_file():
                path = Path(torch.hub.get_dir()) / "checkpoints" / filename
            if not path.is_file():
                raise FileNotFoundError(f"Install the separate ImageNet weights at {path}")
            require(data.checksum(path).startswith(path.stem.split("-")[-1]), "ImageNet checkpoint changed")
            encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return nn.Sequential(encoder, nn.Linear(1000, 10))
    if name == "vggish":
        return deepcopy(encoders.local_model("vggish")).requires_grad_(True)
    if name == "vggish_s":
        net = vggish()
        path = encoders._file("vggish_s.pt", s["sha256"])
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return net
    if name == "aves_tune":
        net = deepcopy(encoders.local_model("aves_bio")).requires_grad_(True)
        net.feature_extractor.requires_grad_(False)
        return net
    from .exports import huggingface
    source = "biolingual" if name == "biolingual_tune" else "clap_laion"
    _, frozen = huggingface(source, s["sha256"])
    return deepcopy(frozen).requires_grad_(True)


def vggish_examples(x, valid):
    """Restore the source log-mel value for silence after KIRBy zeros padding."""
    require(x.shape[1] % 96 == 0 and x.shape[-1] == 64, "Incomplete VGGish example")
    padded = x.masked_fill(~valid[..., None], float(np.log(.01)))
    return padded.reshape(-1, 1, 96, 64), valid.reshape(len(x), -1, 96).any(-1)


def build(model, view, width, other_width=None):
    """A bat classifier, with the mask independent of the values being predicted."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    name, s, req = model["name"], model["settings"], view["request"]
    h = s.get("hidden")
    geo = req["settings"]

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            d = width
            if name in FIXED:
                self.encoder = _fixed(name, s)
                d = 128 if name.startswith("vggish") else 768 if name == "aves_tune" else 512
                if name in IMAGE:
                    self.register_buffer("train_max", torch.ones(()))
                    return
            if name == "avex_mlp":
                layers = []
                for size in s["widths"]:
                    layers.extend((nn.Linear(d, size), nn.ReLU()))
                    d = size
                self.mlp = nn.Sequential(*layers)
            elif name in FUSION:
                d = width//16
                self.fuser = _fuser(name, d, s)
                if name == "experts":
                    return
            elif name in LOCAL:
                d = geo["channels"]
                if name.startswith("layer_"):
                    self.mix = nn.Parameter(torch.zeros(len(geo["layers"])))
                    if geo["extraction"] == "blocks":
                        from .esp import block_sizes
                        self.widths = block_sizes(geo["layers"])[0]
                        d = max(self.widths)
                        self.adapters = nn.ModuleList(nn.Linear(w, d) for w in self.widths)
            elif name in ("avex_lstm", "gru_last_observed", "lstm_last_observed"):
                self.rnn = (nn.GRU if name.startswith("gru") else nn.LSTM)(d, h, batch_first=True)
                d = h
            elif name in ("cnn", "tcn"):
                self.convs = nn.ModuleList([nn.Conv1d(d, h, 3), nn.Conv1d(h, h, 3,
                                                dilation=2 if name == "tcn" else 1)])
                d = h
            elif name == "time_weight":
                self.weights = nn.Linear(d, 1)
            elif name in ("avex_attention", "avex_transformer", "cross_attention"):
                self.project = nn.Linear(d, h)
                d = h
                if name == "cross_attention":
                    self.other = nn.Linear(other_width, h)
                if name == "avex_transformer":
                    self.transformer = nn.TransformerEncoder(
                        nn.TransformerEncoderLayer(d, s["heads"], 2*d, s["dropout"], batch_first=True),
                        s["layers"], enable_nested_tensor=False)
            if name in ("avex_attention", "layer_attention"):
                self.attention_layers = nn.ModuleList(
                    nn.MultiheadAttention(d, s["heads"], dropout=s["dropout"], batch_first=True)
                    for _ in range(s["layers"]))
                self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(s["layers"]))
                self.dropout = nn.Dropout(s["dropout"])
            elif name in HEADS - {"avex_transformer", "band_attention"}:
                if name in LOCAL:
                    self.query = nn.Parameter(torch.randn(1, 1, d)*.02)
                    self.keys = nn.Linear(d, d, bias=False)
                    self.values = nn.Linear(d, d, bias=False)
                else:
                    self.attention = nn.MultiheadAttention(d, s["heads"], batch_first=True)
            if name in ("prototype", "spatial_prototype"):
                self.prototypes = nn.Parameter(torch.randn(10, s["prototypes"], d))
            else:
                self.output = nn.Linear(d, 10)

        @staticmethod
        def average(x, valid):
            return x.masked_fill(~valid[..., None], 0).sum(1)/valid.sum(1, keepdim=True).clamp(min=1)

        def forward(self, x, valid=None, second=None, other_mask=None, allowed=None):
            if name in IMAGE:
                scale = x.amax() if s["scaling"] == "published_batch" else self.train_max
                return self.encoder((x.transpose(1, 2) / scale.clamp(min=1e-12))[:, None].repeat(1, 3, 1, 1))
            if name.startswith("vggish"):
                examples, included = vggish_examples(x, valid)
                z = self.encoder(examples).view(len(x), -1, 128)
                # The published classifier averages all five fixed examples.
                return self.output(z.mean(1) if req["extent"] == "5s" else self.average(z, included))
            if name == "aves_tune":
                # The first convolution uses group normalisation over time. A
                # neighbour's longer waveform must not change a shorter one.
                means = [self.encoder(sound[keep, 0][None])[0].mean(1) for sound, keep in zip(x, valid)]
                return self.output(torch.cat(means))
            if name in ("biolingual_tune", "clap_tune"):
                return self.output(self.encoder(input_features=x, is_longer=valid).audio_embeds)
            if name in FUSION:
                hand = None
                if name == "hybrid_fusion":
                    hand = second.reshape(len(x), 16, 2)
                    if s["scores"] == "constant":
                        hand = torch.zeros_like(hand)
                vector = self.fuser(x.reshape(len(x), 16, -1), hand)
                return vector if name == "experts" else self.output(vector)
            if name == "avex_mlp":
                x = self.mlp(x)
            if name == "prototype":
                x, valid = x[:, None], torch.ones((len(x), 1), dtype=torch.bool, device=x.device)
            if name in LOCAL and geo["extraction"] == "blocks":
                # Each projection and each relative layer weight is fitted on training calls.
                parts = x.split(self.widths, dim=-1)
                x = sum(w*layer(z) for w, layer, z in zip(self.mix.softmax(0), self.adapters, parts))
            elif name in LOCAL:
                b, t = x.shape[:2]
                layers, regions, channels = len(geo["layers"]), geo["regions"], geo["channels"]
                z = x.reshape(b, t, layers, regions, channels)
                if name.startswith("layer_"):
                    z = torch.einsum("btlrd,l->btrd", z, self.mix.softmax(0))
                x = z.reshape(b, -1, channels)
                valid = valid.repeat_interleave(x.shape[1]//t, dim=1)
            if name in ("prototype", "spatial_prototype"):
                sim = torch.einsum("btd,ckd->btck", F.normalize(x, dim=-1),
                                   F.normalize(self.prototypes, dim=-1))
                return sim.masked_fill(~valid[..., None, None], -torch.inf).amax((1, 3))/s["temperature"]
            if name in ("avex_attention", "layer_attention"):
                if name == "avex_attention":
                    x = self.project(x)
                for attention, norm in zip(self.attention_layers, self.norms):
                    value = attention(x, x, x, key_padding_mask=~valid, need_weights=False)[0]
                    x = self.dropout(norm(x+value))
                x = self.dropout(self.average(x, valid))
            elif name == "patch_attention":
                # BioFoundation uses learned queries and separate bias-free key and value maps.
                def heads(z):
                    return z.reshape(len(z), z.shape[1], s["heads"], -1).transpose(1, 2)
                x = F.scaled_dot_product_attention(heads(self.query.expand(len(x), -1, -1)),
                        heads(self.keys(x)), heads(self.values(x)), attn_mask=valid[:, None, None])
                x = x.transpose(1, 2).reshape(len(x), -1)
            elif name in ("avex_lstm", "lstm_last_observed", "gru_last_observed"):
                out, _ = self.rnn(x)
                if name == "avex_lstm":
                    x = self.average(out, valid)
                else:
                    last = (valid*torch.arange(x.shape[1], device=x.device)).amax(1)
                    x = out[torch.arange(len(x), device=x.device), last]
            elif name in ("cnn", "tcn"):
                z = x.transpose(1, 2)
                for conv in self.convs:
                    size = conv.dilation[0]
                    pad = (2*size, 0) if name == "tcn" else (size, size)
                    z = F.relu(conv(F.pad(z, pad))).masked_fill(~valid[:, None], 0)
                x = self.average(z.transpose(1, 2), valid)
            elif name == "time_weight":
                weights = self.weights(x).squeeze(-1).masked_fill(~valid, -torch.inf).softmax(1)
                x = torch.einsum("bt,btd->bd", weights, x)
            elif name in ("time_mean", "layer_linear"):
                x = self.average(x, valid)
            elif name == "avex_transformer":
                x = self.average(self.transformer(self.project(x), src_key_padding_mask=~valid), valid)
            elif name == "cross_attention":
                query = self.project(x)
                context = self.other(second)
                allowed = allowed[None] & other_mask[:, None]
                valid = valid & allowed.any(2)
                # A padded query must have a finite placeholder before the masked mean.
                allowed[:, :, 0] |= ~valid
                z = self.attention(query, context, context,
                    attn_mask=(~allowed).repeat_interleave(s["heads"], dim=0), need_weights=False)[0]
                x = self.average(z, valid)
            return self.output(x)

    return Head()


def overlap(first, second):
    """Time support is measured in the original 250 kHz samples."""
    def edges(batch):
        samples = batch.details.get("support_samples")
        if samples is None:
            samples = {"10ms": 2500, "1ms": 250, "native": 1}[batch.details["clock"]]
        t = batch.positions
        return t-samples/2, t+samples/2
    a, b = edges(first)
    x, z = edges(second)
    return (a[:, None] < z) & (b[:, None] > x)


def _tensor(values, device):
    import torch
    if values is None:
        return None
    return torch.as_tensor(np.ascontiguousarray(values), device=device)


def _train(net, forward, y, s, seed, device, diagnostic):
    import torch

    rng = np.random.default_rng(seed)
    optimizer = (torch.optim.Adam if s["optimizer"] == "adam" else torch.optim.AdamW)(
        [p for p in net.parameters() if p.requires_grad], lr=s["lr"],
        **({"weight_decay": s["weight_decay"]} if "weight_decay" in s else {}))
    net.train()
    for _ in range(1 if diagnostic else s["epochs"]):
        order = rng.permutation(len(y))
        for j in range(0, len(order), s["batch"]):
            ii = order[j:j+s["batch"]]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(forward(ii), _tensor(y[ii].astype(np.int64), device))
            if not torch.isfinite(loss):
                raise ValueError("Invalid BEANS training loss")
            loss.backward()
            optimizer.step()
    net.eval()


def fit(model, batch, y, seed, device, diagnostic, view, other):
    import torch
    from .audio import resample
    from .models import check_prediction

    torch.manual_seed(seed)
    name, s = model["name"], model["settings"]
    n = len(y)
    require(batch.valid is None or batch.valid.any(1).all(), "Audio classifier needs recorded sound")
    if other is not None:
        require(np.array_equal(other.ids, batch.ids), "Second BEANS input has different calls")
    start = time.monotonic()
    net = build(model, view, batch.x.shape[-1], other.x.shape[-1] if other else None).to(device)
    if name in IMAGE and s["scaling"] == "training_max":
        net.train_max.fill_(float(np.max(batch.x[:n])))
    allowed = None
    if name == "cross_attention":
        allowed = overlap(batch, other)
        for m, v in zip(batch.valid, other.valid):
            require(allowed[m][:, v].any(), "No overlap between the available sound intervals")
        allowed = _tensor(allowed, device)
    if name in ("biolingual_tune", "clap_tune"):
        from .exports import huggingface, clap_windows
        source = "biolingual" if name == "biolingual_tune" else "clap_laion"
        processor, _ = huggingface(source, s["sha256"])

    def predict(ii):
        values = batch.x[ii]
        valid = batch.valid[ii] if batch.valid is not None else None
        if name in WAVE:
            rate = 16000 if name == "aves_tune" else 48000
            samples = [resample(x[m, 0], rate) for x, m in zip(values, valid)]
            if name == "aves_tune":
                length = max(map(len, samples))
                valid = np.arange(length) < np.array(list(map(len, samples)))[:, None]
                values = np.stack([np.pad(x, (0, length-len(x))) for x in samples])[:, :, None]
            else:
                chunks, longer, counts = clap_windows(processor, samples, rate)
                logits = net(chunks.to(device), longer.to(device))
                return torch.stack([part.mean(0) for part in logits.split(counts)])
        return net(_tensor(values, device).float(), _tensor(valid, device),
                   _tensor(other.x[ii], device) if other else None,
                   _tensor(other.valid[ii], device) if other and other.valid is not None else None, allowed)

    _train(net, predict, y, s, seed, device, diagnostic)
    fitted = time.monotonic()
    with torch.inference_mode():
        outputs = [predict(np.arange(i, min(i+s["batch"], len(batch.x)))).cpu().numpy()
                   for i in range(n, len(batch.x), s["batch"])]
    logits = np.concatenate(outputs)
    require(logits.shape == (len(batch.x)-n, 10) and np.isfinite(logits).all(), "Invalid audio logits")
    order = list(range(10))
    return check_prediction(logits.argmax(1), order, len(logits)), dict(
        estimator=name, class_order=order, fit_seconds=fitted-start, predict_seconds=time.monotonic()-fitted,
        logits_shape=list(logits.shape), parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))


def expert_features(x, y, test, name, s, seed):
    """Preserve each sample's gate values. The source's saved mean cannot identify calls."""
    import torch
    torch.manual_seed(seed)
    model = _fuser("experts", x.shape[1]//16, s)
    train = _tensor(x, "cpu").reshape(len(x), 16, -1).float()
    _train(model, lambda ii: model(train[ii]), y, s, seed, "cpu", False)
    with torch.inference_mode():
        z = _tensor(test, "cpu").reshape(len(test), 16, -1).float()
        if name == "gate_weights":
            return (model.weight_net(z).squeeze(-1)/s["temperature"]).softmax(-1).numpy()
        return torch.cat([net(z[:, j]) for j, net in enumerate(model.classifiers)], dim=1).numpy()
