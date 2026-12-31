"""AudioMAE, iNatSounds and BirdSet. Keep time, frequency and summary tokens distinct."""
from functools import lru_cache

import numpy as np

from . import data
from .catalog import require

WEIGHTS = {
    "audiomae": "364ff0d03cd8b6604b101c7e1ea7d79d8a35ba8ced6d7e5da4bb2c4bd6328563",
    "audiomae_ft": "156efb7d0b26e9d50caa42bfca9e7c315c425e3b2ce13e6db2fdfa73fdb7298e",
    "convnext_bs": "23aee16191e2df1000648a2466bc2213829f5b690d885252078927f9a624d46f",
    "vit_ins": "b4bcef0fcb063199852ab3d1d3e349477af04440d4fa9ca48748edc6abdcb2bd",
}
RATES = {"audiomae": 16000, "audiomae_ft": 16000, "convnext_bs": 32000, "vit_ins": 22050}
WINDOWS = {"audiomae": 160000, "audiomae_ft": 160000, "convnext_bs": 160000, "vit_ins": 66150}


def check(name, s):
    enc = s["encoder"]
    require(enc in WEIGHTS and s["sha256"] == WEIGHTS[enc] and s["rate"] == RATES[enc],
            "Verify BioFoundation audio input and encoder weights")
    require(name in ("embedding", "frames", "summary", "frontend"), "Check BioFoundation input")
    if name == "frontend":
        require(enc == "convnext_bs" and s["hop"] == 320 and s["support"] == 1024,
                "Use the 32 kHz BirdSet mel spectrogram")
        return
    require(s["layers"] == ([4] if enc == "convnext_bs" else [12]), "Use the published final features")
    if name == "summary" or enc == "convnext_bs":
        require(name in ("summary", "embedding") and (enc != "convnext_bs" or name == "embedding")
                and s["regions"] == 1 and s["extraction"] == "summary"
                and s["hop"] == s["support"] == WINDOWS[enc], "One summary per encoder window")
        return
    regions, hop = (14, 66150/14) if enc == "vit_ins" else (8, 2560)
    require(s["regions"] == (regions if name == "frames" else 1)
            and s["hop"] == s["support"] == hop and s["extraction"] == "spatial",
            "Keep frequency patches in their original order")


def spans(count, s):
    enc = s["encoder"]
    stride = s["hop"]
    # The final AudioMAE patch of the padded 1,024-frame grid is all padding
    # after a ten-second recording. Advance by ten seconds between windows.
    per_window = int(np.ceil(WINDOWS[enc]/stride))
    chunk, local = np.divmod(np.arange(count), per_window)
    left = local*stride
    right = np.minimum(left+s["support"], WINDOWS[enc])
    times = np.column_stack([left, right]) + (chunk * WINDOWS[enc])[:, None]
    return times * (1 if s["mode"] == "slow" else data.RATE/s["rate"])


def frontend(x, enc):
    import torch
    import torchaudio as ta
    import torch.nn.functional as F

    if enc.startswith("audiomae"):
        # BioFoundation KaldiLikeMelSpec uses log mel and pads BEFORE scaling.
        x = ta.functional.preemphasis(x-x.mean(dim=-1, keepdim=True), coeff=.97)
        mel = ta.transforms.MelSpectrogram(16000, n_fft=512, win_length=400, hop_length=160,
                                          n_mels=128, f_min=20., f_max=8000.)(x)
        log = torch.log(mel+1e-6)
        z = F.pad(log, (0, 1024-log.shape[-1])).transpose(-1, -2)
        return (z+4.2677393)/(2*4.5689974)
    if enc == "vit_ins":
        # Time goes left to right. The top of the image has high frequencies.
        mel = ta.transforms.MelSpectrogram(22050, n_fft=1024, win_length=512, hop_length=128,
                                          n_mels=128, f_min=0., f_max=11025., mel_scale="slaney")(x)
        magnitude = mel.sqrt()*(2/torch.hann_window(512).sum())
        db = (20*torch.log10(magnitude.clamp_min(1e-10))).clamp(-100, 0)
        image = ((db+100)/100*255).round().flip(-2).repeat(1, 3, 1, 1)
        return (F.interpolate(image, (224, 224), mode="bilinear", align_corners=False)/255-.6569)/.1786
    if enc == "convnext_bs":
        p = ta.transforms.Spectrogram(n_fft=1024, hop_length=320, power=2.)(x)
        mel = ta.transforms.MelScale(n_mels=128, n_stft=513, sample_rate=32000)(p)
        db = 10*torch.log10(mel.clamp_min(1e-10))
        return (torch.maximum(db, db.amax(dim=(-2, -1), keepdim=True)-80)+4.268)/4.569
    raise ValueError("Missing BioFoundation preprocessor")


@lru_cache(maxsize=1)
def model(enc):
    from .encoders import _file
    from safetensors.torch import load_file
    if enc == "vit_ins":
        import torch
        from torchvision.models import vit_b_16
        state = torch.load(_file("vit_ins.pt", WEIGHTS[enc]), map_location="cpu", weights_only=True)
        # The released keys belong to torchvision. Never ignore missing backbone weights.
        net = vit_b_16(weights=None, num_classes=state["heads.head.weight"].shape[0])
        net.load_state_dict(state, strict=True)
    else:
        path = _file(enc+".safetensors", WEIGHTS[enc])
        state = load_file(str(path))
        if enc.startswith("audiomae"):
            import timm
            finetuned = enc == "audiomae_ft"
            net = timm.create_model("vit_base_patch16_224", pretrained=False, img_size=(1024, 128),
                                    in_chans=1, num_classes=527 if finetuned else 0,
                                    global_pool="avg" if finetuned else "token")
            net.load_state_dict(state, strict=True)
        else:
            from transformers import ConvNextModel, ConvNextConfig
            config = _file("refs/convnext_bs_config.json",
                           "1ab0819508054b6e05850a080c2116181da21d255a5aed69f3e3e545f84c5d2f")
            net = ConvNextModel(ConvNextConfig.from_json_file(str(config)))
            net.load_state_dict({k.removeprefix("convnext."): v for k, v in state.items()
                                 if k.startswith("convnext.")}, strict=True)
    return net.eval().requires_grad_(False)


def extract(x, name, s):
    import torch
    enc = s["encoder"]
    size = WINDOWS[enc]
    out = []
    with torch.inference_mode():
        for start in range(0, len(x), size):
            block = x[start:start+size]
            z = frontend(torch.from_numpy(np.pad(block, (0, size-len(block))))[None, None], enc)
            if name == "frontend":
                # Ignore the centre exactly on the next block's left boundary.
                out.append(z[0, 0, :, :500].T)
                continue
            net = model(enc)
            if enc == "convnext_bs":
                out.append(net(pixel_values=z).pooler_output)
                continue
            if enc == "vit_ins":
                patches = net._process_input(z)
                tokens = net.encoder(torch.cat((net.class_token, patches), dim=1))[0]
                # torchvision lays the image out frequency first, then time.
                spatial = tokens[1:].reshape(14, 14, 768).transpose(0, 1)
            else:
                tokens = net.forward_features(z)[0]
                spatial = tokens[1:].reshape(64, 8, 768)[:63]
            if name == "summary":
                out.append(tokens[:1])
            else:
                out.append(spatial.flatten(1) if name == "frames" else spatial.mean(1))
    return torch.cat(out).numpy()
