"""Other frozen Crop encoders. Depths are proposals from Mantis Figure 12 and Table 6."""
from collections import OrderedDict
import importlib.metadata
import json
import os
from pathlib import Path

from . import crop_sources


_TI = 'c74a76ffc4197c6d2d5d766c8c90d438efb88cfd'
_NU = ('src/models/encoders/PeriodicEncoder.py', 'src/models/encoders/PLEEncoder.py',
       'src/models/encoders/MultiBiasEncoder.py', 'src/models/encoders/WindowNormEncoder.py',
       'src/models/layers.py', 'src/models/networks.py', 'configs/demo_ft_epilepsy.json',
       'src/config.py')
_WEIGHTS = {
    'nutime': dict(checkpoint='chenguolin/NuTime',
                   revision='9acdd3d0e82df0914217ef752fa3b95ec82cd960',
                   filename='ckpt/checkpoint_bias9.pth',
                   sha256='65543d55c6a9d30837b46b3809b7358a6ecb3e9702f4eaf01bfd68a96707f7a2',
                   code_sha256='d2fea5280afde81839d86afa9d045d6d66436593227fbbc16e7da5729eb61351',
                   package='timm==0.9.16', layer=5, reduction='cls', length=512,
                   resize='linear', mask='all'),
    'tirex': dict(checkpoint='NX-AI/TiRex', revision='43ebaaff068c1390785c387b3e5178df3f4c92ca',
                  filename='model.ckpt',
                  sha256='b8c3f5a036c63272ce4b91c00187e26922a394cb6cb49d4e16db070ad0422314',
                  package='tirex-ts==1.1.1', layer=5, reduction='mean', length=46,
                  resize='none', mask='native_left_padding', inference_batch=1),
    'tivit_h': dict(checkpoint='laion/CLIP-ViT-H-14-laion2B-s32B-b79K',
                    revision='1c2b8495b28150b8a4922ee1c8edee224c284c0c',
                    filename='model.safetensors',
                    sha256='036e6e2bd49697511f4f8b8cb5ee465f93025f7a69a145eadeb9a881ace9b18d',
                    configs={'config.json': '50150597fccadc90f3198d1c2caf2c41d88a40908c38fb428ea56c249b501d85',
                             'preprocessor_config.json': '910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd'},
                    package='transformers==4.45.1', layer=14, reduction='token_mean_l2',
                    length=46, resize='none', image_size=224, mask='all', patch=6,
                    stride_fraction=0.1, power=0.8, implementation=_TI),
    'ticonvnext': dict(checkpoint='laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg',
                       revision='51633fd7e056b2fbac1f83e5579a916baa88b90f',
                       filename='open_clip_pytorch_model.bin',
                       sha256='83580b28798d7a6219443ad953ef3817bc6d5c92a812ad4e7e7d27ae1ab83e4e',
                       configs={'open_clip_config.json': '944b05c3f3d4fa5f42bb24264bb824b638d193ed1b7021eea4127e43da3f6356'},
                       package='timm==0.9.16', layer=[3, 4, 8], reduction='spatial_mean_l2',
                       length=46, resize='none', image_size=256, mask='all', patch=6,
                       stride_fraction=0.1, power=0.8, implementation=_TI),
}


def _path(name, s):
    lib, version = s['package'].split('==')
    if importlib.metadata.version(lib) != version:
        raise ValueError(f"Expected {s['package']} for {name}")
    if name == 'nutime':
        folder = crop_sources.root('NuTime')
    else:
        if not os.environ.get('KIRBY_CROP_WEIGHTS'):
            raise ValueError(f'Supply KIRBY_CROP_WEIGHTS for {name}')
        folder = (Path(os.environ['KIRBY_CROP_WEIGHTS']) /
                  ('models--' + s['checkpoint'].replace('/', '--')) / 'snapshots' / s['revision'])
    for file, digest in s.get('configs', {}).items():
        crop_sources.verify(folder / file, digest)
    crop_sources.verify(folder / s['filename'], s['sha256'])
    return folder / s['filename']


def _nutime(s, path, device):
    import torch
    from torch import nn

    with crop_sources.modules('NuTime', _NU, s['code_sha256']) as src:
        config = src['src.config'].Config()
        config.update_by_dict(json.loads((crop_sources.root('NuTime') / _NU[-2]).read_text()))
        config.num_channels = 1
        config.model_series_size = s['length']
        encoder = src['src.models.encoders.WindowNormEncoder'].WindowNormEncoder(config)
        model = src['src.models.networks'].WinT(
            config, encoder.window_num, config.window_emb_dim, config.window_emb_dim, 24,
            window_size=config.window_size, stride=config.stride, depth=config.transformer_depth,
            heads=config.transformer_heads, head_dim=config.transformer_head_dim,
            mlp_dim=config.transformer_mlp_dim, pool_mode=config.pool_mode, pe_mode=config.pe_mode,
            max_num_tokens=config.transformer_max_tokens, dropout=config.dropout,
            pos_dropout=config.pos_dropout, attn_dropout=config.attn_dropout,
            path_dropout=config.path_dropout)
    model.fc = nn.Identity()
    net = nn.Sequential(encoder, model)
    state = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
    features = {k.removeprefix('backbone.'): v for k, v in state.items()
                if k.startswith('backbone.') and not k.startswith('backbone.1.fc.')}
    net.load_state_dict(features, strict=True)
    # Each full attention/feedforward block has six entries in NuTime.
    model.transformer.layers = model.transformer.layers[:6*s['layer']]
    return net.to(device).eval()


def _tirex(s, path, device):
    from tirex import TiRexZero

    net = TiRexZero.from_pretrained(str(path), device=device, backend='torch').eval()
    net.blocks = net.blocks[:s['layer']]

    def encode(x):
        tokens, _ = net.tokenizer.context_input_transform(x[:, 0])
        _, output = net._forward_model_tokenized(input_token=tokens)
        return output.mean(1)
    return encode


def _image(x, s):
    """TiViT transformation for the overlapping windows in the UCR command."""
    import torch
    import torch.nn.functional as F

    patch, size = s['patch'], s['image_size']
    step = max(1, int(s['stride_fraction'] * patch))
    q75, q25 = torch.quantile(x, x.new_tensor([.75, .25]), dim=2, keepdim=True)
    scaled = (x - x.median(dim=2, keepdim=True).values) / (q75-q25+1e-5)
    pad = (patch - scaled.shape[-1]) % step
    windows = F.pad(scaled, (pad, 0), mode='replicate').unfold(2, patch, step)
    lo, hi = (f(windows, dim=(-2, -1), keepdim=True) for f in (torch.amin, torch.amax))
    grey = ((windows-lo) / (hi-lo+1e-5)).pow(s['power'])
    resized = F.interpolate(grey, size=(size, size), mode='nearest')
    # The authors call ToPILImage followed by the CLIP image processor.
    rgb = (resized*255).byte().float().div(255).repeat(1, 3, 1, 1)
    mean = x.new_tensor([0.48145466, 0.4578275, 0.40821073])
    sd = x.new_tensor([0.26862954, 0.26130258, 0.27577711])
    return (rgb-mean[None, :, None, None]) / sd[None, :, None, None]


def _vision(name, s, path, device):
    import torch
    from torch import nn
    from torch.nn.functional import normalize

    if name == 'tivit_h':
        from safetensors import safe_open
        from transformers import CLIPVisionConfig, CLIPVisionModel
        cfg = CLIPVisionConfig.from_pretrained(str(path.parent), local_files_only=True)
        cfg.num_hidden_layers = s['layer']
        net = CLIPVisionModel(cfg)
        with safe_open(path, framework='pt', device='cpu') as fp:
            net.load_state_dict({key: fp.get_tensor(key) for key in net.state_dict()})
    else:
        from timm.models.convnext import ConvNeXt
        cnn = ConvNeXt(depths=(*s['layer'], 0), dims=(384, 768, 1536, 3072),
                       norm_eps=1e-5, num_classes=0)
        net = nn.Sequential(OrderedDict(stem=cnn.stem, stages=cnn.stages[:3]))
        # The checked torch release requires a string filename for memory mapping.
        state = torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)
        net.load_state_dict({k: state['visual.trunk.'+k] for k in net.state_dict()})
    net.to(device).eval()

    def encode(x):
        hidden = net(_image(x, s))
        vec = hidden.last_hidden_state.mean(1) if name == 'tivit_h' else hidden.mean((-1, -2))
        return normalize(vec, dim=-1)
    return encode


def frozen(name, s, device):
    import torch
    path = _path(name, s)
    if name == 'nutime':
        apply = _nutime(s, path, device)
    elif name == 'tirex':
        apply = _tirex(s, path, device)
    else:
        apply = _vision(name, s, path, device)

    def encode(x, mask):
        return apply(torch.as_tensor(x, device=device)).cpu().numpy()
    return encode
