"""PyTorch implementations of the RoBo6 networks, with source-compatible weights.

The adapter passes samples × time steps × features. Only convolutional layers
change the feature order. See robo6_networks.py for the explicit fit settings.
"""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F


def _channels_first(x):
    # A transposed singleton can still be contiguous with stride one. Match
    # the source's explicit insertion of the feature dimension for Conv1d.
    if x.shape[2] == 1:
        return x.squeeze(2).contiguous().unsqueeze(1)
    return x.transpose(1, 2).contiguous()


def _reduce():
    return nn.MaxPool1d(3, stride=2, padding=1)


class _MagnitudeCNN(nn.Module):
    """Yao and Furfaro have the same reduction sizes and different convolution pairs."""
    def __init__(self, name, steps, features):
        super().__init__()
        layers = []
        for kernel in ((5, 5, 5) if name == 'yao' else (31, 11, 5)):
            layers.append(nn.Conv1d(features, 64, kernel, padding=kernel // 2))
            if name == 'yao':
                layers.extend([nn.ReLU(), nn.Conv1d(64, 64, 5, padding=2),
                               nn.Dropout(0.2), nn.ReLU()])
            else:
                layers.extend([nn.ReLU(), nn.Dropout(0.2)])
            layers.append(_reduce())
            steps, features = (steps + 1) // 2, 64
        self.cnn = nn.Sequential(*layers)
        head = []
        width = 64 * steps
        for hidden, p in ((500, 0.2), (100, 0.5)):
            head.append(nn.Linear(width, hidden))
            if name == 'furfaro':
                head.append(nn.Dropout(p))
            head.append(nn.ReLU())
            width = hidden
        self.fc = nn.Sequential(*head, nn.Linear(width, 6))

    def forward(self, x):
        return self.fc(self.cnn(_channels_first(x)).flatten(1))


class _Allworth(nn.Module):
    def __init__(self, steps, features):
        super().__init__()

        def conv(width):
            return nn.Sequential(nn.Conv1d(width, 64, 3, padding=1, bias=False),
                                 nn.BatchNorm1d(64), nn.ReLU(), _reduce())

        self.cnn1, self.cnn2 = conv(features), conv(64)
        layers = []
        width = 64 * ((steps + 3) // 4)
        for hidden in (512, 128):
            layers.extend([nn.Linear(width, hidden), nn.Dropout(0.7),
                           nn.BatchNorm1d(hidden), nn.ReLU()])
            width = hidden
        self.fc = nn.Sequential(*layers, nn.Linear(width, 6))

    def forward(self, x):
        sequence = self.cnn2(self.cnn1(_channels_first(x)))
        return self.fc(sequence.flatten(1))


def _circular(width, output, stride=1):
    return nn.Conv1d(width, output, 3, padding=1, padding_mode='circular',
                     stride=stride, bias=False)


class _Residual(nn.Module):
    def __init__(self, width, output):
        super().__init__()
        stride = 1 if width == output else 2
        self.conv1, self.bn1 = _circular(width, output, stride), nn.BatchNorm1d(output)
        self.conv2, self.bn2 = _circular(output, output), nn.BatchNorm1d(output)
        self.shortcut = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv1d(width, output, 1, stride=stride, bias=False), nn.BatchNorm1d(output))

    def forward(self, x):
        hidden = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(hidden)) + self.shortcut(x))


class _ResNet20(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.conv1, self.bn1 = _circular(features, 16), nn.BatchNorm1d(16)
        for i, (start, width) in enumerate(((16, 16), (16, 32), (32, 64)), 1):
            group = nn.Sequential(_Residual(start, width), _Residual(width, width),
                                  _Residual(width, width))
            self.add_module(f'layer{i}', group)
        self.linear = nn.Linear(64, 6)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight)

    def forward(self, x):
        hidden = F.relu(self.bn1(self.conv1(_channels_first(x))))
        hidden = self.layer3(self.layer2(self.layer1(hidden)))
        return self.linear(F.avg_pool1d(hidden, hidden.shape[-1]).flatten(1))


class _Angles(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('inv_freq', 1 / (10_000 ** (torch.arange(0, 8, 2).float() / 8)))

    def forward(self, count):
        positions = torch.arange(count, device=self.inv_freq.device)
        frequencies = torch.einsum('i,j->ij', positions, self.inv_freq)
        angles = torch.cat((frequencies, frequencies), dim=-1)
        return torch.stack((angles.cos(), angles.sin()))


@torch.jit.script
def _rotate_pairs(q, k, cos, sin):
    # The fork scripts the two rotations together. Each uses just the first
    # eight coordinates of a 16-dimensional head.
    q_turn = torch.cat((-q[..., 4:], q[..., :4]), dim=-1)
    k_turn = torch.cat((-k[..., 4:], k[..., :4]), dim=-1)
    return q * cos + q_turn * sin, k * cos + k_turn * sin


class _RotaryAttention(nn.Module):
    """The RoBo6 fork computes explicit attention across all patches, including padding."""
    def __init__(self):
        super().__init__()
        self.query, self.key, self.value = (nn.Linear(128, 128) for _ in range(3))
        self.rotary_emb = _Angles()  # Also in the fork's state dictionary.
        self.output = nn.Linear(128, 128)

    def initialise(self):
        for layer in (self.query, self.key, self.value, self.output):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, angles):
        cos, sin = angles

        def project(layer):
            return layer(x).unflatten(-1, (8, 16)).transpose(1, 2)

        q, k, v = project(self.query), project(self.key), project(self.value)
        rotated_q, rotated_k = _rotate_pairs(q[..., :8], k[..., :8], cos, sin)
        q = torch.cat((rotated_q, q[..., 8:]), dim=-1)
        k = torch.cat((rotated_k, k[..., 8:]), dim=-1)
        weights = ((q @ k.transpose(-1, -2)) * 0.25).softmax(dim=-1)
        attended = (weights @ v).transpose(1, 2).contiguous().view(len(x), x.shape[1], -1)
        return self.output(attended)


class _Convolution(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(128, 128, 3, bias=False, padding='same'),
                                    nn.BatchNorm1d(128), nn.SiLU())

    def forward(self, x, angles):
        return self.layers(x.transpose(1, 2)).transpose(1, 2)


class _PostNorm(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.register_buffer('input_factor', torch.tensor(1.0))
        self.norm = nn.LayerNorm(128)

    def forward(self, x, angles):
        return self.norm(self.module(x, angles) + x * self.input_factor)


class _Astroconformer(nn.Module):
    """The first convolution can consume any selected feature count."""
    def __init__(self, features):
        super().__init__()
        self.extractor = nn.Sequential(nn.Conv1d(features, 128, 20, stride=20),
                                       nn.BatchNorm1d(128), nn.SiLU())
        self.pe = _Angles()
        # Match the published fork's state names for direct weight comparisons.
        self.encoder = nn.Module()
        self.encoder.blocks = nn.ModuleList()
        for _ in range(5):
            block = nn.Module()
            block.modlist = nn.ModuleList([_PostNorm(op()) for op in (
                _RotaryAttention, _Convolution, _Convolution)])
            self.encoder.blocks.append(block)
        self.pred_layer = nn.Sequential(nn.Linear(128, 128), nn.SiLU(),
                                        nn.Dropout(0.3), nn.Linear(128, 6))
        for block in self.encoder.blocks:
            block.modlist[0].module.initialise()
        self.attention_shape = (0, 8, 0, 0)

    def tokens(self, x):
        if x.ndim != 3 or x.shape[1] < 20 or x.shape[1] % 20:
            raise ValueError('Astroconformer needs complete patches of 20 steps')
        sequence = self.extractor(_channels_first(x)).transpose(1, 2)
        tokens = sequence.shape[1]
        self.attention_shape = max(self.attention_shape, (len(x), 8, tokens, tokens))
        angles = self.pe(tokens)
        for block in self.encoder.blocks:
            for operation in block.modlist:
                sequence = operation(sequence, angles)
        return sequence

    def embedding(self, x):
        return self.tokens(x).mean(dim=1)

    def forward(self, x):
        return self.pred_layer(self.embedding(x))


def _head(width, hidden, dropout):
    layers = []
    for output in hidden:
        layers.extend([nn.Linear(width, output), nn.BatchNorm1d(output),
                       nn.ReLU(), nn.Dropout(dropout)])
        width = output
    return nn.Sequential(*layers, nn.Linear(width, 6))


class _SpinCNN(nn.Module):
    def __init__(self, features, dropout):
        super().__init__()
        layers = []
        for width, kernel in ((64, 7), (128, 5), (256, 3)):
            layers.extend([nn.Conv1d(features, width, kernel, padding='same'),
                           nn.BatchNorm1d(width), nn.ReLU(), nn.MaxPool1d(2)])
            features = width
        self.convolutions = nn.Sequential(*layers)
        self.head = _head(256, [128], dropout)

    def forward(self, x):
        return self.head(self.convolutions(x.transpose(1, 2)).mean(dim=-1))


class _SpinLSTM(nn.Module):
    def __init__(self, features, dropout):
        super().__init__()
        self.first = nn.LSTM(features, 96, batch_first=True)
        self.second = nn.LSTM(96, 96, batch_first=True)
        self.bn1, self.bn2 = nn.BatchNorm1d(96), nn.BatchNorm1d(96)
        self.head = _head(96, [96], dropout)

    def forward(self, x):
        first, _ = self.first(x)
        second, _ = self.second(self.bn1(first.transpose(1, 2)).transpose(1, 2))
        return self.head(self.bn2(second[:, -1]))


class _QashoaLSTM(nn.Module):
    """Proposed six-class final-state head with the width from §2.1.5."""
    def __init__(self, features):
        super().__init__()
        self.lstm = nn.LSTM(features, 500, batch_first=True)
        self.output = nn.Linear(500, 6)

    def forward(self, x):
        _, (last, _) = self.lstm(x)
        return self.output(last[-1])


class _SelfAttention(nn.Module):
    def __init__(self, width, heads, feedforward, dropout):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.Linear(width, feedforward), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(feedforward, width))

    def forward(self, x):
        projections = self.qkv(x).reshape(*x.shape[:2], 3, self.heads, -1)
        q, k, v = projections.transpose(1, 3).unbind(2)
        kernels = torch.backends.cuda.sdp_kernel(enable_math=False) if x.is_cuda else nullcontext()
        with kernels:
            attention = F.scaled_dot_product_attention(q, k, v)
        attended = self.output(attention.transpose(1, 2).flatten(2))
        hidden = self.norm1(x + self.dropout(attended))
        return self.norm2(hidden + self.dropout(self.ff(hidden)))


class _SpinAttention(nn.Module):
    """Tsaprailis §3.3.3. Widths and dropout must be supplied for the transfer."""
    def __init__(self, features, width, heads, feedforward, hidden, dropout):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(features, width),
            *(_SelfAttention(width, heads, feedforward, dropout) for _ in range(4)))
        self.head = _head(2 * width, hidden, dropout)

    def forward(self, x):
        encoded = self.encoder(x)
        return self.head(torch.cat((encoded.mean(1), encoded.amax(1)), dim=1))


class _Trummer(nn.Module):
    """Figure 3. A feature vector follows its recorded feature order."""
    def __init__(self, steps, features, padding, max_width):
        super().__init__()
        length, width = (steps, features) if steps is not None else (features, 1)
        layers = []
        for _ in range(3):
            layers.extend([nn.Conv1d(width, 3, 64, padding=padding), nn.Tanh(),
                           nn.BatchNorm1d(3), nn.MaxPool1d(max_width, ceil_mode=True)])
            if padding == 'valid':
                length -= 63
            width, length = 3, (length + max_width - 1) // max_width
        self.model = nn.Sequential(*layers, nn.Flatten(), nn.Linear(3 * length, 6))

    def forward(self, x):
        return self.model(x.unsqueeze(1) if x.ndim == 2 else _channels_first(x))


class Badura(nn.Module):
    """Two 64-unit LSTMs on either side of a 16-feature linear embedding."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(2, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.projection = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 16))
        self.decoder = nn.LSTM(17, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.reconstruct = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 1))

    def encode(self, x):
        return self.projection(self.encoder(x)[0])

    def forward(self, x):
        features = torch.cat((self.encode(x), x[..., 1:]), dim=-1)
        return self.reconstruct(self.decoder(features)[0]).squeeze(-1)


class _KerrAutoencoder(nn.Module):
    """Kerr et al. ESA §6.1. The second input feature marks observations."""
    def __init__(self):
        super().__init__()
        encode, decode = [], []
        width = 1
        for output in (8, 16, 32, 64, 128):
            encode.extend([nn.Conv1d(width, output, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2)])
            width = output
        for output in (128, 64, 32, 16, 8):
            decode.extend([nn.Conv1d(width, output, 3, padding=1), nn.ReLU(),
                           nn.Upsample(scale_factor=2)])
            width = output
        self.encoder = nn.Sequential(*encode)
        self.decoder = nn.Sequential(*decode, nn.Conv1d(width, 1, 3, padding=1), nn.Sigmoid())

    def encode(self, x):
        magnitude = x[:, :, 0].unsqueeze(1)
        # The final incomplete set of 32 time steps remains in the last token.
        return self.encoder(F.pad(magnitude, (0, -x.shape[1] % 32)))

    def forward(self, x):
        return self.decoder(self.encode(x))[:, 0, :x.shape[1]]


class _Kerr(nn.Module):
    """Freeze the trained encoder for the AMOS Fig. 4 or ESA §6.1.2 classifier."""
    def __init__(self, steps, recurrent_widths):
        super().__init__()
        self.autoencoder = _KerrAutoencoder()
        if recurrent_widths is None:
            layers = []
            length, width = (steps + 31) // 32, 128
            for channels, kernel, size in ((64, 32, 4), (32, 12, 4), (64, 6, 2)):
                layers.extend([nn.Conv1d(width, channels, kernel, padding='same'), nn.ReLU(),
                               nn.Dropout(0.2), nn.MaxPool1d(size, ceil_mode=True)])
                width, length = channels, (length + size - 1) // size
            self.cnn = nn.Sequential(*layers, nn.Flatten(), nn.Linear(width * length, 16),
                                     nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 6))
        else:
            first, last = recurrent_widths
            self.first = nn.LSTM(128, first, batch_first=True)
            self.second = nn.LSTM(first, last, batch_first=True)
            self.output = nn.Linear(last, 6)

    def forward(self, x):
        encoded = self.autoencoder.encode(x)
        if hasattr(self, 'cnn'):
            return self.cnn(encoded)
        observed = F.max_pool1d(x[:, :, 1].unsqueeze(1), 32, ceil_mode=True).squeeze(1).bool()
        # Preserve temporal order while omitting tokens with no observations.
        valid = [sample.T[mask] for sample, mask in zip(encoded, observed)]
        packed = nn.utils.rnn.pack_sequence(valid, enforce_sorted=False)
        hidden, _ = self.first(packed)
        _, (last, _) = self.second(hidden)
        return self.output(last[-1])


def create(name, steps, features, architecture):
    if name in ('yao', 'furfaro'):
        return _MagnitudeCNN(name, steps, features)
    if name == 'allworth':
        return _Allworth(steps, features)
    if name == 'resnet20':
        return _ResNet20(features)
    if name == 'astroconformer':
        return _Astroconformer(features)
    if name == 'qashoa_lstm':
        return _QashoaLSTM(features)
    if name == 'trummer_cnn':
        return _Trummer(steps, features, architecture['padding'], architecture['max_width'])
    if name in ('kerr_cnn', 'kerr_lstm'):
        return _Kerr(steps, architecture.get('recurrent_widths'))
    if name == 'furfaro_dense':
        # Furfaro §3.5 counts the 500 observations as the input layer.
        return nn.Sequential(nn.Flatten(), nn.Linear((steps or 1) * features, 2000),
                             nn.ReLU(), nn.Linear(2000, 1000), nn.ReLU(),
                             nn.Linear(1000, 500), nn.ReLU(), nn.Linear(500, 6))
    builders = {'tsaprailis_cnn': _SpinCNN, 'tsaprailis_lstm': _SpinLSTM,
                'tsaprailis_attention': _SpinAttention}
    return builders[name](features, **architecture)
