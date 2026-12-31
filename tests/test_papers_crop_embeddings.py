"""Crop feature alignment, frozen checkpoints and training-only embeddings."""
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import crop_embeddings as emb


def _samples():
    x = np.random.default_rng(13).normal(size=(72, 46, 1)).astype('float32')
    return x, np.tile(np.arange(24), 3)


def _device():
    import torch
    if os.getenv('KIRBY_CROP_TEST_CUDA'):
        assert torch.cuda.is_available(), 'Check the HTC allocation and GPU dependencies'
        return 'cuda'
    return 'cpu'


def test_resize_and_mask():
    x, _ = _samples()
    x[:2, 0, 0] = 0
    a, mask = emb._input(x, 'right_zero')
    assert a.shape == (72, 1, 512)
    np.testing.assert_array_equal(a[:, 0, :46], x[:, :, 0])
    assert np.all(mask[:, :46] == 1) and not mask[:, 46:].any() and not a[:, :, 46:].any()
    b, valid = emb._input(x, 'linear')
    assert valid.all()
    np.testing.assert_array_equal(b[:, 0, [0, -1]], x[:, [0, -1], 0])


def test_settings_and_identity():
    assert emb._PRETRAINING.keys() == emb._WEIGHTS.keys() | emb.crop_frozen._WEIGHTS.keys()
    for kind in ('vector', 'sequence'):
        for name, spec in emb.candidates(kind):
            emb.validate(kind, name, spec)
            with pytest.raises(ValueError):
                emb.validate(kind, name, dict(spec, revision='main'))
            with pytest.raises(ValueError):
                emb.validate('sequence' if kind == 'vector' else 'vector', name, spec)
    with pytest.raises(ValueError):
        emb.validate('vector', 'inceptiontime', emb.open_settings('vector')['inceptiontime'])
    for kind in ('sequence', 'vector'):
        tnc = emb.open_settings(kind)['tnc']
        for width in (2, 4, 6, 8, 10):
            emb.validate(kind, 'tnc', dict(tnc, window_size=width))
        for width in (None, 0, 5, 12, 2500):
            with pytest.raises(ValueError, match='TNC'):
                emb.validate(kind, 'tnc', dict(tnc, window_size=width))


@pytest.mark.skipif(not os.environ.get('KIRBY_TS2VEC_DIR'), reason='Requires TS2Vec source')
@pytest.mark.parametrize('kind', ['vector', 'sequence'])
@pytest.mark.parametrize('batch', [8, 16])
def test_ts2vec_training_and_reordered_held_out(kind, batch):
    import torch
    from test_papers_crop_signals import standalone
    x, y = _samples()
    s, = [s for name, s in emb.candidates(kind) if name == 'ts2vec' and s['batch_size'] == batch]
    outputs = []
    for batch in (x[36:39], x[36:37]):
        np.random.seed(42)
        torch.manual_seed(42)
        a, b, info = emb._ts2vec(x[:36], batch, s, _device(), iterations=1)
        assert info['iterations'] == 1
        assert a.shape == ((36, 320) if kind == 'vector' else (36, 46, 320))
        assert b.shape == (len(batch), *a.shape[1:])
        outputs.append((a, b[0]))
    np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
    standalone(kind == 'sequence', a, y[:36], b, [str(i) for i in range(a.shape[-1])])
    np.testing.assert_allclose(outputs[0][1], outputs[1][1], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not os.environ.get('KIRBY_CROP_TEST_SSL'), reason='Requires the pinned training code')
@pytest.mark.parametrize('name,width', [('t_loss', None), ('ts_tcc', None), ('tst', None)] +
                         [('tnc', width) for width in (2, 4, 6, 8, 10)])
def test_training_embeddings(name, width):
    import torch
    from test_papers_crop_signals import standalone

    ssl = emb.crop_self_supervised
    n = {'t_loss': 12, 'ts_tcc': 128, 'tnc': 5, 'tst': 28}[name]
    x = np.random.default_rng(10).normal(size=(n+2, 46, 1)).astype('float32')
    if name == 'tnc':
        s = dict(ssl.tnc_settings('vector'), window_size=width)
    else:
        s = dict(emb.candidates('vector'))[name]
    emb.validate('vector', name, s)
    test_settings = dict(s, iterations=1) if name == 't_loss' else dict(s, epochs=1)
    trials = []
    for query in (x[-2:], x[-1:]):
        np.random.seed(73)
        torch.manual_seed(73)
        a, b, info = ssl.train(name, test_settings, x[:n], query, _device(), None, 13)
        assert a.shape == (n, 320) and b.shape == (len(query), 320)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert not np.array_equal(a[0], a[1])
        trials.append((a, b[-1], info))
    np.testing.assert_array_equal(trials[0][0], trials[1][0])
    np.testing.assert_allclose(trials[0][1], trials[1][1], atol=1e-5, rtol=1e-5)
    if name == 'tst':
        np.testing.assert_array_equal(trials[0][1], trials[1][1])
    assert trials[0][-1] == trials[1][-1]
    standalone(False, a, np.arange(n) % 2, b, [str(j) for j in range(320)])
    if name in ('tst', 'tnc'):
        np.random.seed(73)
        torch.manual_seed(73)
        direct = dict(test_settings, reduction='none')
        a, b, _ = ssl.train(name, direct, x[:n], x[-1:], _device(), None, 13)
        assert a.shape == (n, 46, 320) and b.shape == (1, 46, 320)
        standalone(True, a, np.arange(n) % 2, b, [str(j) for j in range(320)])
        np.testing.assert_allclose(a.max(1), trials[1][0])
        np.testing.assert_allclose(b.max(1)[0], trials[1][1])


def test_out_of_fold_inception(monkeypatch):
    from experiments.benchmarks import b11_ucr_crop_views as source
    import torch

    x, y = _samples()
    x[:, 0, 0] = np.arange(len(x))
    s = dict(emb._INCEPTION, n_folds=3, split_seed=21)
    calls = []

    def train(values, labels, n_classes, seed, epochs, ckpt):
        calls.append((values[:, 0].copy(), seed))

        class Net:
            def eval(self):
                pass

            def embed(self, query):
                from experiments.papers.crop_activations import probes
                if not np.array_equal(query.numpy(), probes().transpose(0, 2, 1)):
                    assert not np.intersect1d(query[:, 0, 0].numpy(), values[:, 0]).size
                return torch.full((len(query), 128), float(seed))

        return Net()

    monkeypatch.setattr(source, 'train_inceptiontime', train)
    z = x[:1].copy()
    z[:, 0, 0] = -1
    a, b, names, info = emb.transform('vector', 'inceptiontime', s, x, y, z, 7)
    assert a.shape == (72, 640) and b.shape == (1, 640) and len(set(names)) == 640
    assert len(calls) == 20 and len(calls[-1][0]) == 72
    np.testing.assert_array_equal(a[0, ::128], np.arange(7, 12))
    assert sorted(set(info['training_folds'])) == [0, 1, 2]


@pytest.mark.skipif(not os.environ.get('KIRBY_CROP_WEIGHTS'), reason='Requires frozen Crop checkpoints')
@pytest.mark.parametrize('name,s', [(n, s) for n, s in emb.candidates('vector')
                                    if n in emb._WEIGHTS or n in emb.crop_frozen._WEIGHTS])
def test_frozen_against_singleton_and_permutation(name, s, monkeypatch):
    from test_papers_crop_signals import standalone
    from experiments.papers.crop_views import vector_width
    if name == 'chronos2':
        from importlib.metadata import version
        requested = os.getenv('KIRBY_CROP_TEST_CHRONOS') or version('chronos-forecasting')
        assert requested in ('2.0.0', '2.3.1')
        if s['package'] != 'chronos-forecasting==' + requested:
            pytest.skip('Run the two Chronos versions in separate interpreters')
    if name in ('tivit_h', 'ticonvnext') and not os.environ.get('KIRBY_CROP_TEST_VISION'):
        pytest.skip('Needs the two published CLIP weights')
    if name in ('nutime', 'tirex') and not os.environ.get('KIRBY_CROP_TEST_FROZEN'):
        pytest.skip('Needs pinned NuTime sources, TiRex and their weights')
    x, _ = _samples()
    encoder = emb._frozen(name, s, _device())
    a = encoder(x[:3])
    b = encoder(x[1:2])
    c = encoder(x[[1, 0, 2]])
    assert a.shape == (3, vector_width(name, s))
    standalone(False, a, np.arange(3), encoder(x[3:4]), [str(j) for j in range(a.shape[-1])])
    assert a.shape[0] == 3 and b.shape == (1, a.shape[1])
    assert np.isfinite(a).all() and not np.array_equal(a[0], a[1])
    np.testing.assert_allclose(a[1], b[0], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(a[[1, 0, 2]], c, rtol=1e-4, atol=1e-5)
    if name == 'tirex':
        assert a.shape == (3, 512)
        np.testing.assert_array_equal(a[1], b[0])
        np.testing.assert_array_equal(a[[1, 0, 2]], c)
        x[[0, 2]] *= -100
        np.testing.assert_array_equal(encoder(x[:3])[1], a[1])
    if name == 'chronos2':
        from experiments.papers import crop_fit
        assert crop_fit._versions()['chronos-forecasting'] == requested
        print(requested, crop_fit._runtime()['files']['chronos'])
        assert a.shape == (3, 768)
        folder = os.getenv('KIRBY_CROP_CHRONOS_CHECK')
        if folder:
            result = Path(folder) / f"chronos_{s['layer']}.npy"
            if s['package'].endswith('2.3.1'):
                with result.open('xb') as fp:
                    np.save(fp, a, allow_pickle=False)
            else:
                original = np.load(result, allow_pickle=False)
                print(s['package'], s['layer'], 'version difference', np.max(np.abs(original - a)))
                np.testing.assert_allclose(original, a, rtol=1e-4, atol=1e-5)
    if name == 'moment' and s['resize'] == 'right_zero':
        original = emb._input
        def perturbed(series, resize):
            values, mask = original(series, resize)
            values[:, :, 46:] = 4000
            return values, mask
        monkeypatch.setattr(emb, '_input', perturbed)
        np.testing.assert_array_equal(encoder(x[1:2]), b)
    print(name, s['resize'], s['layer'], a.shape, np.max(np.abs(a[1] - b[0])))


def test_chronos_invalid_directory(monkeypatch, tmp_path):
    from experiments.papers import crop_encode

    with pytest.raises(ValueError, match='Unexpected Chronos package'):
        emb._chronos_version('chronos-forecasting==unknown')
    for number in ('2.0.0', '2.3.1'):
        env = 'KIRBY_CROP_CHRONOS_' + number.replace('.', '')
        monkeypatch.setenv(env, str(tmp_path))
        with pytest.raises(ValueError, match=env):
            emb._chronos_version('chronos-forecasting==' + number)
        monkeypatch.setenv(env + '_PYTHON', str(tmp_path))
        with pytest.raises(ValueError, match=env + '_PYTHON'):
            crop_encode.interpreter('chronos2', dict(package='chronos-forecasting==' + number))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_ENCODER'), reason='Needs two verified executables')
def test_separate_encoders():
    """Exercise the fit's version selection for two installations in a single caller."""
    from types import SimpleNamespace
    from experiments.papers import crop_data, crop_fit, crop_sweep

    x, y = _samples()
    data = SimpleNamespace(X=x, y=y, digest=crop_data.ARCHIVE_DIGEST)
    outputs = {}
    task = 'ucr_crop_tabular'
    for name, settings in emb.candidates('vector'):
        if name != 'chronos2' or settings['layer'] != 4:
            continue
        request = dict(view=name, split='archive', preprocessing='identity', seed=42, view_seed=42,
                       fit_limit_seconds=120, model='random_forest', configuration=dict(
                           view=settings, partition={}, model=dict(n_estimators=100, max_features='sqrt')))
        spec = crop_sweep.specification(task, request)
        build = crop_fit.FoldView(spec, data, dict(max_feature_matrix_gb=1))
        a, b = build(np.arange(48), np.arange(48, 51), y[:48])
        assert a.shape == (48, 768) and b.shape == (3, 768)
        meta = build.info['encoder']
        assert meta['package'] == settings['package'] and meta['peak_rss_bytes'] > 0
        assert meta['device'] == _device()
        assert 'chronos' in meta['files']
        print(settings['package'], meta['python'], meta['files']['chronos'], meta['device'])
        outputs[settings['package']] = np.concatenate([a, b])
    assert len(outputs) == 2
    np.testing.assert_allclose(*outputs.values(), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_ENCODER'), reason='Needs separate encoder installation')
@pytest.mark.parametrize('name', ['moment', 'tivit_h', 'ticonvnext'])
def test_separate_frozen(name):
    x, y = _samples()
    s = next(s for n, s in emb.candidates('vector') if n == name)
    a, b, names, details = emb.transform('vector', name, s, x[:3], y[:3], x[1:2], 42)
    info = details['encoder']
    assert info['device'] == _device() and info['package'] == s['package']
    assert info['peak_rss_bytes'] > 0
    assert a.shape == (3, len(names)) and b.shape == (1, len(names))
    assert len(names) == dict(moment=1024, tivit_h=1280, ticonvnext=1536)[name]
    np.testing.assert_allclose(a[1], b[0], rtol=1e-4, atol=1e-5)
    print(name, info['python'], info['device'], info['versions'], info['peak_rss_bytes'])


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_NETWORKS'), reason='Explicit short network check')
def test_inception_training():
    from test_papers_crop_signals import standalone
    x, y = _samples()
    s = dict(emb._INCEPTION, n_folds=2, split_seed=5)
    a, b, evidence = emb._inception(x[:48], y[:48], x[48:51], s, 17, None, epochs=1)
    assert a.shape == (48, 640) and b.shape == (3, 640) and np.isfinite(a).all()
    assert np.isfinite(b).all() and set(evidence['training_folds']) == {0, 1}
    assert not np.array_equal(a[:, :128], a[:, 128:256])
    standalone(False, a, y[:48], b, [str(j) for j in range(640)])


def test_image_geometry():
    import torch
    x, _ = _samples()
    x[1, :, 0] = 1
    for name in ('tivit_h', 'ticonvnext'):
        s = emb.crop_frozen._WEIGHTS[name]
        a = torch.tensor(x[:3]).transpose(1, 2)
        out = emb.crop_frozen._image(a, s)
        size = s['image_size']
        assert out.shape == (3, 3, size, size) and torch.isfinite(out).all()
        assert torch.equal(out[1:2], emb.crop_frozen._image(a[1:2], s))
        assert torch.equal(out[0:1], emb.crop_frozen._image(a[0:1], s))


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_TEST_VISION'), reason='Needs the released TiViT source')
@pytest.mark.parametrize('name', ['tivit_h', 'ticonvnext'])
def test_image_reference(name):
    import importlib.util
    import json
    import torch
    from torchvision import transforms
    from transformers import CLIPImageProcessor
    from experiments.papers import crop_sources

    path = crop_sources.root('TiViT') / 'src/tivit.py'
    crop_sources.verify(path, '85b57cc21dbf593ace2b899bbae836feca8fb013cf02df0554ae90492ef4ad89')
    spec = importlib.util.spec_from_file_location('crop_tivit', path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    series = torch.as_tensor(_samples()[0][:4])
    series[1] = 3
    series[2, 1:, 0] = 0
    s = emb.crop_frozen._WEIGHTS[name]
    folder = (Path(os.environ['KIRBY_CROP_WEIGHTS']) /
              ('models--' + s['checkpoint'].replace('/', '--')) / 'snapshots' / s['revision'])
    for file, sha256 in s['configs'].items():
        crop_sources.verify(folder / file, sha256)
    images = reference.BaseTiViT.ts2image_transformation(
        None, series, s['patch'], s['stride_fraction'], s['image_size'])
    pil = [transforms.ToPILImage()(img) for img in images]
    if name == 'tivit_h':
        processor = CLIPImageProcessor.from_pretrained(folder, local_files_only=True)
        expected = processor(images=pil, return_tensors='pt').pixel_values
    else:
        cfg = json.loads((folder / 'open_clip_config.json').read_text())['preprocess_cfg']
        normalise = transforms.Normalize(**cfg)
        expected = torch.stack([normalise(transforms.ToTensor()(x)) for x in pil])
    actual = emb.crop_frozen._image(series.transpose(1, 2), s)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


def test_interrupted_weight_transfer(tmp_path, monkeypatch):
    from hashlib import sha256
    from io import BytesIO
    from urllib.error import HTTPError
    from experiments.papers import crop_assets as assets

    path = tmp_path / 'test.bin'
    part = tmp_path / 'test.bin.part'
    part.write_bytes(b'first')
    digest = sha256(b'firstsecond').hexdigest()
    url = 'https://example.invalid/test.bin'

    def reply(request, timeout):
        assert request.get_header('Range') == 'bytes=5-'
        data = BytesIO(b'second')
        data.status = 206
        data.headers = {'Content-Range': 'bytes 5-10/11'}
        return data

    monkeypatch.setattr(assets, 'urlopen', reply)
    assets._download(path, url, digest)
    assert path.read_bytes() == b'firstsecond'
    path.rename(part)

    def full(request, timeout):
        assert request.get_header('Range') == 'bytes=11-'
        raise HTTPError(url, 416, 'unsatisfiable', {}, None)

    monkeypatch.setattr(assets, 'urlopen', full)
    with pytest.raises(ValueError, match='SHA-256'):
        assets._download(path, url, sha256(b'other').hexdigest())
    assert not path.exists()
    assets._download(path, url, digest)
    assert path.read_bytes() == b'firstsecond'
