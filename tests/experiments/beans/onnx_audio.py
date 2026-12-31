"""Read Perch and BirdNET features before the species classifiers.

Only local pinned files are read. Any adjusted graph exists in process memory only.
"""
from functools import lru_cache

import numpy as np

from .catalog import require

PERCH = "bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f"
BIRD = "ea590fad3d9616195f465db8330882ff24bad8eb2b4a95b4ecc3a4c228aa364e"
FILES = {"perch2": ("perch_v2.onnx", PERCH), "birdnet": ("birdnet.onnx", BIRD)}
WINDOW = {"perch2": 160000, "birdnet": 144000}
RATES = {"perch2": 32000, "birdnet": 48000}
BIRD_OUTPUTS = ("model/GLOBAL_AVG_POOL/Mean_reduced_0", "model/MEL_SPEC1/Pow_1_Z_0",
                "model/MEL_SPEC2/Pow_1_Z_0")


def check(name, settings):
    enc = settings["encoder"]
    require(enc in FILES and settings["sha256"] == FILES[enc][1] and settings["rate"] == RATES[enc],
            "Wrong ONNX checkpoint or sample rate")
    require(settings["alignment"] == "source" and settings["layers"] == [0],
            "Read named ONNX outputs on their own clock")
    if name == "frames":
        require(enc == "perch2" and settings["regions"] == 4 and settings["extraction"] == "spatial",
                "Perch v2 ONNX provides four regions. BirdNET needs a named local output.")
    elif name == "frontend":
        require(settings["extraction"] == "filterbank", "Use the native filterbank tensor")
    else:
        require(name in ("embedding", "band_embeddings") and settings["extraction"] == "summary",
                "Request the ONNX call embedding or spatial tensor")
    count = per_window(enc, name)
    require(settings["hop"] == settings["support"] == WINDOW[enc]/count,
            "Use nominal time bins within the exported window")


def per_window(enc, name):
    if name == "frames":
        return 16
    if name == "frontend":
        return 500 if enc == "perch2" else 511
    return 1


@lru_cache(maxsize=1)
def session(enc):
    import onnx
    import onnxruntime as ort
    from packaging.version import Version
    from .encoders import _file

    path = _file(*FILES[enc])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    if enc == "birdnet" or Version(ort.__version__) < Version("1.18"):
        graph = onnx.load(str(path))
        if enc == "birdnet":
            tensors = {t.name: t for t in graph.graph.value_info}
            for name in BIRD_OUTPUTS:
                graph.graph.output.append(tensors[name])
        if Version(ort.__version__) < Version("1.18"):
            # These two immutable exports use opset 18. Older Intel macOS ORT
            # understands the operators but only accepts IR through version 9.
            require(graph.ir_version == 10 and not graph.functions
                    and not graph.graph.metadata_props and not graph.graph.quantization_annotation
                    and all(not node.metadata_props and not node.overload for node in graph.graph.node)
                    and all(not t.metadata_props for t in graph.graph.initializer)
                    and all(t.version == 18 and t.domain == "" for t in graph.opset_import),
                    "Install an ONNX runtime supporting IR 10")
            graph.ir_version = 9
        onnx.checker.check_model(graph)
        model = graph.SerializeToString()
        del graph
    else:
        model = str(path)
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


def run(x, name, settings):
    encoder = settings["encoder"]
    net = session(encoder)
    window = WINDOW[encoder]
    inputs, = net.get_inputs()
    require(inputs.shape[-1] == window, "Unexpected encoder input length")
    padded = np.pad(x, (0, (-len(x)) % window))
    batches = []
    for block in padded.reshape(-1, window):
        if encoder == "perch2":
            output = {"frames": "spatial_embedding", "frontend": "spectrogram"}.get(name, "embedding")
            z, = net.run([output], {inputs.name: block[None].astype("f")})
            expected = {"frames": (1, 16, 4, 1536), "frontend": (1, 500, 128)}.get(name, (1, 1536))
            require(z.shape == expected, f"Unexpected {output} geometry {z.shape}")
        else:
            outputs = BIRD_OUTPUTS[1:] if name == "frontend" else BIRD_OUTPUTS[:1]
            values = net.run(list(outputs), {inputs.name: block[None].astype("f")})
            expected = (1, 511, 96) if name == "frontend" else (1, 1024)
            require(all(v.shape == expected for v in values), "Wrong BirdNET feature outputs")
            z = np.concatenate(values, axis=-1)
        batches.append(z.reshape(per_window(encoder, name), -1))
    return np.concatenate(batches)
