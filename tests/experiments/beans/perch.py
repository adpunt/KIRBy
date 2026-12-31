"""Perch v1 and SurfPerch have different SavedModels, each with a 1280-value embedding."""
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from . import data
from .catalog import require

FILES = ("saved_model.pb", "variables/variables.data-00000-of-00001", "variables/variables.index")
DIGESTS = {
    "perch": ("e380935c65244e7f5bc60b1a0d5c684510edd9ce88b9b78d2d1a5172f5714ba8",
              "b1c81c99b09d8ac37c55ac09ff14e3dd4c98f9f8de341d7d99161ebc9fe41aad",
              "93fe310af9edf5f2662c3a32c75b9a96c89fe2b9905f45e5d1213adba4737a67"),
    "surfperch": ("22269626eef55b37526468fff2ca951847b3bf9547504490067bbb862def1ae2",
                  "e2971549fa9747b027ff028a4a038034a84181d2fabc97ae8144936eadde65bc",
                  "4720752f8deaf6694347ef09f024b8b2614495ee8390a5bc17421de581cb580f"),
}


def check(name, s):
    enc = s["encoder"]
    require(name == "embedding" and enc in DIGESTS and s["sha256"] == DIGESTS[enc][1]
            and s["rate"] == 32000 and s["hop"] == s["support"] == 160000
            and s["layers"] == [0] and s["regions"] == 1 and s["extraction"] == "summary",
            "Use the correct Perch call embedding and 32 kHz audio")


@lru_cache(maxsize=1)
def saved(enc):
    import tensorflow as tf
    folder = Path(os.environ["KIRBY_BEANS_MODELS"]) / enc
    require(tuple(data.checksum(folder / f) for f in FILES) == DIGESTS[enc],
            "Perch graph or weights changed")
    return tf.saved_model.load(str(folder))


def extract(x, enc):
    import tensorflow as tf
    run = saved(enc).signatures["serving_default"]
    padded = np.pad(x, (0, (-len(x)) % 160000))
    output = []
    for part in padded.reshape(-1, 160000):
        values = run(inputs=tf.convert_to_tensor(part[None], dtype=tf.float32))
        embedding, = [v for v in values.values() if tuple(v.shape) == (1, 1280)]
        output.append(embedding.numpy()[0])
    return np.stack(output)
