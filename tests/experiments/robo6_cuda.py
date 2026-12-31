"""One full RoBo6 training batch and an evaluation pass on HTC. No held-out score."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "tests"), str(root / "src")]

from experiments.papers import model_sweep, resources, robo6_data, robo6_features
from experiments.papers import robo6_fit as fit, robo6_models as models
from experiments.papers import robo6_networks as networks, robo6_sweep as sweep


def requested(settings, key):
    """The diagnostic accepts only an existing proposal in the supplied original plan."""
    if settings.get("worker_smoke") or settings.get("paper3_smoke") or model_sweep.SMOKE in settings:
        raise ValueError("Supply the original RoBo6 settings and unit")
    spec = model_sweep.units("robo6", settings).get(key)
    if (not spec or spec["configuration"]["device"] != "cuda"
            or spec["model"] not in ("transformer", "gohr", "tsaprailis_attention", "astroconformer")):
        raise ValueError("Expected a requested RoBo6 CUDA attention or Gohr fit")
    sweep.validate("robo6", spec)
    return spec


def peak(notes, phase, *, synchronize=True):
    import torch

    if synchronize:
        torch.cuda.synchronize()
    notes.setdefault("memory", {})[phase] = dict(
        allocated_bytes=torch.cuda.memory_allocated(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved())


class _BatchChecked(Exception):
    """End the diagnostic immediately after the first update and evaluation."""


def _shared(spec, x, y, groups, notes):
    """Stop the shared training loop immediately after an actual optimizer update."""
    import torch

    ref = models._series()
    build = ref.build_network
    captured = {}

    def before_forward(net, inputs):
        # Keep the attempted shape even if the attention operation runs out of memory.
        key = "batch" if net.training else "evaluation"
        notes[key + "_shape"] = list(inputs[0].shape)
        notes[key + "_dtype"] = str(inputs[0].dtype)

    def capture(net, inputs, output):
        if not net.training:
            return
        if output.shape != (len(inputs[0]), 6) or not torch.isfinite(output).all():
            raise ValueError("Invalid logits on the first training batch")
        captured["net"] = net
        captured["example"] = inputs[0][:16].detach().cpu()

    def instrument(*args):
        net, details = build(*args)
        net.register_forward_pre_hook(before_forward)
        net.register_forward_hook(capture)
        return net, details

    def first_update(**progress):
        if progress.get("batches_done") != 1:
            return
        notes["updates"] = 1
        peak(notes, "optimizer_step")
        net = captured["net"]
        with torch.no_grad():
            test = captured["example"].to("cuda")
            out = net.eval()(test)
            if out.shape != (len(test), 6) or not torch.isfinite(out).all():
                raise ValueError("Invalid logits on the evaluation batch")
        peak(notes, "evaluation")
        raise _BatchChecked

    ref.build_network = instrument
    ref.progress = first_update
    model = spec["configuration"]["model"]
    try:
        # No held-out sample reaches this diagnostic. The model evaluates its first batch.
        models._network(ref, model, x, y, x[:1], groups, spec["seed"], "cuda", (None, None),
                        evidence=notes)
    except _BatchChecked:
        return
    raise RuntimeError("No optimizer update observed")


def _source(spec, x, y, notes):
    """Check a complete requested batch in the actual network and precision."""
    import torch

    name = spec["model"]
    cfg = spec["configuration"]["model"]["settings"]
    if cfg["processes"] != 1 or len(x) < cfg["batch"]:
        raise ValueError("Expected a complete training batch on one GPU")
    generator = torch.Generator().manual_seed(spec["seed"])
    chosen = next(networks._batch_order(len(x), cfg["batch"], 1, generator))[:, 0].numpy()
    notes.update(training_indices=chosen.tolist(), batch_shape=[len(chosen), *x.shape[1:]],
                 batch_dtype=str(x.dtype), precision_bits=cfg["precision"])
    # The network shuffles its input. Restore the original first-batch order.
    local = torch.Generator().manual_seed(spec["seed"])
    order = next(networks._batch_order(len(chosen), cfg["batch"], 1, local))[:, 0]
    initial = chosen[order.argsort().numpy()]
    _, details = networks.fit_predict(name, x[initial], y[initial], x[chosen],
                                     settings=dict(cfg, epochs=1), seed=spec["seed"], device="cuda")
    if details["batches"] != 1 or details["optimizer_steps"] != 1:
        raise RuntimeError("Expected one training batch and one optimizer update")
    notes.update(network=details, evaluation_shape=notes["batch_shape"],
                 evaluation_dtype=str(x.dtype), updates=details["optimizer_steps"])
    peak(notes, "evaluation")


def diagnostic(spec, notes):
    import torch

    if resources.allocation(os.environ) != "gpu":
        raise RuntimeError("A CUDA-capable HTC allocation is required")
    torch.cuda.reset_peak_memory_stats()
    notes.update(gpu=torch.cuda.get_device_name(), cuda_version=torch.version.cuda,
                 runtime=fit._environment(), spec=spec, status="started")
    data = robo6_data.load_data(Path(os.environ["KIRBY_ROBO6_DIR"]) / "arrays")
    train, test = robo6_features.indices(data, spec["comparison"]["membership"])
    factory = robo6_features.FoldView(data, spec)
    x, _ = factory(train, test, data.y[train])
    notes.update(training_shape=list(x.shape), training_dtype=str(x.dtype),
                 requested_batch=spec["configuration"]["model"]["settings"]["batch"],
                 updates=0, features=factory.evidence,
                 train_ids=data.ids[train].tolist())
    if spec["model"] in ("transformer", "gohr"):
        _shared(spec, x, data.y[train], data.groups[train], notes)
    else:
        _source(spec, x, data.y[train], notes)
    if spec["model"] in ("transformer", "tsaprailis_attention"):
        ops = notes.get("network", notes).get("fused_attention", {})
        if not {"training", "prediction"} <= set(ops):
            raise RuntimeError("Both CUDA attention passes must be verified")
    notes["status"] = "checked"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if model_sweep.ADAPTERS.get("robo6") is not sweep.Series:
        raise ValueError("Register the RoBo6 adapter before the HTC diagnostic")
    spec = requested(json.loads(args.settings.read_text()), args.unit)
    if model_sweep.STEP in args.output.parts or args.output.name.startswith("fit__"):
        raise ValueError("Keep diagnostics outside sweep results")
    start = time.monotonic()
    notes = dict(purpose="one batch without a score", unit=args.unit)
    with args.output.open("x") as output:
        try:
            diagnostic(spec, notes)
        except BaseException as exc:
            notes.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if "gpu" in notes:
                try:
                    peak(notes, "failure", synchronize=False)
                except Exception as error:
                    notes["memory_error"] = str(error)
            raise
        finally:
            notes["elapsed_seconds"] = time.monotonic() - start
            json.dump(notes, output, default=fit._as_json, allow_nan=False)
    print(json.dumps(dict(status=notes["status"], path=str(args.output),
                          memory=notes["memory"], seconds=notes["elapsed_seconds"])))


if __name__ == "__main__":
    main()
