"""XCM Grad-CAM and MTEX-CNN Grad-CAM, the two per-series methods with their
own networks.

Both are `captum.attr.LayerGradCam` on one layer of the network the 2 December
scripts built for them, with `relu_attributions=True`:

- XCM: the layer is `conv2dblock`, the 2-D convolution over the (features,
  time steps) grid (run_checks.py:418-419). Grad-CAM there answers
  (samples, 1, features, time steps), so the two axes are turned round into
  KIRBy's order.
- MTEX-CNN: the layer is `r2`, the ReLU after the second 2-D convolution
  (gradcam_extra.py:13). Grad-CAM there answers
  (samples, 1, time steps after striding, features), already in KIRBy's order,
  with about a quarter of the time steps the input had. The mean absolute score
  per feature is taken over the time steps that are there, so the bilinear
  upsampling back to the input's time steps that the other version of this class
  does is not needed.

tsai's own `get_attribution_map` is not used: it averages the gradient over the
batch, so a feature's score would depend on how the samples were batched.

A limit of the published method, from the importance research file
(CANDIDATE_METHODS.md fact 0.3): pooling the gradient over features can flatten
the scores -- in their check eight features scored between 0.0083 and 0.0094
although only two of them mattered.

Neither method is in her per-time-step list.
"""
from .ts_methods import NETWORK_MTEX_CNN, NETWORK_XCM

__all__ = ['GRADCAM_LAYER', 'gradcam_attribution']

# The layer each network's Grad-CAM reads, by its attribute name.
GRADCAM_LAYER = {NETWORK_XCM: 'conv2dblock', NETWORK_MTEX_CNN: 'r2'}


def gradcam_attribution(net, layer, x, target, *, network: str,
                        n_features: int):
    """One batch's Grad-CAM, as (batch, time steps of the map, features)."""
    from captum.attr import LayerGradCam

    attribution = LayerGradCam(net, layer).attribute(
        x, target=target, relu_attributions=True).squeeze(1)
    if attribution.dim() != 3:
        raise ValueError(
            f'Grad-CAM on {network} answered shape '
            f'{tuple(attribution.shape)}; (batch, 1, two axes) was expected')
    if network == NETWORK_XCM:
        attribution = attribution.transpose(1, 2)
    elif network != NETWORK_MTEX_CNN:
        raise ValueError(f'Grad-CAM has no layer for network {network!r}')
    if attribution.shape[-1] != int(n_features):
        raise ValueError(
            f'Grad-CAM on {network} answered {attribution.shape[-1]} features '
            f'for a view {int(n_features)} features wide')
    return attribution
