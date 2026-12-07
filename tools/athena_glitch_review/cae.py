"""Inference for the HuWa masked convolutional autoencoders."""
import base64
import io
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PATCH = 64
EDGES = {"Co-K": 7709, "Cu-K": 8979, "Fe-K": 7112, "Pt-L3": 11564}

class Conv:
    def __init__(self, inputs, outputs, rng, stride=1):
        self.w = rng.normal(0, np.sqrt(2 / (5 * inputs)), (inputs, 5, outputs)).astype("f")
        self.b = np.zeros(outputs, dtype="f")
        self.stride = stride

    def forward(self, x, activate=True):
        self.shape = x.shape
        self.windows = sliding_window_view(np.pad(x, ((0, 0), (2, 2), (0, 0))), 5, axis=1)
        self.windows = self.windows[:, ::self.stride]
        y = self.windows.reshape(-1, self.w.shape[0] * 5) @ self.w.reshape(-1, len(self.b))
        y = y.reshape(*self.windows.shape[:2], -1) + self.b
        self.active = np.where(y > 0, np.float32(1), np.float32(.1)) if activate else None
        return y * self.active if activate else y

class CAE:
    """Two strided convolutions, a 16x2 bottleneck, and upsampling convolutions."""
    def __init__(self, rng):
        self.layers = [Conv(2, 12, rng, 2), Conv(12, 12, rng, 2), Conv(12, 2, rng),
                       Conv(2, 12, rng), Conv(12, 12, rng), Conv(12, 1, rng)]
        self.layers[-1].w *= .1
    def predict(self, x):
        for i, layer in enumerate(self.layers):
            if i in (3, 4):
                x = np.repeat(x, 2, axis=1)
            x = layer.forward(x, activate=i != 5)
        return x[..., 0]

def preprocess(observed, mask):
    outside = observed[~mask]
    offset = np.median(outside)
    scale = max(float(np.quantile(outside, .9) - np.quantile(outside, .1)), 1e-5)
    values = (observed - offset) / scale
    features = np.stack((values, mask), axis=-1).astype("f")
    return features, offset, scale


def load_huwa_model(edge):
    if edge not in EDGES:
        raise ValueError(f"No bundled weights for {edge}.")
    assets = json.loads(Path(__file__).with_name("huwa_weights.json").read_text(encoding="utf-8"))
    model = CAE(np.random.default_rng(0))
    with np.load(io.BytesIO(base64.b64decode(assets[edge])), allow_pickle=False) as archive:
        for index, layer in enumerate(model.layers):
            for name in ("w", "b"):
                weights = archive[f"{name}{index}"]
                if weights.shape != getattr(layer, name).shape or not np.isfinite(weights).all():
                    raise ValueError("Invalid bundled CAE weights.")
                setattr(layer, name, weights)
    return model


def masked_repair(spectrum, mask, model):
    """Apply the decoder only within supported, bracketed native-grid masks."""
    repaired = spectrum.mu.copy()
    indices = np.flatnonzero(mask)
    if not len(indices):
        return repaired
    if len(repaired) < PATCH:
        raise ValueError("CAE requires at least 64 acquired points.")
    for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
        if len(run) > 10:
            raise ValueError("CAE supports up to 10 consecutive masked points per window.")
        start = int(run[0]) + len(run) // 2 - PATCH // 2
        if start < 0 or start + PATCH > len(repaired):
            raise ValueError("CAE requires a centered 64-point window away from the scan endpoints.")
        patch = slice(start, start + PATCH)
        mask_in_patch = mask[patch]
        if mask_in_patch.sum() != len(run):
            raise ValueError("CAE requires isolated masks with one interval per 64-point window.")
        features, offset, scale = preprocess(spectrum.mu[patch], mask_in_patch)
        output = model.predict(features[None])[0].astype(float) * scale + offset
        if not np.isfinite(output[mask_in_patch]).all():
            raise ValueError("CAE reconstruction returned non-finite values.")
        repaired[run] = output[mask_in_patch]
    return repaired
