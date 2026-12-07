"""Held-out synthetic glitch benchmark on HuWa Athena scans."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from athena_deglitch import exafs, read_project, repair

PATCH = 64
METHODS = ("Corrupted", "PCHIP", "Masked CAE", "Full-patch CAE")
REGIONS = ("XANES", "EXAFS")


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

    def backward(self, dy):
        if self.active is not None:
            dy = dy * self.active
        flat = dy.reshape(-1, dy.shape[-1])
        dw = (self.windows.reshape(len(flat), -1).T @ flat).reshape(self.w.shape)
        db = flat.sum(axis=0)
        dx_local = (flat @ self.w.reshape(-1, len(self.b)).T).reshape(self.windows.shape)
        dx = np.zeros((self.shape[0], self.shape[1] + 4, self.shape[2]), dtype="f")
        for offset in range(5):
            dx[:, offset:offset + self.shape[1]:self.stride] += dx_local[..., offset]
        return dx[:, 2:-2], (dw, db)


class CAE:
    """Two strided convolutions, a 16x2 bottleneck, and upsampling convolutions."""
    def __init__(self, rng):
        self.layers = [Conv(2, 12, rng, 2), Conv(12, 12, rng, 2), Conv(12, 2, rng),
                       Conv(2, 12, rng), Conv(12, 12, rng), Conv(12, 1, rng)]
        self.layers[-1].w *= .1
        self.state = [(np.zeros_like(p), np.zeros_like(p)) for layer in self.layers
                      for p in (layer.w, layer.b)]
        self.iteration = 0

    def predict(self, x):
        for i, layer in enumerate(self.layers):
            if i in (3, 4):
                x = np.repeat(x, 2, axis=1)
            x = layer.forward(x, activate=i != 5)
        return x[..., 0]

    def train(self, x, y, mask):
        prediction = self.predict(x)
        delta = prediction - y
        weight = np.where(mask, np.float32(6), np.float32(1))
        grad = np.clip(delta, -1, 1) * weight / weight.sum()
        derivative = np.clip(np.diff(delta), -1, 1) * np.float32(.35 / (delta.size - len(delta)))
        grad[:, :-1] -= derivative
        grad[:, 1:] += derivative
        grad = grad[..., None]
        grads = []
        for i in reversed(range(len(self.layers))):
            grad, parameters = self.layers[i].backward(grad)
            grads[0:0] = parameters
            if i in (3, 4):
                grad = grad[:, ::2] + grad[:, 1::2]
        self.iteration += 1
        params = [p for layer in self.layers for p in (layer.w, layer.b)]
        for p, g, (first, second) in zip(params, grads, self.state, strict=True):
            first *= .9
            first += .1 * g
            second *= .999
            second += .001 * g * g
            p -= .0015 * (first / (1 - .9**self.iteration)) / (np.sqrt(second / (1 - .999**self.iteration)) + 1e-8)
        return float(np.mean(abs(delta[mask])))

    def save(self, path):
        np.savez_compressed(path, **{f"{name}{i}": getattr(layer, name)
                                   for i, layer in enumerate(self.layers) for name in ("w", "b")})


def preprocess(observed, mask):
    outside = observed[~mask]
    offset = np.median(outside)
    scale = max(float(np.quantile(outside, .9) - np.quantile(outside, .1)), 1e-5)
    values = (observed - offset) / scale
    features = np.stack((values, mask), axis=-1).astype("f")
    return features, offset, scale


def corrupt(clean, rng, width, biphasic):
    left = PATCH // 2 - width // 2
    mask = np.zeros(PATCH, dtype=bool)
    mask[left:left + width] = True
    rough = np.diff(clean)
    noise = 1.4826 * np.median(abs(rough - np.median(rough)))
    amplitude = rng.uniform(5, 16) * max(noise, 1e-5)
    profile = np.sin(np.pi * np.arange(1, width + 1) / (width + 1))
    if biphasic and width > 1:
        profile[width // 2:] *= -1
    observed = clean.copy()
    observed[mask] += rng.choice([-1, 1]) * amplitude * profile
    return observed, mask


def eligible(s, exclude, e0):
    starts = np.flatnonzero(~sliding_window_view(exclude, PATCH).any(axis=1))
    center = s.energy[starts + PATCH // 2] + s.shift
    return {"XANES": starts[(center >= e0 - 20) & (center <= e0 + 30)],
            "EXAFS": starts[(center >= e0 + 55) & (center <= s.energy[-1] + s.shift - 12)]}


def batches(spectra, rng, size):
    features, targets, masks = [], [], []
    for _ in range(size):
        s, valid = spectra[rng.integers(len(spectra))]
        regions = [key for key, grid in valid.items() if len(grid)]
        region = rng.choice(regions)
        start = rng.choice(valid[region])
        clean = s.mu[start:start + PATCH]
        width = rng.integers(1, 4) if rng.random() < .5 else rng.integers(6, 11)
        observed, mask = corrupt(clean, rng, width, bool(rng.integers(2)))
        x, offset, scale = preprocess(observed, mask)
        features.append(x)
        targets.append((clean - offset) / scale)
        masks.append(mask)
    return np.asarray(features), np.asarray(targets, dtype="f"), np.asarray(masks)


def rmse(a):
    return float(np.sqrt(np.mean(a*a)))


def trial(s, start, width, biphasic, model, rng):
    segment = slice(start, start + PATCH)
    clean = s.mu[segment]
    noisy, mask = corrupt(clean, rng, width, biphasic)
    features, offset, scale = preprocess(noisy, mask)
    reconstructed = model.predict(features[None])[0].astype("d") * scale + offset
    masked = np.where(mask, reconstructed, noisy)
    from dataclasses import replace
    local = replace(s, energy=s.energy[segment], mu=noisy)
    marked = local.energy[mask]
    pchip, _ = repair(local, [(marked[0], marked[-1])])
    return segment, mask, dict(zip(METHODS, (noisy, pchip, masked, reconstructed), strict=True))


def autofit(s, mu, e0, step=None):
    k, chi, normalization = exafs(s, mu, e0, step)
    return k, k*k*chi, normalization


def safe_mask(s, edited, records):
    windows = (s.mu != edited.mu)
    for label, lo, hi in records:
        if label == s.label:
            windows |= (s.energy >= lo) & (s.energy <= hi)
    return windows


def evaluate_project(project, corrected, records, output, steps, seed, pdf):
    _, spectra = read_project(project)
    _, revised = read_project(corrected)
    e0 = float(spectra[0].settings["bkg_e0"])
    rng = np.random.default_rng(seed)
    held_out = (2, len(spectra) - 1)
    # Omit the foil from ML training because the metallic reference is a different sample class.
    starts = [eligible(s, safe_mask(s, revised[i], records), e0)
              for i, s in enumerate(spectra)]
    train = [(s, starts[i]) for i, s in enumerate(spectra) if i not in (0, *held_out)]
    model = CAE(rng)
    for _ in range(steps):
        model.train(*batches(train, rng, 48))
    model.save(output / (project.stem + "_CAE_weights.npz"))
    print(project.stem, "trained", steps, "steps, test:", [spectra[i].label for i in held_out], flush=True)

    rows, krows = [], []
    colors = ("#d36845", "#23816f", "#496bb1", "#8b61a3")
    for i in held_out:
        s = spectra[i]
        k, reference_k, step = autofit(s, s.mu, e0)
        for region in REGIONS:
            window_starts = starts[i][region]
            if not len(window_starts):
                raise ValueError(f"No {region} holdout windows for {s.label}")
            for width_class in ("Narrow", "Broad"):
                for replicate in range(24):
                    start = int(rng.choice(window_starts))
                    width = int(rng.integers(1, 4) if width_class == "Narrow" else rng.integers(6, 11))
                    segment, mask, estimates = trial(s, start, width, replicate % 2, model, rng)
                    clean = s.mu[segment]
                    base_error = rmse((estimates["Corrupted"] - clean)[mask])
                    for method, estimate in estimates.items():
                        delta = estimate - clean
                        rows.append(dict(edge=project.stem, scan=s.label, region=region, width_class=width_class,
                                         trial=replicate, points=width, start_eV=s.energy[segment][mask][0],
                                         end_eV=s.energy[segment][mask][-1], method=method,
                                         rmse_glitch=rmse(delta[mask]), rmse_ratio=rmse(delta[mask])/base_error,
                                         rmse_outside=rmse(delta[~mask])))
                    # AUTOBK is slower and deterministic. Use the first four prespecified draws.
                    if replicate < 4:
                        transforms = {}
                        for method, estimate in estimates.items():
                            modified = s.mu.copy()
                            modified[segment] = estimate
                            _, transformed, _ = autofit(s, modified, e0, step)
                            transforms[method] = transformed
                            krows.append(dict(edge=project.stem, scan=s.label, region=region, width_class=width_class,
                                              trial=replicate, method=method,
                                              rmse_k2chi=rmse((transformed-reference_k)[k>=2])))
                        if replicate == 0 and width_class == "Broad":
                            fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
                            ax, bx = axes
                            x = s.energy[segment] + s.shift
                            ax.plot(x, clean, color="black", lw=1.8, label="Measured reference")
                            ax.axvspan(x[mask][0], x[mask][-1], color="#e6c369", alpha=.26)
                            for method, color in zip(METHODS, colors, strict=True):
                                ax.plot(x, estimates[method], color=color, lw=1, label=method)
                                bx.plot(k, transforms[method]-reference_k, color=color, lw=1)
                            ax.legend(fontsize=8, frameon=False)
                            ax.set(xlabel="Calibrated energy (eV)", ylabel="μ(E)", title=f"{region} | injected span highlighted")
                            bx.set(xlabel="k (Å⁻¹)", ylabel="Δ[k²χ(k)] (Å⁻²)", title="Error relative to measured reference")
                            fig.suptitle(f"{project.stem} | {s.label.split('_')[0]} | Broad glitch")
                            pdf.savefig(fig)
                            plt.close(fig)
    return rows, krows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, krows, output):
    aggregate = []
    for edge in sorted({r["edge"] for r in rows}) + ["All"]:
        for region in (*REGIONS, "All"):
            for width in ("Narrow", "Broad", "All"):
                for method in METHODS:
                    def collect(table, key):
                        return [r[key] for r in table if r["method"] == method and
                                (edge == "All" or r["edge"] == edge) and
                                (region == "All" or r["region"] == region) and
                                (width == "All" or r["width_class"] == width)]
                    ratios = collect(rows, "rmse_ratio")
                    aggregate.append(dict(edge=edge, region=region, width=width, method=method,
                                          trials=len(ratios), median_glitch_rmse_ratio=np.median(ratios),
                                          p90_glitch_rmse_ratio=np.quantile(ratios,.9),
                                          median_context_rmse=np.median(collect(rows, "rmse_outside")),
                                          median_k2chi_rmse=np.median(collect(krows, "rmse_k2chi"))))
    write_csv(output/"Summary.csv", aggregate)
    for r in aggregate:
        if r["edge"] == r["region"] == "All":
            print(r, flush=True)
    fig, axes = plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    for ax, width in zip(axes, ("Narrow", "Broad"), strict=True):
        subset = [[r["rmse_ratio"] for r in rows if r["width_class"]==width and r["method"]==m]
                  for m in METHODS[1:]]
        ax.boxplot(subset, tick_labels=METHODS[1:], showfliers=False)
        ax.axhline(1, color="#a04d3f", ls="--", label="Injected error")
        ax.set_yscale("log")
        ax.set(ylabel="Glitch RMSE / injected RMSE", title=f"{width} glitches")
        ax.legend(frameon=False)
    fig.suptitle("HuWa held-out scans | Synthetic glitch benchmark")
    fig.savefig(output/"CAE_Benchmark_Overview.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("upload"))
    parser.add_argument("--corrected", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("cae_results"))
    parser.add_argument("--steps", type=int, default=900)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, krows = [], []
    with PdfPages(args.output/"CAE_Held_Out_Comparisons.pdf") as pdf:
        for index, project in enumerate(sorted(args.original.glob("HuWa000n-*.prj"))):
            if project.stem.endswith("_corrected"):
                continue
            with (args.corrected/"Correction_Log.csv").open() as stream:
                records = [(r["group"], float(r["raw_energy_eV"]), float(r["raw_energy_eV"]))
                           for r in csv.DictReader(stream) if r["project"] == project.stem.split("HuWa000n-")[1]]
            a, b = evaluate_project(project, args.corrected/(project.stem+"_corrected.prj"),
                                    records, args.output, args.steps, 2407+index, pdf)
            rows.extend(a)
            krows.extend(b)
    write_csv(args.output/"Energy_Trials.csv", rows)
    write_csv(args.output/"K_Space_Trials.csv", krows)
    summarize(rows, krows, args.output)

if __name__ == "__main__":
    main()
