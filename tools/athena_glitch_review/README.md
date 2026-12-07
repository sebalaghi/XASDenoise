# Athena Glitch Review

Review recurring glitches in legacy Demeter Athena absorption projects. The GUI
shows the original, PCHIP, and masked 1D convolutional autoencoder (CAE) traces
for the same approved windows in energy and in Larch AUTOBK k²χ(k). Export either
repair method to a new Athena project.

## Install and run

Python 3.11 or newer with Tk is required. Install the dependencies in this
directory. The Windows Python installer includes Tk by default.

```sh
python -m pip install -r requirements.txt
python gui.py
```

On Windows, `Launch_GUI.bat` starts the app after installation. Keep
`huwa_weights.json` next to `cae.py`. The app runs locally.

## Review and export

1. Open a `.prj`, choose a spectrum, and verify the comparison E₀.
2. **Find recurring candidates** scores local interpolation residuals using
   Isolation Forest. A candidate needs support on multiple scans. The detector
   excludes 25 eV around E₀. Inspect candidates and confirm any window you use.
3. Enter each interval as two ascending raw-energy bounds, or double-click a
   candidate to propose a window. Select **Apply intervals and preview** before
   changing spectra. The plot overlays the original and PCHIP. Selecting a
   compatible HuWa model adds masked CAE on the same intervals.
4. Choose **PCHIP** or **Masked CAE** under **Export method**, then export.
   The choice applies to all reviewed groups. The output preserves unmasked
   measured values, group settings, energy arrays, and names.

Use PCHIP as the default. It interpolates from neighboring points and supports
any compatible absorption group. The optional CAE weights were trained separately
for HuWa Co K, Cu K, Fe K and Pt L₃. The app matches the saved Athena element and
comparison E₀. For other projects, model transfer remains experimental even if the
element and edge agree. CAE needs an isolated mask of at most 10 consecutive
samples within a centered 64-point context. Each 64-point context can contain only the current mask. The preview
explains unsupported masks, and CAE export reports them before writing the file.

The GUI reads μ(E) groups in gzip-compressed or plain legacy Athena projects.
Comparison plots use a shared E₀ and each group's original normalization step.
Athena uses the saved project parameters when reopening the output.

## Benchmark

See [benchmark results](RESULTS.md) and [the comparison figure](comparison.svg).
The reconstruction test used 768 synthetic glitches on eight held-out HuWa scan
instances and identical known masks for both methods. On pooled trials PCHIP
left 10.1% of the injected error and masked CAE left 10.8%. For Pt L₃, PCHIP left
9.3% and masked CAE left 8.3%. These values measure reconstruction on synthetic
glitches. The candidate detector and real-glitch accuracy were outside that test.

To rerun on HuWa project files you already hold, see [benchmark instructions](BENCHMARK.md).
