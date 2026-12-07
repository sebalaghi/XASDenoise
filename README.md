# XASDenoise

Python tools for denoising and preprocessing X-ray absorption spectroscopy
(XAS) data. This repository includes the XASDenoise research package and a
standalone desktop application for reviewing glitches in Athena projects.

## Athena Glitch Review

Open a legacy Athena `.prj`, review instrument-fixed glitch candidates, and
compare **PCHIP** and a **masked 1D convolutional autoencoder** on the same
repair windows. The GUI overlays the original and repaired traces in energy
and k-space and exports the selected method to a new project.

[GUI setup and usage](tools/athena_glitch_review/README.md) ·
[Benchmark protocol](tools/athena_glitch_review/BENCHMARK.md) ·
[Results](tools/athena_glitch_review/RESULTS.md)

From a local checkout, start the GUI with Python 3.11+ and Tk.

```sh
cd tools/athena_glitch_review
python -m pip install -r requirements.txt
python gui.py
```

Windows users can launch `Launch_GUI.bat` after installing the dependencies.

### PCHIP and CAE on HuWa scans

![Median error remaining after PCHIP and masked CAE, by absorption edge](tools/athena_glitch_review/comparison.svg)

On **768 synthetic glitches across eight held-out HuWa scan instances**, PCHIP
left **10.1%** of the injected RMSE and masked CAE left **10.8%**. The Pt L₃
subset favored masked CAE (**8.3%** versus **9.3%** for PCHIP). Both methods
used the same known repair masks. The GUI defaults to PCHIP. The bundled
Co K, Cu K, Fe K and Pt L₃ CAE weights are specific to the HuWa benchmark.

## XASDenoise research package

The Python package uses stationarity warping to address spectral
non-stationarity and provides Gaussian-process and convolutional-autoencoder
methods for denoising. The [examples](examples/) cover preprocessing,
Gaussian-process regression, training an autoencoder, and time-resolved XAS.

Install the package from the repository root with `python -m pip install -e .`.
See [package requirements](requirements.txt) for dependencies and
[example data](examples/data/) for sample inputs.

## License and upstream

Distributed under the [MIT License](LICENSE). The research package originates
from [tomasaidukas/XASDenoise](https://github.com/tomasaidukas/XASDenoise).
