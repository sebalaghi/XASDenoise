# XASDenoise

Python methods for denoising and preprocessing X-ray absorption spectroscopy
(XAS) data. The research package includes stationarity warping, Gaussian
processes and convolutional autoencoders.

## Athena Glitch Review

The desktop workflow identifies recurring artifact candidates, reviews repair
windows and compares local PCHIP interpolation with a masked 1D convolutional
autoencoder. The viewer overlays repairs in energy and k-space and exports
the chosen result as an Athena project.

[Method, installation and local training](tools/athena_glitch_review/README.md)

```sh
cd tools/athena_glitch_review
python -m pip install -r requirements.txt
python gui.py
```

The Athena workflow ships source code and documentation. Run it locally with
your own files, and train or load compatible CAE weights outside the repository.

## Research package

Install the research package from the repository root with
`python -m pip install -e .`. See [requirements](requirements.txt) and
[examples](examples/) for the existing upstream workflows.

Distributed under the [MIT License](LICENSE). Research package upstream:
[tomasaidukas/XASDenoise](https://github.com/tomasaidukas/XASDenoise).
