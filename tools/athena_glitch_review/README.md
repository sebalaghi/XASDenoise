# Athena Glitch Review

Review localized artifacts in legacy Demeter Athena absorption projects. The GUI
shows the measured trace and repairs in energy and k-space. All processing is
local. Data, spectra, figures, results, and trained weights are supplied by the
operator and kept outside the repository.

## Install

Use Python 3.11 or newer with Tk. From this directory:

```sh
python -m pip install -r requirements.txt
python gui.py
```

On Windows, run `Launch_GUI.bat` after installing the dependencies.

## Detect, review and export

1. Open a gzip-compressed or plain legacy Athena `.prj`. Select a group and
   check comparison E₀.
2. Select **Find recurring candidates**. For each interior sample, the
   detector subtracts the linear prediction from its two neighbors on the
   native energy grid. It uses a median absolute deviation scale and an
   Isolation Forest fitted to neighboring residuals. It filters detections
   near E₀ and searches for coincident candidates across groups. Recurrence
   alone cannot distinguish an instrument artifact from genuine structure.
3. Review each candidate against the measured trace and, where available,
   an incident-beam or blank measurement. Enter each approved interval as two
   ascending raw-energy bounds, then apply the intervals before switching
   groups. The GUI overlays the original and PCHIP. Loading a compatible
   local CAE `.npz` also overlays masked CAE on the same intervals.
4. Choose **PCHIP** or **Masked CAE** and export a new project. Unmasked
   measured values, energy coordinates, group names and Athena settings are
   preserved. k-space previews use Larch AUTOBK, a fixed comparison E₀,
   and the original normalization step for all traces in a group.

## Repair methods

**PCHIP** fits a shape-preserving cubic interpolant through up to three
measured anchors on either side of each approved mask and replaces only its
interior samples. The interval needs usable anchors on both sides.

**Masked CAE** uses a two-channel input of absorption and a binary repair
mask. Two strided convolutions compress each 64-point patch to a 16 × 2
bottleneck. Two nearest-neighbor upsampling stages and convolutional layers
reconstruct the waveform. The GUI replaces only the approved masked points.
Use a compatible model trained on the same edge and a comparable acquisition
grid. The current model handles isolated windows of up to ten consecutive
samples. A 64-point context must fit around the mask and may contain only
that mask. Unsupported windows produce a validation message.

## Train and validate locally

Prepare a private NumPy `.npy` array with shape `(N, 64)` containing clean,
contiguous, native-grid absorption windows from the training scans. Use
separate scans for validation, and keep both inputs and outputs outside the
repository.

```sh
python train_cae.py /path/to/clean_windows.npy /path/to/local_weights.npz
```

Training injects randomized unipolar and bipolar spikes of 1–3 or 6–10 points.
It standardizes level and scale using only the unmasked samples and optimizes
a masked-weighted Huber loss plus a first-difference Huber term with Adam.
For validation, inject synthetic glitches into windows from held-out scans,
give the same masks to both methods, and report masked-region reconstruction
error and the effect on k²χ(k). Report detector performance separately because
reconstruction with a known mask does not measure candidate detection.
