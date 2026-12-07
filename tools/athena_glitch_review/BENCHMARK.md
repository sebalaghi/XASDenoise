# HuWa controlled 1D convolutional autoencoder benchmark

Four independent models were trained, one per Athena project. HuWa-0003 and
HuWa-0006 were held out for Co, Cu and Fe. HuWa-0002 and HuWa-0006
were held out for Pt. Foils were excluded. Training used the
other three sample scans for Co, Cu and Fe and the other four for Pt.
No window from a held-out scan entered model training. The seed was fixed for
each edge, with the run starting at 2407. There was no held-out tuning.

## What was measured

We excluded 64-point windows that intersected previously identified real
glitches, as recorded in the supplied correction table and the original versus
corrected PRJ differences. The original measured signal in the remaining
windows served as the reference before synthetic injection. It still includes
ordinary experimental noise and may contain unidentified artifacts. Samples on
the native acquisition grid were kept intact. Window widths are in points.

Synthetic unipolar and bipolar spikes had widths of 1–3 or 6–10 points and
peak-scale factors drawn uniformly from 5 to 16 times the robust local
first-difference scale. XANES window centers were selected between
E₀ − 20 eV and E₀ + 30 eV. EXAFS centers were selected above E₀ + 55 eV.
The geometric envelope, shape, sign, width and center were varied. The split
yielded 24 draws per scan, region and width class, 768 in total. Windows can
overlap and draws from the same scan are correlated. Interpret the results as
descriptive and keep in mind that there were eight independently held-out scans.

## Model and baselines

The CAE receives the corrupted absorption and the known synthetic mask as
two channels. Two strided convolutions compress 64 samples to a 16 × 2
bottleneck. Two nearest-neighbor upsampling stages and convolutional layers
decode the waveform. Each edge uses 900 Adam updates on batches of 48 random
patches. The objective mixes masked-weighted Huber loss and first-difference
Huber loss. The reference level and scale are derived from unmasked input
values. The code implements the 1D layers and gradient updates with NumPy.
Each NPZ contains the six trained layers' weights and biases.

- PCHIP reconstructs from up to three measured anchors on either side.
- Masked CAE writes the model values only into the supplied mask.
- Full-patch CAE replaces the whole 64-point patch using the same model output.
  The two CAE variants therefore have identical error inside the injected mask.
- The uncorrected input sets the reference level for injected error.

The mask is known to both repair methods. This tests reconstruction under
controlled conditions. It does not evaluate detection sensitivity or
specificity. The unmasked-context metric covers the intact part of the test
patch. For k-space, the first four prespecified draws per condition were
inserted back into full scans and processed with Larch AUTOBK (128 draws).
Each before/after pair uses the same edge energy and reference normalization
step. Existing artifacts elsewhere in each scan are shared by all methods.

## Reproduce

From the experiment directory, keep the original PRJs in `upload/` and extract
the earlier corrected-project ZIP into `results/`. Then run:

```sh
python -m pip install -r tools/athena_glitch_review/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/athena_glitch_review/benchmark.py
```

On Windows PowerShell, set `$env:OPENBLAS_NUM_THREADS = "1"` and
`$env:OMP_NUM_THREADS = "1"` before launching Python. You can also pass
`--original`, `--corrected` and `--output` to select other folders.
The benchmark does not edit either set of Athena projects.
