# Athena Glitch Review

A desktop interface for reviewing narrow spectral artifacts in Demeter Athena
text-format projects, including gzip-compressed .prj files. Python 3.11 or newer
and Tk are required. The Windows Python installer includes Tk by default.

```sh
python -m pip install -r requirements.txt
python gui.py
```

On Windows you can then double-click Launch_GUI.bat.

1. Open a project and verify the comparison E₀. It defaults to a foil group
   when one is present and is used only for the comparison plot and edge guard.
2. Find recurring candidates. Isolation Forest scores unsigned local anomalies
   via signed neighboring interpolation residuals. The recurrence filter
   requires spatial agreement on the recorded energy axis. The detector skips
   the 25 eV region around the comparison edge.
3. Review each candidate against the measured trace. Double-click a candidate
   to propose an interval for the selected spectrum. Edit the raw-energy bounds
   as needed and click Apply intervals and preview. Apply changes before
   switching spectra. Windows at the start or end require valid anchors on both sides.
4. Export to a new project file. The export only replaces measured absorption
   values within approved intervals using local shape-preserving cubic
   interpolation. Original settings, names, energy points and other groups remain.

The k-space comparison uses Larch AUTOBK and a fixed E₀ and original normalization
step for each before/after pair. It is a diagnostic reprocessing using common
comparison settings. Athena will use the saved parameters when the project opens.
The detector proposes locations for review and has no emission-line classifier.
A recurrent feature may be real sample structure, especially in closely related
samples. Confirm suspected artifacts against a matching I₀ or blank where available.
Interpolated points are estimates. Review broad masks and exclude or remeasure
affected ranges before using them to support structural claims.

The app supports legacy text-format Athena μ(E) groups. It does not import Artemis
projects, JSON Athena projects, or arbitrary CSV files.
