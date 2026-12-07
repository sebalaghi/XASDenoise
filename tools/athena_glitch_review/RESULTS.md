# Controlled CAE results for the HuWa Athena projects

Each percentage is the median across trials of the remaining masked-region
absorption RMSE divided by the RMSE of the synthetic glitch before repair.
A lower value means a closer match to the original measured signal.

| Edge | PCHIP | Masked CAE |
|---|---:|---:|
| Co K | 9.4% | 10.8% |
| Cu K | 11.2% | 13.1% |
| Fe K | 10.7% | 11.8% |
| Pt L3 | 9.3% | 8.3% |
| Pooled | 10.1% | 10.8% |

For the 128 AUTOBK test draws, pooled median RMSE in k²χ(k) for k ≥ 2 Å⁻¹
was 0.03674 Å⁻² before correction, 0.00181 Å⁻² for PCHIP,
0.00333 Å⁻² for masked CAE and 0.01990 Å⁻² for whole-patch CAE.
Pooling combines XANES and EXAFS draws. Use the stratified Summary.csv
for direct comparisons within a region. For broad EXAFS-only glitches,
masked CAE and PCHIP had median residual fractions of 14.3% and 14.8%,
respectively. This difference is descriptive, based on the same eight
held-out scans and partially overlapping windows.

The comparison supports local PCHIP as the pooled baseline for this group of
synthetic glitches. Masked CAE gave smaller median error on Pt L3. Replacing
whole patches with the CAE output increased k-space error relative to
repairing within the injected mask. These outcomes apply to this model,
waveform family, data split and known masks. They do not validate corrections
of real glitches or an automatic glitch detector.
