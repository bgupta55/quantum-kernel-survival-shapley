# Pre-Registered Analysis Plan for IBM Quantum Hardware Experiments

**Study:** Feasibility, Noise Characterisation, and Shot-Complexity Validation on IBM Heron Hardware  
**Target Backend:** `ibm_fez` (IBM Heron r2, 156 qubits, fixed 3-qubit physical layout: `[110, 109, 118]`)  
**Date of Pre-Registration:** October 2026  
**Companion Documents:** `quantum_hw_expr.md`, `blueprint_v8.md` (§4.9, Fig. 10, Table 12, Prop. 3(e)).

---

## 1. Objectives & Hypotheses

1. **H0 (Calibration & Depolarising Factor $a$):**
   - Measure raw and readout-mitigated identity fidelity $\bar{P}_0^{RO}$ for Z (reps 2), ZZ-linear (reps 1), and ZZ-full (reps 2).
   - Define the effective depolarising retention factor $a = \frac{8\bar{P}_0^{RO} - 1}{7}$.
   - *Hypothesis:* $a_Z \approx 0.95\text{--}1.00$, $a_{ZZ\text{-lin}} \approx 0.85\text{--}0.95$, $a_{ZZ\text{-full}} \approx 0.60\text{--}0.90$ due to heavy-hex SWAP overhead.

2. **H1 (Kernel-Entry Fidelity):**
   - Compute compute-uncompute fidelity $\hat{K}(x_t, x_i) = \text{counts}["000"] / \text{shots}$ over 16 test patients $\times$ 10 anchors (160 pairs per map).
   - Evaluate raw RMSE, readout-mitigated RMSE (via inversion of $8 \times 8$ confusion matrix $M$), and depolarising-corrected RMSE $\tilde{K} = \text{clip}\left(\frac{\hat{K}^{RO} - (1-a)/8}{a}, 0, 1\right)$.
   - Perform OLS regression $\hat{K} = s \cdot K + c$ with cluster bootstrap over patients (2,000 resamples).
   - *Hypothesis:* Z map error is shot-noise limited ($s \approx a_Z \approx 1.0$, $c \approx 0$); ZZ maps exhibit attenuation ($s \approx a$, $c \approx (1-a)/8$).

3. **H2 (Risk-Ranking Agreement):**
   - Compute hardware risk scores $\hat{r}(x_t) = \sum_{i=1}^{10} \alpha'_i \hat{K}(x_t, x_i)$ vs simulated risk $r(x_t)$.
   - Evaluate Spearman rank correlation $\rho$, Kendall $\tau$, and affine relation $\hat{r} = A \cdot r + B$.
   - *Hypothesis:* Spearman $\rho \ge 0.90$ for Z and ZZ-lin, affine slope $A \approx a$.

4. **H3 (Hardware Shapley Attributions):**
   - Execute interventional Shapley attribution on hardware for 2 extreme test patients ($x_{\text{high}}, x_{\text{low}}$) with $|B|=2$ background points across 3 feature maps.
   - Verify algebraic efficiency residual: $|\sum_{j=1}^3 \hat{\phi}_j - (\hat{f}(x) - \hat{v}(\emptyset))| < 10^{-14}$.
   - Regress $\hat{\phi}$ on simulated $\phi$ through origin: test whether slope $\beta \approx a$ (Prop. 3(e)).
   - Check shot-noise standard deviation $\text{sd}(\hat{\phi}_j)$ via 8-batch resampling of 1,024 shots (128 shots/batch) against the Prop. 3(c) bound:
     $$\text{sd}(\hat{\phi}_j) \le \frac{1}{3} \frac{\|\alpha'\|_2}{\sqrt{128}}.$$

5. **H4 (Noise Floor vs Qubit Count $m \in \{3, 4, 5, 6\}$):**
   - Measure identity fidelity $\bar{P}_0^{RO}$ vs $m$ for Z (reps 2) and ZZ-full (reps 2).
   - *Hypothesis:* Z fidelity remains high ($> 0.85$); ZZ-full decays exponentially towards the random floor $2^{-m}$, demonstrating that entangling circuits lose signal with scaling.

6. **H5 (Noisy Simulator Comparison):**
   - Run `AerSimulator.from_backend(backend)` on the identical transpiled ISA circuits.

---

## 2. Statistical Analysis & Criteria

- **Cluster Bootstrap:** Resample test patients with replacement (2,000 resamples) for all kernel entry and risk ranking confidence intervals.
- **Attribution Metrics:** Report exact efficiency residual, linear slope through origin, top-1 feature agreement, and Kendall rank correlation over feature dimensions.
- **Reporting Policy:** Full raw and mitigated numbers reported without cherry-picking. All circuits and bitstrings deposited.
