# Preregistration — Phase VIII (Exit (b): dynamical geometry / quantum incidence)
**Scope label: 1+1 lattice with a MINIMAL quantum-geometry sector (bond
registers). No continuum gravity, no holography, no islands, no JT: the
geometry sector is the minimal quantum promotion of the incidence relation
(bond couplings) itself. Exit (b) of Proposition vi-unreachable ("dynamical
gravity / backreaction"), exploratory. Archived as Phase VIII; not merged.**

## 1. Two tiers, frozen
**Tier 1 (PROP + numerical verification) — semiclassical no-go.** Any
self-consistent c-number geometry (mean-field backreaction loop: profile
z_b = <Z~_b> determined jointly with the matter state) yields a matter state
IDENTICAL to the state prepared on the same profile imposed externally.
Hence every modular observable of the semiclassical solution is a functional
of an (effective) fixed background, and by Proposition vi-unreachable the
grade ceiling remains (ii): **semiclassical Exit (b) is closed by
construction.** Verification: converge the loop, re-prepare on the imposed
profile, require state infidelity 1 - |<psi_mf|psi_imp>| < 1e-10. [PROP+COMP]
**Tier 2 (COMP) — quantum geometry.** The last bullet: geometry as a quantum
register entangled with matter, where no c-number background functional exists.

## 2. Model (frozen)
Matter sites i = 1..N (mixed-field Ising, J = 1) interleaved with bond
registers b = 1..N-1 (qubits):
H = - Sum_b J (1 + g Z~_b) Z_b^L Z_b^R - h_x Sum_i X_i - h_z Sum_i Z_i
    - Omega Sum_b X~_b
Cell (h_x, h_z) = (1.5, 0.5) [Phase VII T2: gapped, non-integrable, cleanly
characterized]. N = 10 primary; N = 12 finite-size check at one grid point.
Ground state by exact sparse Lanczos (matrix-free). Seed 20260702.
Limits: Omega -> inf freezes geometry (classical flat); g -> 0 decouples.
The genuinely quantum-geometry regime is intermediate (g, Omega).

## 3. Object, metric, discriminators (frozen)
rho_A = matter-block reduced density matrix (geometry ALWAYS traced out),
centered blocks L_A in {2, 3, 4}; K_A = -log rho_A on support; GNS metric and
projector inherited from Phase VII DEV-5. Family F_spin-ext (identity + X, Z,
ZZ + first descendants XX, YY, ZZ-nnn) = the variational classical-background
impostor at first-descendant order (free per-site coefficients = arbitrary
inhomogeneous background).
- **Primary:** excess residual `Dr(g, Omega; L_A) = r_op(g) - r_op(0)` (same
  L_A, same Omega-independent baseline g = 0).
- **Co-primary (record-level; the Pikovski/BOS discipline: no verdict from a
  single-block single-time snapshot):** incidence-coherence gap on the nested
  chain A_1 c A_2 c A_3 (centered, L_A = 2, 3, 4):
  joint fit K_{A_k} ~ c_k + Sum_{x in A_k} beta_k(x) h_mu(x), with SHARED
  background couplings mu(x) (operator direction per site, normalized) and
  per-block free boost weights beta_k(x), solved by alternating least squares
  in the GNS metric (30 iterations, 5 restarts, best residual).
  `D_inc = r_joint - mean_k r_indep(A_k)`. A true background admits one shared
  mu(x); irreducible geometry dressing forces block-dependent effective
  backgrounds.
- r_spec co-corroborator as in Phase VII.

## 4. Grid, controls, teeth (frozen)
Grid: g in {0, 0.2, 0.4, 0.6} x Omega in {0.5, 1.0, 2.0, 4.0}.
- **C0 (g = 0):** floor and scatter baseline (5 replicas with perturbed Lanczos
  starts); sigma_0 = replica std of r_op and of D_inc.
- **C2 (classicalized):** mean-field profile z_b from the Tier-1 loop at each
  (g, Omega), imposed as c-number couplings; Dr_C2 and D_inc_C2 measure the
  classical-background share of the g-dependence. The CRACK content is the
  excess of the quantum values over C2.
- **FOIL x2 (teeth on the projector):** string X Z..Z X and fixed-seed random
  GUE Hermitian, gamma = 0.5; pass iff D_foil >= 5 * max(floor_r, r_base) in
  every cell.
- **Positive control (teeth on D_inc):** hand-entangled state
  Prod_b exp(i pi/8 Z_b^L Z~_b) |gs(g=0)>: matter-geometry entanglement by
  construction; must give D_inc > 10 * sigma_0. Without both teeth, no null.
```
theta_8 := max( Dr_C2 + 10 * sigma_0 , 1e-3 )        (per (g, Omega) cell)
theta_inc := max( D_inc_C2 + 10 * sigma_0(D_inc) , 1e-3 )
```

## 5. Decision rule (SYMMETRIC, frozen)
Per (g, Omega) cell (Tier 2):
- **COLLAPSE(b):** ci_hi(Dr) <= theta_8 AND ci_hi(D_inc) <= theta_inc for all
  g > 0 cells => matter-geometry entanglement is absorbable into an effective
  classical background at this order; the enclosure extends to quantum
  geometry; the program's negative closes with the Exit-(b) axis surveyed.
- **CRACK(b):** ci_lo(Dr) > theta_8 AND ci_lo(D_inc) > theta_inc in >= 2 cells,
  with **g-tracking** (leading excess consistent with growth in g at fixed
  Omega; perturbative expectation ~ g^2) AND r_spec corroboration AND teeth
  intact => first grade-(i)-candidate: orientation attributable to the quantum
  incidence relation itself. Graded (i)-candidate/exploratory-window, NEVER
  (i)-established (window honesty below).
- **MARGINAL:** otherwise; per-cell table.
Uncertainty: Lanczos-replica + block bootstrap, 68% CI, n_boot 400.

## 6. Window honesty and pre-commitment
N = 10, L_A <= 4 is a short exploratory window (no continuum claim); the N = 12
check gates gross finite-size artifacts only. Any positive is a candidate for
the local-hardware campaign (N = 14-16), preregistered separately. Controls and
teeth first; thresholds frozen from them; both verdicts publishable; deviations
appended to section 7 only; sections 1-6 hash-frozen below.

<!-- ===== HASH BOUNDARY (sections 1-6 frozen above; SHA-256 of the frozen block above the HASH BOUNDARY, reproducible via the runner) ===== -->
**SHA-256(§1-§6) = 1843258fb86d8dca279bd0a6f294f2d5fbdde722f27d5a768c774f11e8dfd9dd**

## 7. Deviation log (post-freeze; append-only)
*(none at freeze)*

**DEV-1(VIII) (2026-07-03) — Single-time blindness [PROP]; discriminator moved
to the time record.**
*Discovery (calibration stage, before any target verdict was read).* For any
state rho and any dephasing channel Delta_g acting on the geometry register,
Tr_g(Delta_g(rho)) = Tr_g(rho) identically. Hence EVERY single-time matter-block
observable — including K_A, r_op, Dr and D_inc as frozen — is invariant under
classicalization of the geometry register: the frozen Tier-2 discriminators
measure correlation with a geometry-valued environment, quantum or classical
alike, and their grade ceiling is (ii) BY CONSTRUCTION. This is the
Bonder-Okon-Sudarsky critique of single-time reduced-state signatures,
reproduced inside our own instrument; the project's record-level principle
applies with full force. Numerical verification of the identity is added to
the controls (machine-precision check).
*Resolution (question and symmetry unchanged).* (a) Dr and D_inc are DEMOTED to
grade-(ii) diagnostics (correlation structure). (b) The grade-(i)-candidate
channel is the TIME RECORD: common local quench (h_x -> h_x + 0.05 at t=0);
branch Q = unitary joint evolution; branch Cl = identical evolution after
dephasing the central geometry bond at t=0 (classical-geometry twin; the
minimal classicalization probe). Record divergence R(t) = (1/2)||rho_A^Q(t) -
rho_A^Cl(t)||_1 on the central L_A = 4 block, t in {0.5, 1, 2, 4}.
(c) Record reducibility: the shared-direction ALS is applied ACROSS THE RECORD
(shared background direction mu(x), per-time weights beta_t(x)):
D_hist = r_joint(record) - mean_t r_indep(t) for the Q branch. A record that
one effective time-dependent background fits is a history functional and
remains grade (ii) (Phase VI principle).
(d) Decision rule (symmetric): theta_R := max(10 * R_noise(g=0), 1e-3);
theta_hist := max(D_hist(g=0) + 10*sigma, 1e-3).
COLLAPSE(b): R(t) <= theta_R for all cells (record classicalizable), OR
R > theta_R but D_hist <= theta_hist (record = history functional; reduces).
CRACK(b)-candidate: R > theta_R with g-growth AND D_hist > theta_hist AND
r_spec corroboration. Teeth: at g = 0, R(t) = 0 identically (decoupled
control); a nonzero R at g > 0 is the positive control of the record channel.
(e) Foils for the projector are computed on the g = 0 baseline state (the
conditioning-correct cell; the smoke run's g = 0.4 foil cell is discarded as
calibration).

**DEV-2(VIII) (2026-07-03) — Record-channel compute deviation (memory).**
The Krylov exponential allocates an O(2^{2N-1} * m) basis; at N=10, m=25 this
is ~210 MB per step and thrashes. Faithful compute-only fixes: m=12 (accurate
for the frozen dt), record step dt=0.5, and the record grid reduced to the
g-ladder {0.2,0.4,0.6} at Omega=1 plus the g=0 decoupled control (the cells
that decide g-tracking and the teeth). The Omega-variation record cells and
N=12 record check are deferred to the preregistered local-hardware campaign
(N=14-16). Single-time grid, Tier-1, controls, and N=12 single-time check are
unaffected and complete.
