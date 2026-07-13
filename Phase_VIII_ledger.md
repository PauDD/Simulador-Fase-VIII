# Phase VIII — Epistemic ledger (Exit (b): dynamical geometry / quantum incidence)
**Scope label:** 1+1 lattice with a MINIMAL quantum-geometry sector (bond
registers). No continuum gravity, no holography, no islands, no JT. Exit (b) of
Prop. vi-unreachable ("dynamical gravity / backreaction"), exploratory window.
Archived as Phase VIII; not merged into prior corpus.
**Prereg:** SHA-256(§1–§6) = `1843258f...d9dd`, verified before/after every §7
append. Deviations DEV-1…DEV-2(VIII), append-only.

## 1. Tier 1 — semiclassical no-go — [PROP + COMP]
Any self-consistent c-number geometry (mean-field backreaction loop) yields a
matter state **identical** to the state prepared on the same profile imposed
externally: verified across the grid to machine precision
(max state infidelity = 5.1e-15). Hence every modular observable of a
semiclassical solution is a functional of an effective fixed background, and by
Prop. vi-unreachable the grade ceiling stays (ii): **semiclassical Exit (b) is
closed by construction.** [PROP], numerically confirmed [COMP].

## 2. The single-time blindness theorem — [PROP], DEV-1(VIII)
`Tr_g ∘ Delta_g = Tr_g` for any geometry-register dephasing `Delta_g`
(verified `||rho_A^cl(0) − rho_A^Q(0)|| ≈ 1e-15`). Therefore every single-time
matter-block observable — K_A, r_op, and the frozen Dr, D_inc — is invariant
under classicalization of geometry: **its grade ceiling is (ii) by
construction.** This is the Bonder–Okon–Sudarsky critique of single-time
reduced-state signatures, reproduced inside our own instrument. The frozen
single-time discriminators are demoted to grade-(ii) diagnostics; the
grade-(i)-candidate channel is the **time record** (the project's core
principle: the signature lives at the level of the record, never in a
single-time reduced matrix).

## 3. Single-time diagnostic layer (grade (ii)) — [COMP]
16-cell grid (g∈{0,0.2,0.4,0.6}×Om∈{0.5,1,2,4}). The raw block residual r_op
rises strongly with g (Dr up to ~0.15), **but** the classicalized twin (C2,
mean-field profile imposed) reproduces it: the excess over C2 is
`Dr − Dr_C2 ≈ Dr` only because `Dr_C2 ≈ 0` — i.e. essentially all the g-response
is single-time-visible correlation that a classical inhomogeneous background
also produces. D_inc even goes negative (the quantum chain is MORE
background-fittable than g=0). Every cell: **MARGINAL** — as it must be, being
grade-(ii)-blind by §2. Recorded, not read as a verdict.

## 4. Record layer (the deciding layer) — [COMP]
Common quench (h_x → h_x+0.05); quantum branch vs classical-geometry twin
(central bond dephased at t=0); record divergence R(t) on the central L_A=4
block; history-reducibility D_hist (shared-background ALS across the record).
Teeth: g=0 gives R≡0 (decoupled control, R_max=0.0014 noise); entangler
positive control D_inc = 0.031 > 10σ. **Both teeth PASS.**

| (g,Om) | R_max | D_hist | theta_R | theta_hist | verdict |
|---|---|---|---|---|---|
| (0.2,1) | 0.0098 | 0.0303 | 0.0139 | 0.107 | COLLAPSE(b)[record-classicalizable] |
| (0.4,1) | 0.0343 | 0.0113 | 0.0139 | 0.107 | COLLAPSE(b)[history-functional] |
| (0.6,1) | 0.0618 | 0.0035 | 0.0139 | 0.107 | COLLAPSE(b)[history-functional] |

**Structural signature [COMP]:** as g grows, R **grows** (~g²: 0.010→0.034→
0.062 — the record genuinely diverges from the classical twin, the channel has
teeth) while D_hist **shrinks** (0.030→0.011→0.0035 — the record becomes MORE
reducible to a single effective time-dependent background). The record is a
history functional, more so at stronger coupling.

## 5. Verdict — [COMP]; interpretation [HEU]
**COLLAPSE(b).** At this order and window, matter–geometry entanglement is
either classicalizable (weak g) or a history functional (stronger g): the
modular record reduces to a functional of the (effective, dynamical) background.
The grade ceiling (ii) survives Exit (b); no grade-(i) arrow is found.
This echoes Phase VII/VII-b exactly (stronger coupling → more reducible), now
on the dynamical-geometry axis. **[HEU]:** the enclosure holds on both surveyed
exits; a genuine grade-(i) arrow, if it exists, is not reached by minimal
quantum incidence at N=10 — it would require either the deferred Omega/large-N
window or physics beyond this minimal sector.

## 6. Window honesty & on the horizon — [HEU]
N=10, L_A≤4, g≤0.6, Omega=1 record ladder is a short exploratory window; no
continuum or thermodynamic-limit claim. The Omega-variation record cells and
the N=12 record check are deferred to the preregistered local-hardware campaign
(N=14–16; DEV-2(VIII)), the natural falsifier: a D_hist that grows with g or N
there would reopen CRACK(b). As frozen, the last bullet is spent and the
program's negative closes symmetrically across Exits (a) and (b).

## 7. The falsifier ran: N=14 campaign (DEV-2(VIII)) — [COMP]
Preregistered local-hardware campaign, N=14 (dim 2^27), full record sweep
g in {0.2,0.4,0.6} x Omega in {0.5,1,2,4} + g=0 control per Omega; thresholds
recalibrated from N=14 controls (theta_R = 1e-3 floor, theta_hist = 0.10574
from the four identical g=0 controls); GPU float32 record pipeline validated
against the CPU float64 instrument on the archived N=10 cell (R_max and D_hist
reproduced to 3 decimals).

| (g,Om) | R_max | D_hist | | (g,Om) | R_max | D_hist |
|---|---|---|---|---|---|---|
| (0.2,0.5) | 0.0114 | 0.0306 | | (0.2,2) | 0.0236 | 0.0448 |
| (0.4,0.5) | 0.0335 | 0.0072 | | (0.4,2) | 0.0724 | 0.0227 |
| (0.6,0.5) | 0.0518 | 0.0008 | | (0.6,2) | 0.1072 | 0.0133 |
| (0.2,1)   | 0.0097 | 0.0351 | | (0.2,4) | 0.0419 | 0.0565 |
| (0.4,1)   | 0.0339 | 0.0113 | | (0.4,4) | 0.1373 | 0.0328 |
| (0.6,1)   | 0.0608 | 0.0030 | | (0.6,4) | 0.2225 | 0.0218 |

All 12 g>0 cells: COLLAPSE(b)[history-functional]. Finite-size check
(Omega=1): D_hist(g) = (0.035, 0.011, 0.003) at N=14 vs (0.030, 0.011, 0.0035)
at N=10 — no drift; the deciding trend is size-stable. Omega sweep: at every
fixed Omega, D_hist decreases with g; even where R_max is 220x its threshold
(Omega=4, g=0.6) the record stays 5x below theta_hist. Blindness holds at N=14
(blind0 <= 2e-7). The declared CRACK(b) reopening (D_hist growing with g or N)
does not occur: **the falsifier reinforces COLLAPSE(b)**. Grade: numbers COMP;
"size-stable history-functional" reading HEU. Section 6's horizon is updated
accordingly: the N=14/Omega window is spent; what remains open is the continuum
type III_1 limit and physics beyond the minimal sector.
