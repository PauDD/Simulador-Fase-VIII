# Phase VIII — Exit (b): dynamical geometry as quantum incidence: write-up
**Scope label: 1+1 lattice with a minimal quantum-geometry sector (bond
registers). No continuum gravity, no holography, no islands, no JT — the
geometry sector is the minimal quantum promotion of the incidence relation (the
bond couplings) itself. Exit (b) of Proposition vi-unreachable, exploratory
window. Archived as Phase VIII; not merged.**

**The last bullet.** Phases VII/VII-b closed the coupling axis (certified
COLLAPSE). Proposition vi-unreachable names two ways a genuine grade-(i) arrow
could arise: strong coupling (spent) and dynamical gravity/backreaction. Phase
VIII probes the second in its minimal form: promote the incidence relation —
the bond couplings J(1+g·Z~_b) — to quantum registers entangled with matter,
and ask whether the matter modular structure acquires orientation irreducible to
a background functional.

**Tier 1 (semiclassical no-go), [PROP+COMP].** Any self-consistent c-number
geometry reproduces the matter state of the externally-imposed profile to
machine precision (infidelity 5e-15): semiclassical backreaction is a background
functional and stays grade (ii) by Prop. vi-unreachable. Closed by construction.

**The theorem the instrument taught us, [PROP] (DEV-1(VIII)).** Tr_g∘Delta_g =
Tr_g: dephasing the geometry register leaves every matter reduced density matrix
unchanged (verified to 1e-15). So every single-time discriminator — including
the preregistered Dr and D_inc — is blind to the quantum-vs-classical-geometry
distinction: grade-(ii) by construction. This is Bonder–Okon–Sudarsky's critique
of Pikovski-type single-time signatures, reproduced inside our own apparatus.
The resolution is the project's founding principle: the signature lives in the
time RECORD, never in a single-time reduced matrix. The single-time grid was run
and is uniformly MARGINAL, exactly as the theorem demands.

**Record layer (deciding), [COMP].** Common quench; quantum branch vs a
classical-geometry twin (central bond dephased at t=0); record divergence R(t)
on the central block and history-reducibility D_hist (shared-background ALS
across the record). Teeth pass (R≡0 at g=0; entangler positive control above
10σ). As g grows, R grows ~g² (0.010→0.034→0.062: the record genuinely diverges
from the classical twin — the channel has teeth), while D_hist shrinks
(0.030→0.011→0.0035: the record becomes more reducible to one effective
time-dependent background).

**Verdict: COLLAPSE(b).** The modular record is classicalizable (weak g) or a
history functional (stronger g); it reduces to a functional of the effective
dynamical background. Grade ceiling (ii) survives Exit (b); no grade-(i) arrow.
The result echoes Phase VII exactly — stronger coupling, more reducible — now on
the dynamical-geometry axis. Grades: Tier-1 PROP+COMP; blindness PROP+COMP;
record numbers COMP; the reading HEU. Honest window: N=10, L_A≤4, Omega=1 ladder;
the Omega-variation and N=14–16 record cells are the preregistered local-hardware
falsifier. As frozen, both surveyed exits return a symmetric, certified-or-
consistent negative: the enclosure holds.

---

## Addendum — the preregistered falsifier ran: N=14 local-hardware campaign

**Scope label: same minimal quantum-geometry sector; N=14 (Q=27, dim 2^27),
full (g,Omega) record sweep. Campaign preregistered as DEV-2(VIII); thresholds
recalibrated from the N=14 g=0 controls at runtime; the archived N=10 result is
the finite-size reference. Executed on independent local hardware (RTX 4070 Ti
SUPER, WSL2; GPU float32 record pipeline, validated against the CPU float64
instrument on the archived N=10 cell).**

**What the falsifier asked.** Phase VIII's honest window left one declared
escape: if the history-irreducibility D_hist were to grow with g or with N in
the larger window, CRACK(b) would reopen. The campaign ran the full ladder
g in {0.2,0.4,0.6} x Omega in {0.5,1,2,4} plus a g=0 decoupled control at every
Omega (16 record cells), N=14.

**Result: COLLAPSE(b) in all 12 g>0 cells — the falsifier reinforces, not
reopens. [COMP]**

Finite-size stability of the deciding trend (D_hist at Omega=1):

| g   | N=10   | N=14   |
|-----|--------|--------|
| 0.2 | 0.0303 | 0.0351 |
| 0.4 | 0.0111 | 0.0113 |
| 0.6 | 0.0035 | 0.0030 |

No finite-size drift: D_hist decreases monotonically with g at both sizes, with
values essentially unchanged. The CRACK(b) scenario (D_hist growing or
stabilizing high with N) does not occur.

The Omega sweep (new at N=14) repeats the pattern on every ladder. At Omega=4,
g=0.6 the record divergence reaches R_max = 0.2225 — 220x the R threshold; the
record channel is loudly alive — while D_hist = 0.0218 stays 5x below
theta_hist = 0.1057. At every fixed Omega, D_hist decreases with g. The faster
the register and the stronger the coupling, the MORE the record reduces to a
single effective time-dependent background. The history-functional signature is
robust across the surveyed (g,Omega) plane.

Health: blindness verified at N=14 (blind0 <= 2e-7, float32 pipeline); all four
g=0 controls give R identically 0 and identical D_hist = 0.10574 (the same
decoupled matter state — internal consistency, and the origin of theta_hist);
GPU memory bounded (~0.5 GB/cell) throughout; wall-clock 2h25.

**Epistemic upgrade [COMP + HEU].** The Phase VIII verdict's honest window is
now materially wider: COLLAPSE(b) holds at N=10 and N=14, across a 4x wider
Omega range, with the deciding trend size-stable. The grade-(ii) ceiling
survives Exit (b) with evidence of finite-size stability; the program's
symmetric negative — Exit (a) certified, Exit (b) doubly corroborated — stands.
What remains genuinely open is unchanged in kind, not in weight: the continuum
type III_1 limit, and physics beyond the minimal incidence sector.
