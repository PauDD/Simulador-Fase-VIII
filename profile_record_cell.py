#!/usr/bin/env python3
# =====================================================================
#  profile_record_cell.py  —  per-call timing of ONE record cell.
#
#  Replicates run_record's inner loop for a single (g,Om) cell, wrapping
#  every call with a GPU-synchronized timer so the bottleneck is explicit.
#  cupy is asynchronous: without synchronize() the numbers are meaningless,
#  so we sync before AND after every timed section.
#
#  Usage:
#     python profile_record_cell.py --gpu            # N=14, cell (0.4,1.0)
#     python profile_record_cell.py --gpu --g 0.2 --om 0.5
#     python profile_record_cell.py                  # CPU (small N recommended)
#     python profile_record_cell.py --n 10           # override N
# =====================================================================
import sys, time, argparse
import numpy as np
sys.path.insert(0, ".")
import run_phaseVIII_N14 as R
import phase_viii_quantum_incidence as v8

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--g", type=float, default=0.4)
ap.add_argument("--om", type=float, default=1.0)
args = ap.parse_args()

N = args.n if args.n else R.N_PRIM
g, Om = args.g, args.om
be = R.Backend(args.gpu); R._BE = be
xp = be.xp

def sync():
    if be.gpu:
        import cupy as cp
        cp.cuda.Stream.null.synchronize()

LOG = []
def timed(label, fn, *a, **k):
    sync(); t = time.perf_counter()
    r = fn(*a, **k)
    sync(); dt = time.perf_counter() - t
    LOG.append((label, dt))
    print(f"  [{dt:9.3f} s]  {label}", flush=True)
    return r

print(f"=== PROFILE record cell N={N} (g={g}, Om={Om}) gpu={be.gpu} ===", flush=True)
sp = v8.blocks_sites(N); LAr = R.BLOCKS[-1]; sites_r = sp[LAr]
bond = N // 2 - 1
rng = np.random.default_rng(R.SEED)

# --- raw matvec micro-timing (reference; complex64 on GPU) ---
mv0, dim, _ = R.make_mv(N, g, Om, R.HX + R.DHX, xp)
vtmp = xp.asarray(np.random.default_rng(0).normal(size=dim).astype(
    np.complex64 if be.gpu else np.complex128))
for _ in range(2): vtmp = mv0(vtmp)  # warm-up
sync(); t = time.perf_counter(); REP = 10
for _ in range(REP): vtmp = mv0(vtmp)
sync(); mvms = 1000 * (time.perf_counter() - t) / REP
print(f"  [ref] complex matvec: {mvms:.1f} ms/matvec", flush=True)
del vtmp, mv0; be.free()

# --- one cell, per-call ---
psi0, _ = timed("ground_state (GPU Lanczos f32)", R.gs_dispatch, N, g, Om)
brs      = timed("dephase_branches (CPU)", v8.dephase_branches, psi0, N, bond)
rho_cl0  = timed("blindness: rho_cl0 (branch matter_rho x2)",
                 lambda: sum(p * R.matter_rho_xp(xp.asarray(pz), N, sites_r, xp, be)
                             for p, pz in brs))
_        = timed("blindness: rho_Q0 (matter_rho x1)",
                 lambda: R.matter_rho_xp(xp.asarray(psi0.astype(complex)), N, sites_r, xp, be))
mv, dim, Dq = timed("make_mv (D on GPU)", R.make_mv, N, g, Om, R.HX + R.DHX, xp)
Emin, Emax  = timed("analytic_bounds (0 matvec)", R.analytic_bounds, N, Om, R.HX + R.DHX, Dq)

def a_of(Em, EM): return (EM - Em) / 2.0
print(f"  (spectral half-range a={a_of(Emin,Emax):.1f}; K(t)=a*t+80 Chebyshev terms)")

rhoQ = {}; rhoQ_blocks = {LA: {} for LA in R.BLOCKS}
vQ = xp.asarray(psi0.astype(complex)); t_prev = 0.0
for t in R.TQ_LIST:
    Kt = int(a_of(Emin, Emax) * (t - t_prev)) + 80
    vQ = timed(f"cheb_evolve psiQ  0->{t} step (~{Kt} matvecs, incremental)",
               R.cheb_evolve, mv, vQ, t - t_prev, Emin, Emax, xp); t_prev = t
    for LA in R.BLOCKS:
        rhoQ_blocks[LA][t] = timed(f"    matter_rho_xp LA={LA} t={t}",
                                   R.matter_rho_xp, vQ, N, sp[LA], xp, be)
    rhoQ[t] = rhoQ_blocks[LAr][t]
    timed(f"    gns_project t={t}", v8.gns_project, rhoQ[t], v8.fam_spin(LAr))
del vQ; be.free()

rhoCl = {t: 0.0 for t in R.TQ_LIST}
for bi, (p, pz) in enumerate(brs):
    vz = xp.asarray(pz.astype(complex)); t_prev = 0.0
    for t in R.TQ_LIST:
        Kt = int(a_of(Emin, Emax) * (t - t_prev)) + 80
        vz = timed(f"cheb_evolve branch{bi} 0->{t} step (~{Kt} matvecs)",
                   R.cheb_evolve, mv, vz, t - t_prev, Emin, Emax, xp); t_prev = t
        rhoCl[t] = rhoCl[t] + p * timed(f"    matter_rho_xp branch{bi} t={t}",
                                        R.matter_rho_xp, vz, N, sites_r, xp, be)
    del vz; be.free()

timed("incidence_coherence (spatial, 5x30 ALS)", v8.incidence_coherence,
      {LA: rhoQ_blocks[LA][R.TQ_LIST[-1]] for LA in R.BLOCKS},
      {LA: sp[LA] for LA in R.BLOCKS}, rng)
timed("incidence_coherence (history D_hist, 5x30 ALS)", v8.incidence_coherence,
      {t: rhoQ_blocks[LAr][t] for t in R.TQ_LIST},
      {t: sites_r for t in R.TQ_LIST}, rng)

# --- summary by category ---
print("\n=== SUMMARY (per-call, sorted) ===")
for label, dt in sorted(LOG, key=lambda x: -x[1]):
    print(f"  {dt:9.3f} s   {label}")
total = sum(dt for _, dt in LOG)
cat = {}
for label, dt in LOG:
    key = ("ground_state" if "ground_state" in label else
           "cheb_evolve"  if "cheb_evolve"  in label else
           "matter_rho"   if "matter_rho"   in label else
           "bounds" if ("spectral_bounds" in label or "analytic_bounds" in label) else
           "incidence_ALS" if "incidence"   in label else
           "gns_project"  if "gns_project"  in label else
           "blindness"    if "blindness"    in label else "other")
    cat[key] = cat.get(key, 0.0) + dt
print("\n=== BY CATEGORY ===")
for k, v in sorted(cat.items(), key=lambda x: -x[1]):
    print(f"  {v:9.3f} s  ({100*v/total:4.1f}%)  {k}")
print(f"  --------- total {total:.1f} s  ({total/60:.1f} min)  ref matvec {mvms:.1f} ms")
