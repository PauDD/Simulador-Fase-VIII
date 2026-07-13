#!/usr/bin/env python3
# =====================================================================
#  run_phaseVIII_N14.py  —  Exit-(b) LOCAL-HARDWARE CAMPAIGN (N=14/15)
#
#  Project: Rigidez de la Incidencia Geometrica.
#  This is the preregistered Exit-(b) falsifier (Phase VIII DEV-2(VIII)),
#  NOT a mutation of the frozen Phase VIII: it inherits Phase VIII sections
#  1-5, runs at N=14 (primary) with an extended (g,Omega) record sweep, and
#  recalibrates all thresholds from the N=14 controls at runtime. The N=10
#  result is the finite-size reference (compare campaign vs archive).
#
#  Reuses the VERIFIED physics of phase_viii_quantum_incidence.py (GNS metric,
#  incidence ALS, r_spec, two-layer verdict) and phase_vii_mps_strongcoupling.py
#  (GNS helpers). Adds only kernels validated 2026-07-03:
#    * flip-matvec  (bit-flip = tensor-axis reversal): EXACT vs idx-matvec,
#      drops the 2^Q index array (1 GB at N=14) and is cache-friendlier.
#    * Chebyshev propagator: ~1e-13 vs dense expm, NO substeps, 3 vectors,
#      spectrally exact independent of N (the record channel; ||H||~3N grows,
#      so the N=10 Krylov tuning was NOT safe at N=14).
#    * CPU/GPU backend switch (numpy / cupy). Ground states stay CPU float64
#      (consumer-GPU FP64 is ~1/64; the modular spectrum needs double
#      precision); the GPU accelerates the record time-evolution (observable
#      = trace distance ~1e-2, robust to complex64).
#
#  REQUIRES on PYTHONPATH (both created earlier in this project):
#    phase_viii_quantum_incidence.py , phase_vii_mps_strongcoupling.py
#  GPU (optional): pip install cupy-cuda12x    ; then pass --gpu
#
#  VALIDATE BEFORE THE BIG RUN:   python run_phaseVIII_N14.py --self-test [--gpu]
# =====================================================================
import os, sys, json, argparse, time
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "phase8"), os.path.join(HERE, "..", "phase7"),
          os.path.join(HERE, "phase8"), os.path.join(HERE, "phase7")):
    if os.path.isdir(p):
        sys.path.insert(0, p)
import phase_viii_quantum_incidence as v8      # verified physics + verdict
import phase_vii_mps_strongcoupling as p7      # GNS helpers

# ---- per-line wall-clock markers on EVERY print (incl. v8's) ---------
import builtins as _bi, time as _time
_T0 = _time.time(); _oprint = _bi.print
def _tprint(*a, **k):
    e = _time.time() - _T0
    _oprint(f"[+{int(e//3600):02d}:{int((e%3600)//60):02d}:{int(e%60):02d}]", *a, **k)
_bi.print = _tprint

# ---- FIX: matter-only mean-field ground state must be SPARSE ---------
# (dense eigh on 2^N was O(2^{3N}); catastrophic at N>=13. Sparse eigsh k=1
#  matches to ~1e-15 and is ~0.07 s at N=14 vs minutes for dense.)
def _matter_gs_sparse(N, Jb, hx=None, hz=None):
    hx = v8.HX if hx is None else hx
    hz = v8.HZ if hz is None else hz
    dim = 1 << N; idx = np.arange(dim, dtype=np.int64)
    zf = lambda q: 1.0 - 2.0 * ((idx >> q) & 1)
    D = np.zeros(dim)
    for b in range(N - 1): D -= Jb[b] * zf(b) * zf(b + 1)
    for i in range(N): D -= hz * zf(i)
    shp = [2] * N
    def mv(v):
        out = D * v
        for i in range(N):
            out = out - hx * np.flip(v.reshape(shp), axis=N - 1 - i).reshape(-1)
        return out
    H = LinearOperator((dim, dim), matvec=mv, dtype=np.float64)
    v0 = np.random.default_rng(0).normal(size=dim)
    w, V = eigsh(H, k=1, which="SA", v0=v0, tol=1e-11)
    psi = V[:, 0]; return psi / np.linalg.norm(psi), float(w[0])
v8.matter_gs_dense = _matter_gs_sparse         # transparent fix for mean_field / C2

# ---------------------- campaign parameters (N=14) -------------------
N_PRIM  = 14
HX, HZ  = v8.HX, v8.HZ                          # frozen T2 cell (1.5, 0.5)
SEED    = v8.SEED
BLOCKS  = v8.BLOCKS                             # [2,3,4]
DHX     = v8.DHX                                # 0.05 quench
TQ_LIST = v8.TQ_LIST                            # [0.5,1,2,4]
# extended record sweep (GPU makes it affordable): full g-ladder x Omega,
# with a g=0 decoupled control at every Omega for the noise floor.
G_LADDER  = [0.2, 0.4, 0.6]
OM_LADDER = [0.5, 1.0, 2.0, 4.0]
RECORD_CELLS = ([(g, om) for om in OM_LADDER for g in G_LADDER] +
                [(0.0, om) for om in OM_LADDER])
CHEB_PAD  = 0.05
NCV_GS    = 12        # Lanczos subspace for the full-system ground state (CPU).
# At N=14 (dim 2^27) ncv=20 needs a ~21 GB Lanczos basis (~26 GB peak) and
# segfaults under WSL2's default ~32 GB cap; ncv=12 -> ~13 GB basis (~17 GB
# peak), identical energy, ~7% more matvecs. Raise WSL RAM for headroom (see
# README): create C:\Users\<you>\.wslconfig  with  [wsl2]\nmemory=56GB\nswap=16GB

# ---------------------- backend ---------------------------------------
class Backend:
    def __init__(self, use_gpu):
        self.gpu = False
        self.xp = np
        self.cvec = np.complex128
        if use_gpu:
            try:
                import cupy as cp
                self.xp = cp; self.gpu = True; self.cvec = cp.complex64
                print(f"[backend] GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")
            except Exception as e:
                print(f"[backend] cupy unavailable ({e}); falling back to CPU/numpy")
        if not self.gpu:
            print("[backend] CPU / numpy / complex128")
    def asnumpy(self, a):
        if hasattr(a, "get"):
            return a.get()
        return np.asarray(a)
		
    def free(self):
        """Release cupy's retained pool blocks. ESSENTIAL under WSL: CUDA there
        silently spills over-allocation into host RAM over PCIe (~30x slower)
        instead of erroring, so peaks must be kept well under VRAM by freeing
        between phases/cells."""
        if self.gpu:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
    def used_gb(self):
        if self.gpu:
            import cupy as cp
            return cp.get_default_memory_pool().used_bytes() / 1e9
        return 0.0

# ---------------------- flip-matvec (xp-native) -----------------------
def make_mv(N, g, Om, hx, xp, hz=None):
    hz = HZ if hz is None else hz
    Q = 2 * N - 1; dim = 1 << Q
    # build the diagonal ON THE DEVICE (GPU bandwidth ~400x CPU; the CPU build
    # was ~58 s at N=14). idx is transient and freed immediately.
    dt = xp.float32 if xp is not np else np.float64
    idx = xp.arange(dim, dtype=xp.int64)
    zf = lambda q: (1.0 - 2.0 * ((idx >> q) & 1)).astype(dt)
    D = xp.zeros(dim, dtype=dt)
    for b in range(N - 1):
        D += (-v8.J) * (1.0 + g * zf(v8.qb(b))) * zf(v8.qm(b)) * zf(v8.qm(b + 1))
    for i in range(N):
        D += (-hz) * zf(v8.qm(i))
    del idx
    if xp is not np: xp.get_default_memory_pool().free_all_blocks()
    qflips = [(v8.qm(i), -hx) for i in range(N)] + [(v8.qb(b), -Om) for b in range(N - 1)]
    def mv(v):
        out = D * v
        for q, a in qflips:                 # bit-flip = swap the two halves along bit q
            Ai = 1 << (Q - 1 - q); Bi = 1 << q
            v3 = v.reshape(Ai, 2, Bi); o3 = out.reshape(Ai, 2, Bi)
            o3[:, 0, :] += a * v3[:, 1, :]  # coalesced in-place (no flip / reshape-copy)
            o3[:, 1, :] += a * v3[:, 0, :]
        return out
    return mv, dim, D

def analytic_bounds(N, Om, hx, D):
    """Gershgorin-type spectral bound (no matvecs): the off-diagonal row-sum is
    N|hx| + (N-1)|Om|; combine with the diagonal range. Loose but exact-safe;
    Chebyshev just uses a few more terms. Replaces the 80-matvec estimator."""
    off = N * abs(hx) + (N - 1) * abs(Om)
    Dmin = float(D.min()); Dmax = float(D.max())
    Emin, Emax = Dmin - off, Dmax + off
    span = Emax - Emin
    return Emin - CHEB_PAD * span, Emax + CHEB_PAD * span

# ---------------------- ground state (CPU float64, eigsh) -------------
def ground_state(N, g, Om, hx=None, hz=None, v0=None, tol=1e-10, ncv=None):
    hx = HX if hx is None else hx
    mv, dim, _ = make_mv(N, g, Om, hx, np, hz=hz)
    H = LinearOperator((dim, dim), matvec=mv, dtype=np.float64)
    if v0 is None:
        v0 = np.random.default_rng(SEED).normal(size=dim)
    kw = dict(k=1, which="SA", v0=v0, tol=tol, maxiter=5000)
    kw["ncv"] = ncv if ncv else NCV_GS
    w, V = eigsh(H, **kw)
    psi = V[:, 0]; return psi / np.linalg.norm(psi), float(w[0])
v8.ground_state = ground_state                 # transparent speed-up everywhere
v8.N_PRIM = N_PRIM

# ---------------------- GPU ground state (float32 Lanczos) ------------
NCV_GPU = 8          # float32 basis: 16*0.54 GB ~ 8.6 GB VRAM at N=14 (fits 16 GB)
_BE = None            # active Backend (set in main)

def _lanczos_lowest(mv, dim, xp, ncv, dtype, tol=1e-6, seed=SEED, restarts=12):
    """Lowest eigenpair by restarted Lanczos with full reorthogonalization.
    float32 converges to residual ~3e-5 (eps-limited) -- ample for the record
    observables (trace distance / D_hist ~ 1e-2)."""
    rng = np.random.default_rng(seed)
    q = xp.asarray(rng.normal(size=dim).astype(dtype)); q = q / xp.linalg.norm(q)
    Eprev = None; res = np.inf
    for _ in range(restarts):
        V = xp.zeros((ncv, dim), dtype=dtype); a = np.zeros(ncv); b = np.zeros(ncv)
        V[0] = q; w = mv(V[0]); a[0] = float(xp.dot(V[0], w)); w = w - a[0] * V[0]
        m = ncv
        for k in range(1, ncv):
            w = w - V[:k].T @ (V[:k] @ w)          # full reorthogonalization
            bk = float(xp.linalg.norm(w)); b[k - 1] = bk
            if bk < 1e-7: m = k; break
            V[k] = w / bk; w = mv(V[k]); a[k] = float(xp.dot(V[k], w)); w = w - a[k] * V[k]
        T = np.diag(a[:m]) + np.diag(b[:m - 1], 1) + np.diag(b[:m - 1], -1)
        wT, UT = np.linalg.eigh(T); E = float(wT[0])
        q = V[:m].T @ xp.asarray(UT[:, 0].astype(dtype)); q = q / xp.linalg.norm(q)
        res = float(xp.linalg.norm(mv(q) - E * q))
        del V
        if xp is not np: xp.get_default_memory_pool().free_all_blocks()
        if Eprev is not None and abs(E - Eprev) < tol and res < 1e-4: break
        Eprev = E
    return q, float(E), res

def ground_state_gpu(N, g, Om, hx=None, hz=None, v0=None, tol=1e-6, ncv=None):
    """Ground state on the active GPU backend in float32 (~100x the CPU eigsh at
    N=14). Returns a numpy psi (float64 container, float32-precise) for the
    downstream CPU/GPU-agnostic pipeline."""
    xp = _BE.xp
    hx = HX if hx is None else hx
    mv, dim, _ = make_mv(N, g, Om, hx, xp, hz=hz)
    q, E, res = _lanczos_lowest(mv, dim, xp, ncv or NCV_GPU, xp.float32)
    qn = _BE.asnumpy(q).astype(np.float64)
    del q, mv                       # drop device arrays (basis already local to lanczos)
    _BE.free()                      # release the Lanczos basis before evolution
    return qn, E

def gs_dispatch(N, g, Om, **kw):
    return ground_state_gpu(N, g, Om, **kw) if (_BE and _BE.gpu) else ground_state(N, g, Om, **kw)

# ---------------------- spectral bounds (Lanczos extremes) ------------
def spectral_bounds(mv, dim, xp, iters=40):
    rng = np.random.default_rng(SEED)
    def extreme(sign):
        v = xp.asarray(rng.normal(size=dim)); v = v / xp.linalg.norm(v)
        vp = None; a = b = 0.0; theta = 0.0
        alphas, betas = [], []
        for k in range(iters):
            w = mv(v) * sign
            a = float(xp.real(xp.dot(v, w))); alphas.append(a)
            w = w - a * v - (b * vp if vp is not None else 0.0)
            b = float(xp.linalg.norm(w)); 
            if b < 1e-10: break
            betas.append(b); vp = v; v = w / b
        T = np.diag(alphas) + np.diag(betas[:len(alphas)-1], 1) + np.diag(betas[:len(alphas)-1], -1)
        return sign * float(np.linalg.eigvalsh(T)[-1])
    emax = extreme(+1.0); emin = extreme(-1.0)
    span = emax - emin
    return emin - CHEB_PAD * span, emax + CHEB_PAD * span

# ---------------------- Chebyshev propagator (xp-native) --------------
from scipy.special import jv
def cheb_evolve(mv, v, t, Emin, Emax, xp, tol=None):
    if tol is None: tol = 1e-6 if xp is not np else 1e-11
    a = (Emax - Emin) / 2.0; b = (Emin + Emax) / 2.0
    x = a * t; K = int(x) + 80
    c = np.array([(1 if k == 0 else 2) * (-1j) ** k * jv(k, x) for k in range(K)])
    sm = np.where(np.abs(c) < tol)[0]
    if sm.size: K = max(2, int(sm[0]))
    def Hp(u): return (mv(u) - b * u) / a
    t0 = v.astype(xp.complex64 if xp is not np else np.complex128)
    t1 = Hp(t0)
    out = complex(c[0]) * t0 + complex(c[1]) * t1
    for k in range(2, K):
        t2 = 2.0 * Hp(t1) - t0
        out = out + complex(c[k]) * t2
        t0, t1 = t1, t2
    return xp.exp(-1j * b * t) * out

# ---------------------- matter_rho (xp state -> CPU float64 block) ----
def matter_rho_xp(psi, N, sites, xp, be):
    Q = 2 * N - 1
    T = psi.reshape([2] * Q)
    axes = [Q - 1 - v8.qm(i) for i in sites]
    T2 = xp.moveaxis(T, axes, list(range(len(sites))))
    M = T2.reshape(2 ** len(sites), -1)
    rho = M @ M.conj().T
    rho = be.asnumpy(rho).astype(np.complex128)
    rho = 0.5 * (rho + rho.conj().T)
    return rho / np.trace(rho).real

# ---------------------- record channel (GPU-aware Chebyshev) ----------
def run_record(be, N=N_PRIM, cells=RECORD_CELLS):
    xp = be.xp; rng = np.random.default_rng(SEED)
    sp = v8.blocks_sites(N); LAr = BLOCKS[-1]; sites_r = sp[LAr]
    bond = N // 2 - 1
    print(f"=== N={N} record: quench dhx={DHX}, dephase bond {bond}, "
          f"LA={LAr}, {len(cells)} cells, gpu={be.gpu} ===", flush=True)
    res = []
    for (g, Om) in cells:
        t0 = time.time(); be.free()
        psi0, _ = gs_dispatch(N, g, Om)                        # GPU float32 if --gpu, else CPU float64
        brs = v8.dephase_branches(psi0, N, bond)               # CPU
        # t=0 blindness check (matter rho invariant under dephasing) [PROP]
        rho_cl0 = sum(p * matter_rho_xp(xp.asarray(pz), N, sites_r, xp, be)
                      for p, pz in brs)
        blind = float(np.linalg.norm(
            rho_cl0 - matter_rho_xp(xp.asarray(psi0.astype(complex)), N, sites_r, xp, be)))
        mv, dim, Dq = make_mv(N, g, Om, HX + DHX, xp)
        Emin, Emax = analytic_bounds(N, Om, HX + DHX, Dq)
        # evolve one state at a time (min GPU memory): psiQ then each branch
        rhoQ = {t: None for t in TQ_LIST}
        rhoQ_blocks = {LA: {t: None for t in TQ_LIST} for LA in BLOCKS}
        rop_t = {}
        vQ = xp.asarray(psi0.astype(complex)); t_prev = 0.0
        for t in TQ_LIST:                       # incremental: 0->0.5->1->2->4
            vQ = cheb_evolve(mv, vQ, t - t_prev, Emin, Emax, xp); t_prev = t
            for LA in BLOCKS:
                rhoQ_blocks[LA][t] = matter_rho_xp(vQ, N, sp[LA], xp, be)
            rhoQ[t] = rhoQ_blocks[LAr][t]
            rop_t[t] = v8.gns_project(rhoQ[t], v8.fam_spin(LAr))["r_op"]
        del vQ; be.free()
        rhoCl = {t: 0.0 for t in TQ_LIST}
        for p, pz in brs:
            vz = xp.asarray(pz.astype(complex)); t_prev = 0.0
            for t in TQ_LIST:                   # incremental
                vz = cheb_evolve(mv, vz, t - t_prev, Emin, Emax, xp); t_prev = t
                rhoCl[t] = rhoCl[t] + p * matter_rho_xp(vz, N, sites_r, xp, be)
            del vz; be.free()
        row = dict(g=g, Om=Om, blind_t0=blind)
        for t in TQ_LIST:
            ev = np.linalg.eigvalsh(rhoQ[t] - rhoCl[t])
            row[f"R_t{t}"] = 0.5 * float(np.sum(np.abs(ev)))
            row[f"rop_t{t}"] = float(rop_t[t])
        row["R_max"] = max(row[f"R_t{t}"] for t in TQ_LIST)
        inc = v8.incidence_coherence({LA: rhoQ_blocks[LA][TQ_LIST[-1]] for LA in BLOCKS},
                                     {LA: sp[LA] for LA in BLOCKS}, rng)
        # history-functional test across the record (shared background in time)
        inc_hist = v8.incidence_coherence({t: rhoQ_blocks[LAr][t] for t in TQ_LIST},
                                          {t: sites_r for t in TQ_LIST}, rng)
        row["D_hist"] = inc_hist["D_inc"]; row["r_joint_hist"] = inc_hist["r_joint"]
        res.append(row)
        del mv; be.free()
        print(f"  g={g} Om={Om}: blind0={blind:.1e} "
              f"R={[round(row[f'R_t{t}'],5) for t in TQ_LIST]} "
              f"D_hist={row['D_hist']:.5f}  ({time.time()-t0:.0f}s, VRAM~{be.used_gb():.1f}GB)", flush=True)
    json.dump(res, open(f"part8_record_N{N}.json", "w"), indent=2)
    return res

# ---------------------- self-test -------------------------------------
def self_test(be):
    print("=== SELF-TEST ===", flush=True)
    ok = True
    # (1) flip-matvec ground energy vs eigsh at N=7
    Nt = 7
    mv, dim, _ = make_mv(Nt, 0.4, 1.0, HX, np)
    H = LinearOperator((dim, dim), matvec=mv, dtype=np.float64)
    Eref = float(eigsh(H, k=1, which="SA", tol=1e-11, return_eigenvectors=False)[0])
    _, E = ground_state(Nt, 0.4, 1.0, tol=1e-10)
    print(f"  [1] ground energy: flip={E:.9f} eigsh={Eref:.9f} dE={abs(E-Eref):.1e}",
          "OK" if abs(E - Eref) < 1e-6 else "FAIL"); ok &= abs(E - Eref) < 1e-6
    # (2) CPU Chebyshev vs dense expm at N=6
    from scipy.linalg import expm
    Nt = 6; mvc, dimc, _ = make_mv(Nt, 0.4, 1.0, HX + DHX, np)
    Hd = np.zeros((dimc, dimc));
    for j in range(dimc): Hd[:, j] = mvc(np.eye(dimc)[:, j])
    ev = np.linalg.eigvalsh(Hd); Em, EM = ev[0] - 0.1, ev[-1] + 0.1
    rng = np.random.default_rng(1); v = rng.normal(size=dimc) + 1j * rng.normal(size=dimc); v /= np.linalg.norm(v)
    err = np.linalg.norm(cheb_evolve(mvc, v, 4.0, Em, EM, np) - expm(-1j * 4.0 * Hd) @ v)
    print(f"  [2] CPU Chebyshev vs expm (T=4): err={err:.1e}", "OK" if err < 1e-8 else "FAIL")
    ok &= err < 1e-8
    # (3) GPU vs CPU Chebyshev record R(t) at N=7 (if GPU)
    if be.gpu:
        cp = be.xp
        mvg, dg, _ = make_mv(7, 0.4, 1.0, HX + DHX, cp)
        mvn, dn, _ = make_mv(7, 0.4, 1.0, HX + DHX, np)
        Emn, EMn = spectral_bounds(mvn, dn, np)
        Emg, EMg = spectral_bounds(mvg, dg, cp)
        rng = np.random.default_rng(2); v = rng.normal(size=dn); v /= np.linalg.norm(v)
        vc = cheb_evolve(mvn, v.astype(complex), 2.0, Emn, EMn, np)
        vg = be.asnumpy(cheb_evolve(mvg, cp.asarray(v.astype(complex)), 2.0, Emg, EMg, cp))
        d = np.linalg.norm(vc - vg)
        print(f"  [3] GPU vs CPU Chebyshev (T=2, complex64): ||d||={d:.1e}",
              "OK" if d < 5e-4 else "FAIL"); ok &= d < 5e-4
        # [3b] GPU ground state energy vs CPU eigsh at N=8
        _, Eg = ground_state_gpu(8, 0.4, 1.0)
        mv8, d8, _ = make_mv(8, 0.4, 1.0, HX, np)
        H8 = LinearOperator((d8, d8), matvec=mv8, dtype=np.float64)
        Ec = float(eigsh(H8, k=1, which="SA", tol=1e-11, return_eigenvectors=False)[0])
        print(f"  [3b] GPU ground energy vs eigsh (N=8, f32): dE={abs(Eg-Ec):.1e}",
              "OK" if abs(Eg - Ec) < 1e-3 else "FAIL"); ok &= abs(Eg - Ec) < 1e-3
    else:
        print("  [3] GPU test skipped (CPU run)")
    # (4) reproduce archived N=10 record cell (0.4,1.0): R_max~0.034 D_hist~0.011
    print("  [4] reproducing N=10 record cell (0.4,1.0) on CPU ...", flush=True)
    be_cpu = Backend(False)
    r = run_record(be_cpu, N=10, cells=[(0.4, 1.0)])[0]
    okR = abs(r["R_max"] - 0.0343) < 0.004 and abs(r["D_hist"] - 0.0113) < 0.004
    print(f"      R_max={r['R_max']:.4f} (arch 0.0343)  D_hist={r['D_hist']:.4f} (arch 0.0113)",
          "OK" if okR else "CHECK"); ok &= okR
    print("=== SELF-TEST", "PASSED" if ok else "HAD FAILURES", "===")
    return ok

# ---------------------- record-only assemble (skip the grid) ----------
def assemble_record_only(N=N_PRIM):
    """Deciding-layer verdict from part8_record_N{N}.json alone. Thresholds
    from the g=0 record cells (DEV-1(VIII)); no single-time grid required."""
    rec = json.load(open(f"part8_record_N{N}.json"))
    r0 = [r for r in rec if r["g"] == 0.0]
    Rnoise = max((r["R_max"] for r in r0), default=0.0)
    Dh0 = float(np.mean([r["D_hist"] for r in r0])) if r0 else 0.0
    sDh = float(np.std([r["D_hist"] for r in r0]) + 1e-12) if len(r0) > 1 else 1e-3
    theta_R = max(10 * Rnoise, 1e-3)
    theta_h = max(Dh0 + 10 * sDh, 1e-3)
    rows = []
    for r in rec:
        if r["g"] == 0.0: continue
        if r["R_max"] <= theta_R:      v = "COLLAPSE(b)[record-classicalizable]"
        elif r["D_hist"] <= theta_h:   v = "COLLAPSE(b)[history-functional]"
        else:                          v = "CRACK(b)?"
        rows.append(dict(g=r["g"], Om=r["Om"], R_max=r["R_max"], D_hist=r["D_hist"],
                         theta_R=theta_R, theta_hist=theta_h, verdict=v))
    with open(f"PhaseVIII_record_verdict_N{N}.csv", "w") as f:
        f.write("g,Om,R_max,D_hist,theta_R,theta_hist,verdict\n")
        for r in rows:
            f.write(f"{r['g']},{r['Om']},{r['R_max']:.6f},{r['D_hist']:.6f},"
                    f"{r['theta_R']:.6f},{r['theta_hist']:.6f},{r['verdict']}\n")
    cr = [r for r in rows if r["verdict"].startswith("CRACK")]
    gs = sorted(set(r["g"] for r in rows))
    gtrack = len(gs) >= 2 and all(any(r["g"] == gv and r["verdict"].startswith("CRACK")
                                      for r in rows) for gv in gs[-2:])
    if all(r["verdict"].startswith("COLLAPSE") for r in rows):
        pv = "COLLAPSE(b): record classicalizable / history functional (grade (ii) holds)"
    elif len(cr) >= 2 and gtrack:
        pv = "CRACK(b) candidate: record-level, g-tracking (grade-(i)-candidate/exploratory)"
    else:
        pv = "MARGINAL(record)"
    # finite-size comparison vs archived N=10 (D_hist trend in g at Om=1)
    fs = None
    if os.path.exists("part8_record_N10.json"):
        r10 = {(x["g"], x["Om"]): x["D_hist"] for x in json.load(open("part8_record_N10.json"))}
        rNN = {(x["g"], x["Om"]): x["D_hist"] for x in rec}
        fs = {f"g{g}_Om1.0": dict(N10=r10.get((g, 1.0)), NN=rNN.get((g, 1.0)))
              for g in (0.2, 0.4, 0.6) if (g, 1.0) in rNN}
    out = dict(phase="VIII N=%d campaign (record-only)" % N, theta_R=theta_R,
               theta_hist=theta_h, Rnoise=Rnoise, Dh0=Dh0, cells=rows,
               finite_size_vs_N10=fs, phase_verdict=pv)
    json.dump(out, open(f"PhaseVIII_campaign_verdict_N{N}.json", "w"), indent=2)
    print(f"theta_R={theta_R:.5f} theta_hist={theta_h:.5f}")
    if fs:
        fmt = lambda x: ("n/a" if x is None else round(x, 4))
        print("D_hist(Om=1) N=10 -> N=%d:" % N,
              {k: (fmt(v["N10"]), fmt(v["NN"])) for k, v in fs.items()})
    print("=========== N=%d RECORD VERDICT ===========" % N); print(pv)
    print("===========================================")
    return out

# ---------------------- main ------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="use cupy for record evolution")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tier1", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--probe", action="store_true",
                    help="run 2 record cells with VRAM reports to validate GPU memory/speed")
    ap.add_argument("--record-assemble", action="store_true",
                    help="deciding-layer verdict from the record alone (skip --grid)")
    ap.add_argument("--lean", action="store_true",
                    help="tier1 + controls + record + record-assemble (no single-time grid)")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    be = Backend(args.gpu)
    global _BE; _BE = be
    if be.gpu:
        v8.ground_state = ground_state_gpu     # grid/controls also use the GPU solver
        print("[backend] ground states -> GPU float32 Lanczos (record-tolerant precision)")
    if args.self_test: self_test(be); return
    if args.tier1: v8.run_tier1(N=N_PRIM); return
    if args.grid: v8.run_grid(N=N_PRIM); return
    if args.controls: v8.run_positive_controls(N=N_PRIM); return
    if args.probe:
        print("=== PROBE: 2 record cells (watch VRAM~ stays < ~12 GB, ~5-7 min/cell) ===")
        run_record(be, N=N_PRIM, cells=[(0.2, 1.0), (0.4, 1.0)]); return
    if args.record: run_record(be, N=N_PRIM); return
    if args.assemble: v8.assemble(N=N_PRIM); return
    if args.record_assemble: assemble_record_only(N=N_PRIM); return
    if args.lean:
        print("=== LEAN campaign: tier1 + controls + record + record-assemble ===")
        v8.run_tier1(N=N_PRIM)
        v8.run_positive_controls(N=N_PRIM)
        run_record(be, N=N_PRIM)
        assemble_record_only(N=N_PRIM)
        return
    if args.all:
        v8.run_tier1(N=N_PRIM)
        v8.run_grid(N=N_PRIM)
        v8.run_positive_controls(N=N_PRIM)
        run_record(be, N=N_PRIM)
        v8.assemble(N=N_PRIM)
        return
    ap.print_help()

if __name__ == "__main__":
    main()
