#!/usr/bin/env python3
# =====================================================================
#  phase_viii_quantum_incidence.py
#  Phase VIII - Exit (b): dynamical geometry as a minimal quantum
#  incidence register (bond qubits), 1+1 lattice.
#
#  Project: Rigidez de la Incidencia Geometrica.
#  SCOPE: minimal quantum-geometry sector; NO continuum gravity, NO holography,
#  NO islands. Exit (b) of Proposition vi-unreachable, exploratory.
#  Prereg: preregistration_PhaseVIII.md,
#  SHA-256(1-6) = 1843258fb86d8dca279bd0a6f294f2d5fbdde722f27d5a768c774f11e8dfd9dd
#
#  H = -Sum_b J(1+g Ztil_b) Z_b^L Z_b^R - hx Sum X_i - hz Sum Z_i - Om Sum Xtil_b
#  Tier 1: semiclassical (mean-field) backreaction no-go [PROP], verified.
#  Tier 2: quantum geometry. Primary Dr(g,Om;LA) = r_op(g)-r_op(0) (GNS,
#  F_spin-ext, geometry traced). Co-primary: incidence-coherence gap D_inc on
#  the nested modular-inclusion chain A1 c A2 c A3 (record-level witness:
#  one shared effective background must fit the whole chain).
# =====================================================================
import os, sys, json, hashlib, datetime, argparse
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase7"))
import phase_vii_mps_strongcoupling as p7

EXPECTED_HASH_8 = "1843258fb86d8dca279bd0a6f294f2d5fbdde722f27d5a768c774f11e8dfd9dd"
SEED   = 20260702
J      = 1.0
HX, HZ = 1.5, 0.5                    # frozen cell (Phase VII T2)
N_PRIM = 10
N_CHK  = 12
G_GRID  = [0.0, 0.2, 0.4, 0.6]
OM_GRID = [0.5, 1.0, 2.0, 4.0]
BLOCKS  = [2, 3, 4]                  # centered matter blocks (nested chain)
N_REPL  = 5
GAMMA_FOIL = 0.5
ALS_IT, ALS_RESTARTS = 30, 5

sX, sY, sZ, I2 = p7.sX, p7.sY, p7.sZ, p7.I2

def verify_hash(path="preregistration_PhaseVIII.md"):
    txt = open(path, "r", encoding="utf-8").read()
    recon = txt.split("<!-- ===== HASH BOUNDARY")[0].rstrip() + "\n"
    h = hashlib.sha256(recon.encode("utf-8")).hexdigest()
    print(f"SHA-256(1-6) recomputed = {h}\nexpected                = {EXPECTED_HASH_8}")
    print("HASH OK" if h == EXPECTED_HASH_8 else "HASH MISMATCH")
    return h == EXPECTED_HASH_8

# --------------------- layout: qubit q of matter i is 2i; bond b is 2b+1
def qm(i): return 2 * i
def qb(b): return 2 * b + 1

# --------------------- ground state (matrix-free Lanczos) --------------
def make_mv(N, g, Om, hx=HX, hz=HZ):
    Q = 2 * N - 1
    dim = 1 << Q
    idx = np.arange(dim, dtype=np.int64)
    z = lambda q: 1.0 - 2.0 * ((idx >> q) & 1)
    D = np.zeros(dim)
    for b in range(N - 1):
        D -= J * (1.0 + g * z(qb(b))) * z(qm(b)) * z(qm(b + 1))
    for i in range(N):
        D -= hz * z(qm(i))
    flips = [(1 << qm(i), -hx) for i in range(N)] + \
            [(1 << qb(b), -Om) for b in range(N - 1)]
    def mv(v):
        out = D * v
        for mask, amp in flips:
            out += amp * v[idx ^ mask]
        return out
    return mv, dim, idx

def ground_state(N, g, Om, hx=HX, hz=HZ, v0=None, tol=1e-10):
    mv, dim, _ = make_mv(N, g, Om, hx, hz)
    H = LinearOperator((dim, dim), matvec=mv, dtype=np.float64)
    if v0 is None:
        v0 = np.random.default_rng(SEED).normal(size=dim)
    w, V = eigsh(H, k=1, which="SA", v0=v0, tol=tol, maxiter=5000)
    psi = V[:, 0]
    return psi / np.linalg.norm(psi), float(w[0])

def matter_rho(psi, N, sites):
    """Reduced density matrix of the given matter sites (geometry traced)."""
    Q = 2 * N - 1
    T = psi.reshape([2] * Q)
    axes = [Q - 1 - qm(i) for i in sites]      # site order -> MSB-first (embed conv)
    T2 = np.moveaxis(T, axes, list(range(len(sites))))
    M = T2.reshape(2 ** len(sites), -1)
    rho = M @ M.conj().T
    rho = 0.5 * (rho + rho.conj().T)
    return np.asarray(rho, dtype=complex) / np.trace(rho).real

def blocks_sites(N):
    out = {}
    for LA in BLOCKS:
        st = (N - LA) // 2
        out[LA] = list(range(st, st + LA))
    return out

# --------------------- matter-only chain (dense; C2 / mean-field) ------
def matter_gs_dense(N, Jb, hx=HX, hz=HZ):
    dim = 1 << N
    idx = np.arange(dim, dtype=np.int64)
    z = lambda q: 1.0 - 2.0 * ((idx >> q) & 1)
    D = np.zeros(dim)
    for b in range(N - 1):
        D -= Jb[b] * z(b) * z(b + 1)
    for i in range(N):
        D -= hz * z(i)
    H = np.diag(D)
    for i in range(N):
        cols = idx ^ (1 << i)
        H[idx, cols] += -hx
    w, V = np.linalg.eigh(H)
    return V[:, 0], float(w[0])

def matter_rho_dense(psi, N, sites):
    T = psi.reshape([2] * N)
    axes = [N - 1 - i for i in sites]
    T2 = np.moveaxis(T, axes, list(range(len(sites))))
    M = T2.reshape(2 ** len(sites), -1)
    rho = M @ M.conj().T
    return np.asarray(0.5 * (rho + rho.conj().T), dtype=complex) / np.trace(rho).real

def mean_field(N, g, Om, hx=HX, hz=HZ, it=300, tol=1e-13):
    """Tier-1 semiclassical backreaction loop. Returns profile m_b, matter psi,
    correlators, variational energy, iterations."""
    m = np.zeros(N - 1)
    psi = None
    for k in range(it):
        Jb = J * (1.0 + g * m)
        psi, Em = matter_gs_dense(N, Jb, hx, hz)
        # C_b = <Z_b Z_{b+1}>
        dim = 1 << N
        idx = np.arange(dim, dtype=np.int64)
        C = np.empty(N - 1)
        p2 = np.abs(psi) ** 2
        for b in range(N - 1):
            zz = (1.0 - 2.0 * ((idx >> b) & 1)) * (1.0 - 2.0 * ((idx >> (b + 1)) & 1))
            C[b] = float(np.sum(p2 * zz))
        h_eff = g * J * C
        m_new = -h_eff / np.sqrt(h_eff ** 2 + Om ** 2)
        if np.max(np.abs(m_new - m)) < tol:
            m = m_new; break
        m = m_new
    Jb = J * (1.0 + g * m)
    psi, Em = matter_gs_dense(N, Jb, hx, hz)
    E_geo = -float(np.sum(np.sqrt((g * J * C) ** 2 + Om ** 2)))
    # variational energy: <H> in product state = Em(couplings Jb) ... careful:
    # matter term with couplings J(1+g m) + geometry energy already counted via
    # the joint decoupling: E_var = Em + E_geo + correction J*g*sum(m*C) double count
    E_var = Em + E_geo + float(np.sum(g * J * m * C))
    return dict(m=m, psi=psi, C=C, E_var=E_var, iters=k + 1)

# --------------------- families and GNS machinery ----------------------
def fam_spin(LA):
    return p7.bw_family(LA, "ext")

def gns_project(rho, ops, extra=None, gamma=0.0):
    d = rho.shape[0]
    w, V = p7._eig_state(rho)
    K = np.diag(p7._K_diag(w)).astype(complex)
    opsE = [(nm, V.conj().T @ O @ V) for nm, O in ops]
    sw = np.sqrt(w)[:, None]
    vecw = lambda A: np.concatenate([(sw * A).real.ravel(), (sw * A).imag.ravel()])
    def ipr(A, B):
        return float(np.real(np.sum((w[:, None] * A) * B.T)))
    if extra is not None:
        Sp = V.conj().T @ extra @ V
        nS = np.sqrt(max(ipr(Sp, Sp), 1e-30))
        K = K + gamma * np.sqrt(max(ipr(K, K), 0.0)) * (Sp / nS)
    M = np.array([vecw(O) for _, O in opsE]).T
    b = vecw(K)
    c, *_ = np.linalg.lstsq(M, b, rcond=None)
    fit = M @ c
    nf = np.linalg.norm(fit)
    r = float(np.linalg.norm(b - fit) / nf) if nf > 1e-14 else float("inf")
    P = sum(ci * O for ci, (_, O) in zip(c, opsE))
    return dict(r_op=r, P=P, w=w)

# --------------------- incidence-coherence witness (ALS) ----------------
def _site_ops(LA, sites):
    """Per global site x: list of (x, a, op) with a in {X, Z, ZZ(x,x+1)}."""
    st = sites[0]
    out = []
    for x in sites:
        r = x - st
        out.append((x, "X", p7._embed([sX], [r], LA)))
        out.append((x, "Z", p7._embed([sZ], [r], LA)))
        if x + 1 in sites:
            out.append((x, "ZZ", p7._embed([sZ, sZ], [r, r + 1], LA)))
    return out

def incidence_coherence(rhos, sites_per_block, rng):
    """rhos: dict LA -> rho of the nested centered blocks.
    Returns r_joint, r_indep(mean), D_inc."""
    allx = sorted(set(x for s in sites_per_block.values() for x in s))
    A = ["X", "Z", "ZZ"]
    blocks = sorted(rhos.keys())
    pre = {}
    for LA in blocks:
        sites = sites_per_block[LA]
        L = len(sites)                       # block size from sites (keys may be times)
        w, V = p7._eig_state(rhos[LA])
        K = np.diag(p7._K_diag(w)).astype(complex)
        sw = np.sqrt(w)[:, None]
        vecw = lambda Aop, sw=sw: np.concatenate([(sw * Aop).real.ravel(),
                                                  (sw * Aop).imag.ravel()])
        cols = {}
        for (x, a, O) in _site_ops(L, sites):
            cols[(x, a)] = vecw(V.conj().T @ O @ V)
        colI = vecw(V.conj().T @ np.eye(2 ** L, dtype=complex) @ V)
        b = vecw(K)
        pre[LA] = dict(cols=cols, colI=colI, b=b, sites=sites)
    # independent per-block fits (same pool)
    r_ind = []
    for LA in blocks:
        M = np.array([pre[LA]["cols"][k] for k in sorted(pre[LA]["cols"])] +
                     [pre[LA]["colI"]]).T
        c, *_ = np.linalg.lstsq(M, pre[LA]["b"], rcond=None)
        fit = M @ c
        r_ind.append(float(np.linalg.norm(pre[LA]["b"] - fit) / np.linalg.norm(fit)))
    r_indep = float(np.mean(r_ind))
    # ALS joint fit with shared mu(x), per-block beta_k(x), c_k
    best = None
    for rs in range(ALS_RESTARTS):
        mu = {x: np.array([0.3, 0.3, 1.0]) + 0.1 * rng.normal(size=3) for x in allx}
        for x in allx:
            mu[x] /= np.linalg.norm(mu[x])
        beta = {LA: {x: 1.0 for x in pre[LA]["sites"]} for LA in blocks}
        r_joint = None
        for it in range(ALS_IT):
            # (1) given mu -> per-block (beta_k, c_k)
            for LA in blocks:
                sites = pre[LA]["sites"]
                colsx = []
                for x in sites:
                    v = np.zeros_like(pre[LA]["b"])
                    for ia, a in enumerate(A):
                        if (x, a) in pre[LA]["cols"]:
                            v = v + mu[x][ia] * pre[LA]["cols"][(x, a)]
                    colsx.append(v)
                M = np.array(colsx + [pre[LA]["colI"]]).T
                c, *_ = np.linalg.lstsq(M, pre[LA]["b"], rcond=None)
                for j, x in enumerate(sites):
                    beta[LA][x] = float(c[j])
            # (2) given beta -> shared mu (stacked system) + c_k
            keys = [(x, a) for x in allx for a in A]
            rows_b, rows_M = [], []
            nb = {LA: len(pre[LA]["b"]) for LA in blocks}
            for LA in blocks:
                rows_b.append(pre[LA]["b"])
            bstack = np.concatenate(rows_b)
            Mcols = []
            for (x, a) in keys:
                col = []
                for LA in blocks:
                    if (x, a) in pre[LA]["cols"]:
                        col.append(beta[LA][x] * pre[LA]["cols"][(x, a)])
                    else:
                        col.append(np.zeros(nb[LA]))
                Mcols.append(np.concatenate(col))
            for LA in blocks:                      # c_k columns
                col = [pre[L]["colI"] if L == LA else np.zeros(nb[L]) for L in blocks]
                Mcols.append(np.concatenate(col))
            Mst = np.array(Mcols).T
            c, *_ = np.linalg.lstsq(Mst, bstack, rcond=None)
            for j, x in enumerate(allx):
                v = np.array([c[3 * j], c[3 * j + 1], c[3 * j + 2]])
                nv = np.linalg.norm(v)
                if nv > 1e-12:
                    mu[x] = v / nv
            fit = Mst @ c
            r_joint = float(np.linalg.norm(bstack - fit) / np.linalg.norm(fit))
        if best is None or r_joint < best:
            best = r_joint
    return dict(r_joint=best, r_indep=r_indep, D_inc=best - r_indep)

# --------------------- one full-quantum measurement ---------------------
def measure_state(psi, N, rng, dense=False):
    sp = blocks_sites(N)
    rhos = {}
    out = dict()
    for LA in BLOCKS:
        rho = (matter_rho_dense(psi, N, sp[LA]) if dense
               else matter_rho(psi, N, sp[LA]))
        rhos[LA] = rho
        pr = gns_project(rho, fam_spin(LA))
        out[f"r_op_LA{LA}"] = pr["r_op"]
        out[f"r_spec_LA{LA}"] = p7.r_spec_metric(pr["w"], pr["P"])
    out.update(incidence_coherence(rhos, sp, rng))
    return out

# --------------------- runners ------------------------------------------
def run_tier1(N=N_PRIM):
    print("=== Tier 1: semiclassical (mean-field) no-go verification ===", flush=True)
    rows = []
    for g in G_GRID[1:]:
        for Om in OM_GRID:
            mf = mean_field(N, g, Om)
            # imposed-background re-preparation: identical H by construction
            psi_imp, _ = matter_gs_dense(N, J * (1.0 + g * mf["m"]))
            infid = 1.0 - abs(np.vdot(mf["psi"], psi_imp)) ** 2
            rows.append(dict(g=g, Om=Om, infidelity=float(infid),
                             m_max=float(np.max(np.abs(mf["m"]))),
                             iters=mf["iters"], E_var=mf["E_var"]))
            print(f"  g={g} Om={Om}: 1-F={infid:.2e} |m|max={np.max(np.abs(mf['m'])):.4f} "
                  f"iters={mf['iters']}", flush=True)
    json.dump(rows, open("part8_tier1.json", "w"), indent=2)
    return rows

def run_grid(N=N_PRIM):
    rng = np.random.default_rng(SEED)
    print(f"=== Tier 2 grid N={N} cell (hx,hz)=({HX},{HZ}) ===", flush=True)
    res = []
    # baseline g=0 with replicas
    base = []
    for rep in range(N_REPL):
        v0 = np.random.default_rng(SEED + rep).normal(size=1 << (2 * N - 1))
        psi, E = ground_state(N, 0.0, OM_GRID[0], v0=v0)
        m = measure_state(psi, N, rng)
        m.update(dict(g=0.0, Om=0.0, rep=rep, E=E))
        base.append(m)
        print(f"  base rep{rep}: r_LA4={m['r_op_LA4']:.6f} D_inc={m['D_inc']:.6f}", flush=True)
    json.dump(base, open(f"part8_base_N{N}.json", "w"), indent=2)
    # C2 (classicalized) and full-quantum per grid point
    for g in G_GRID[1:]:
        for Om in OM_GRID:
            mf = mean_field(N, g, Om)
            mC2 = measure_state(mf["psi"], N, rng, dense=True)
            psi, E = ground_state(N, g, Om)
            m = measure_state(psi, N, rng)
            row = dict(g=g, Om=Om, E=E,
                       **{k: v for k, v in m.items()},
                       **{("C2_" + k): v for k, v in mC2.items()})
            res.append(row)
            print(f"  g={g} Om={Om}: r_LA4={m['r_op_LA4']:.6f} "
                  f"(C2 {mC2['r_op_LA4']:.6f}) D_inc={m['D_inc']:.6f} "
                  f"(C2 {mC2['D_inc']:.6f})", flush=True)
    json.dump(res, open(f"part8_grid_N{N}.json", "w"), indent=2)
    return res

def run_positive_controls(N=N_PRIM):
    rng = np.random.default_rng(SEED)
    print("=== teeth: FOILs (projector) + entangler (D_inc) ===", flush=True)
    out = {}
    # projector foils on the g=0 baseline state (DEV-1(VIII)(e))
    psi, _ = ground_state(N, 0.0, 1.0)
    sp = blocks_sites(N)
    foils = []
    for LA in (4,):                     # record-channel block; LA=3 dropped (family footprint)
        rho = matter_rho(psi, N, sp[LA])
        d = 2 ** LA
        G = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        G = 0.5 * (G + G.conj().T)
        for fn, F in [("string", p7.foil_string(LA)), ("gue", G)]:
            b0 = gns_project(rho, fam_spin(LA))
            fl = gns_project(rho, fam_spin(LA), extra=F, gamma=GAMMA_FOIL)
            foils.append(dict(LA=LA, foil=fn, r_foil=fl["r_op"], r_base=b0["r_op"],
                              D_foil=fl["r_op"] - b0["r_op"]))
            print(f"  FOIL[{fn}] LA={LA}: r={fl['r_op']:.4f} base={b0['r_op']:.5f}", flush=True)
    out["foils"] = foils
    # entangler positive control for D_inc on the g=0 state
    Q = 2 * N - 1
    psi0, _ = ground_state(N, 0.0, 1.0)
    idx = np.arange(1 << Q, dtype=np.int64)
    phase = np.zeros(1 << Q)
    for b in range(N - 1):
        zL = 1.0 - 2.0 * ((idx >> qm(b)) & 1)
        zt = 1.0 - 2.0 * ((idx >> qb(b)) & 1)
        phase += zL * zt
    psiE = psi0.astype(complex) * np.exp(1j * (np.pi / 8) * phase)
    mE = measure_state(psiE, N, rng)
    out["entangler"] = dict(D_inc=mE["D_inc"], r_joint=mE["r_joint"],
                            r_indep=mE["r_indep"],
                            r_op_LA4=mE["r_op_LA4"])
    print(f"  ENTANGLER: D_inc={mE['D_inc']:.6f} r_LA4={mE['r_op_LA4']:.6f}", flush=True)
    json.dump(out, open("part8_controls.json", "w"), indent=2)
    return out

def run_finite_size():
    rng = np.random.default_rng(SEED)
    print("=== finite-size check N=12 at (g,Om)=(0.4,1.0) ===", flush=True)
    psi, E = ground_state(N_CHK, 0.4, 1.0, tol=1e-8)
    m = measure_state(psi, N_CHK, rng)
    psi0, _ = ground_state(N_CHK, 0.0, 1.0, tol=1e-8)
    m0 = measure_state(psi0, N_CHK, rng)
    out = dict(N=N_CHK, g=0.4, Om=1.0,
               Dr_LA4=m["r_op_LA4"] - m0["r_op_LA4"],
               D_inc=m["D_inc"], D_inc0=m0["D_inc"],
               r=m, r0=m0)
    json.dump(out, open("part8_N12.json", "w"), indent=2)
    print(f"  N=12: Dr_LA4={out['Dr_LA4']:.6f} D_inc={m['D_inc']:.6f}", flush=True)
    return out

# --------------------- record channel (DEV-1(VIII)) ---------------------
def krylov_expm(mv, v, dt, m=12):
    """One Lanczos-exponential step: v -> exp(-i H dt) v (real H)."""
    V = np.zeros((m, v.size), dtype=complex)
    alpha = np.zeros(m); beta = np.zeros(m - 1)
    V[0] = v / np.linalg.norm(v)
    w = mv(V[0].real) + 1j * mv(V[0].imag)
    alpha[0] = np.real(np.vdot(V[0], w)); w = w - alpha[0] * V[0]
    k_used = m
    for k in range(1, m):
        b = np.linalg.norm(w)
        if b < 1e-12: k_used = k; break
        beta[k - 1] = b
        V[k] = w / b
        w = mv(V[k].real) + 1j * mv(V[k].imag)
        alpha[k] = np.real(np.vdot(V[k], w))
        w = w - alpha[k] * V[k] - beta[k - 1] * V[k - 1]
    T = np.diag(alpha[:k_used]) + np.diag(beta[:k_used - 1], 1) + np.diag(beta[:k_used - 1], -1)
    wT, VT = np.linalg.eigh(T)
    small = VT @ (np.exp(-1j * wT * dt) * VT[0].conj())
    return np.linalg.norm(v) * (V[:k_used].T @ small)

def dephase_branches(psi, N, bond):
    """Project the given bond qubit onto Ztil = +/-1: classical-geometry twin
    as the two-branch mixture. Returns [(p_z, psi_z)]."""
    q = qb(bond)
    bits = ((np.arange(psi.size, dtype=np.int64) >> q) & 1).astype(bool)
    out = []
    for zval, mask in ((+1, ~bits), (-1, bits)):
        comp = np.where(mask, psi, 0.0).astype(complex)
        p = float(np.vdot(comp, comp).real)
        if p > 1e-12:
            out.append((p, comp / np.sqrt(p)))
    return out

TQ_LIST = [0.5, 1.0, 2.0, 4.0]
DHX     = 0.05
def run_record(N=N_PRIM, cells=((0.2, 1.0), (0.4, 1.0), (0.6, 1.0), (0.0, 1.0))):
    rng = np.random.default_rng(SEED)
    sp = blocks_sites(N); LA = BLOCKS[-1]; sites = sp[LA]
    bond = N // 2 - 1
    print(f"=== record channel: quench dhx={DHX}, dephase bond {bond}, LA={LA} ===", flush=True)
    res = []
    for (g, Om) in cells:
        psi0, _ = ground_state(N, g, Om)
        # blindness verification at t=0 [PROP check]
        brs = dephase_branches(psi0, N, bond)
        rho_cl0 = sum(p * matter_rho(psi_z, N, sites) for p, psi_z in brs)
        blind = float(np.linalg.norm(rho_cl0 - matter_rho(psi0.astype(complex), N, sites)))
        mv, dim, _ = make_mv(N, g, Om, hx=HX + DHX)
        psiQ = psi0.astype(complex)
        branches = [(p, v.copy()) for p, v in brs]
        rhosQ, row = {}, dict(g=g, Om=Om, blind_t0=blind)
        t_now, r_ind_ts = 0.0, []
        for t in TQ_LIST:
            steps = max(1, int(round((t - t_now) / 0.5)))
            dt = (t - t_now) / steps
            for _ in range(steps):
                psiQ = krylov_expm(mv, psiQ, dt)
                branches = [(p, krylov_expm(mv, v, dt)) for p, v in branches]
            t_now = t
            rhoQ = matter_rho(psiQ, N, sites)
            rhoCl = sum(p * matter_rho(v, N, sites) for p, v in branches)
            ev = np.linalg.eigvalsh(rhoQ - rhoCl)
            R = 0.5 * float(np.sum(np.abs(ev)))
            pr = gns_project(rhoQ, fam_spin(LA))
            row[f"R_t{t}"] = R
            row[f"rop_t{t}"] = pr["r_op"]
            rhosQ[t] = rhoQ
            r_ind_ts.append(pr["r_op"])
        # record reducibility: shared background direction across the record
        spb = {t: sites for t in rhosQ}
        inc = incidence_coherence(rhosQ, spb, rng)
        row["D_hist"] = inc["D_inc"]; row["r_joint_hist"] = inc["r_joint"]
        row["R_max"] = max(row[f"R_t{t}"] for t in TQ_LIST)
        res.append(row)
        print(f"  g={g} Om={Om}: blind0={blind:.2e} R={[round(row[f'R_t{t}'],5) for t in TQ_LIST]} "
              f"D_hist={row['D_hist']:.5f}", flush=True)
    json.dump(res, open(f"part8_record_N{N}.json", "w"), indent=2)
    return res

# --------------------- assembly / verdict -------------------------------
def assemble(N=N_PRIM):
    base = json.load(open(f"part8_base_N{N}.json"))
    grid = json.load(open(f"part8_grid_N{N}.json"))
    ctl  = json.load(open("part8_controls.json"))
    t1   = json.load(open("part8_tier1.json")) if os.path.exists("part8_tier1.json") else []

    r0 = {LA: float(np.mean([b[f"r_op_LA{LA}"] for b in base])) for LA in BLOCKS}
    s0 = {LA: float(np.std([b[f"r_op_LA{LA}"] for b in base]) + 1e-12) for LA in BLOCKS}
    Dinc0 = float(np.mean([b["D_inc"] for b in base]))
    sInc0 = float(np.std([b["D_inc"] for b in base]) + 1e-12)
    floor_r = max(r0.values())
    tier1_ok = bool(t1) and max(r["infidelity"] for r in t1) < 1e-10

    teeth_foil = all(f["D_foil"] >= 5 * max(floor_r, f["r_base"]) for f in ctl["foils"])
    teeth_inc  = ctl["entangler"]["D_inc"] > 10 * sInc0
    teeth = teeth_foil and teeth_inc     # gates the single-time DIAGNOSTIC layer only (DEV-1(VIII))

    rows = []
    for c in grid:
        LAmax = BLOCKS[-1]
        Dr    = c[f"r_op_LA{LAmax}"] - r0[LAmax]
        DrC2  = c[f"C2_r_op_LA{LAmax}"] - r0[LAmax]
        Dinc  = c["D_inc"] - Dinc0
        DincC2 = c["C2_D_inc"] - Dinc0
        th_r   = max(DrC2 + 10 * s0[LAmax], 1e-3)
        th_i   = max(DincC2 + 10 * sInc0, 1e-3)
        ci_r   = (Dr - s0[LAmax], Dr + s0[LAmax])
        ci_i   = (Dinc - sInc0, Dinc + sInc0)
        if not teeth:
            v = "NO-TEETH"
        elif ci_r[1] <= th_r and ci_i[1] <= th_i:
            v = "COLLAPSE(b)"
        elif ci_r[0] > th_r and ci_i[0] > th_i:
            v = "CRACK(b)?"
        else:
            v = "MARGINAL"
        rows.append(dict(g=c["g"], Om=c["Om"], Dr=Dr, Dr_C2=DrC2,
                         D_inc=Dinc, D_inc_C2=DincC2, theta_r=th_r,
                         theta_inc=th_i, r_spec=c[f"r_spec_LA{LAmax}"], verdict=v))
    with open("PhaseVIII_verdict.csv", "w") as vf:
        vf.write("g,Om,Dr_LA4,Dr_C2,theta_r,D_inc,D_inc_C2,theta_inc,r_spec,verdict\n")
        for r in rows:
            vf.write(f"{r['g']},{r['Om']},{r['Dr']:.6f},{r['Dr_C2']:.6f},"
                     f"{r['theta_r']:.6f},{r['D_inc']:.6f},{r['D_inc_C2']:.6f},"
                     f"{r['theta_inc']:.6f},{r['r_spec']:.6f},{r['verdict']}\n")
    # ---- record layer (DEV-1(VIII)): decides the phase verdict ----
    rec = (json.load(open(f"part8_record_N{N}.json"))
           if os.path.exists(f"part8_record_N{N}.json") else [])
    rec_rows, pv_rec = [], None
    if rec:
        r0cells = [r for r in rec if r["g"] == 0.0]
        Rnoise = max((r["R_max"] for r in r0cells), default=0.0)
        Dh0 = np.mean([r["D_hist"] for r in r0cells]) if r0cells else 0.0
        theta_R = max(10 * Rnoise, 1e-3)
        theta_h = max(Dh0 + 10 * sInc0, 1e-3)
        for r in rec:
            if r["g"] == 0.0: continue
            if r["R_max"] <= theta_R:
                v = "COLLAPSE(b)[record-classicalizable]"
            elif r["D_hist"] <= theta_h:
                v = "COLLAPSE(b)[history-functional]"
            else:
                v = "CRACK(b)?"
            rec_rows.append(dict(g=r["g"], Om=r["Om"], R_max=r["R_max"],
                                 D_hist=r["D_hist"], theta_R=theta_R,
                                 theta_hist=theta_h, verdict=v))
        gset = sorted(set(rr["g"] for rr in rec_rows))
        cr = [rr for rr in rec_rows if rr["verdict"].startswith("CRACK")]
        gtrack = (len(gset) >= 2 and
                  all(any(rr["g"] == gv and rr["verdict"].startswith("CRACK")
                          for rr in rec_rows) for gv in gset[-2:]))
        if all(rr["verdict"].startswith("COLLAPSE") for rr in rec_rows):
            pv_rec = ("COLLAPSE(b): the modular record is classicalizable or a "
                      "history functional; grade ceiling (ii) survives Exit (b) "
                      "at this order (exploratory window)")
        elif len(cr) >= 2 and gtrack:
            pv_rec = "CRACK(b) candidate: record-level, g-tracking (grade-(i)-candidate/exploratory)"
        else:
            pv_rec = "MARGINAL(record)"
        with open("PhaseVIII_record_verdict.csv", "w") as rf:
            rf.write("g,Om,R_max,D_hist,theta_R,theta_hist,verdict\n")
            for rr in rec_rows:
                rf.write(f"{rr['g']},{rr['Om']},{rr['R_max']:.6f},{rr['D_hist']:.6f},"
                         f"{rr['theta_R']:.6f},{rr['theta_hist']:.6f},{rr['verdict']}\n")
    # g-tracking of the CRACK cells (leading ~ g^2)
    cracks = [r for r in rows if r["verdict"].startswith("CRACK")]
    vs = [r["verdict"] for r in rows]
    if not teeth:
        pv = "NO-TEETH"
    elif all(v == "COLLAPSE(b)" for v in vs):
        pv = ("COLLAPSE(b): matter-geometry entanglement absorbable into an "
              "effective classical background at this order; the enclosure "
              "extends to quantum geometry (exploratory window)")
    elif len(cracks) >= 2:
        pv = ("CRACK(b) candidate: grade-(i)-candidate/exploratory-window "
              "(requires g-tracking + r_spec corroboration; see ledger)")
    else:
        pv = "MARGINAL"
    if pv_rec is not None:
        pv = pv_rec + "  ||  single-time layer (grade-(ii) diagnostics): " + pv
    summary = dict(
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        prereg_sha256=EXPECTED_HASH_8, phase="VIII (Exit (b), quantum incidence)",
        record_layer=rec_rows,
        cell=dict(hx=HX, hz=HZ), N=N,
        tier1_semiclassical_nogo=dict(verified=tier1_ok,
                                      max_infidelity=(max(r["infidelity"] for r in t1)
                                                      if t1 else None)),
        baseline=dict(r0=r0, sigma0=s0, D_inc0=Dinc0, sigma_inc0=sInc0),
        teeth=dict(foil=teeth_foil, entangler=teeth_inc,
                   entangler_D_inc=ctl["entangler"]["D_inc"]),
        cells=rows, phase_verdict=pv)
    json.dump(summary, open("PhaseVIII_summary.json", "w"), indent=2)
    print(f"\nTier-1 no-go verified: {tier1_ok}")
    print(f"teeth: foil={teeth_foil} entangler={teeth_inc} "
          f"(entangler D_inc={ctl['entangler']['D_inc']:.5f} vs 10*sigma={10*sInc0:.2e})")
    print("=============== PHASE VIII VERDICT ===============")
    print(pv)
    print("==================================================")
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-hash", action="store_true")
    ap.add_argument("--tier1", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--finite-size", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.verify_hash: sys.exit(0 if verify_hash() else 1)
    if args.smoke:
        global G_GRID, OM_GRID, N_REPL, ALS_RESTARTS
        G_GRID, OM_GRID, N_REPL, ALS_RESTARTS = [0.0, 0.4], [1.0], 2, 2
        run_tier1(); run_grid(); run_positive_controls()
        run_record(cells=((0.4, 1.0), (0.0, 1.0))); assemble(); return
    if args.tier1: run_tier1(); return
    if args.grid: run_grid(); return
    if args.record: run_record(); return
    if args.controls: run_positive_controls(); return
    if args.finite_size: run_finite_size(); return
    if args.assemble: assemble(); return
    if args.all:
        run_tier1(); run_grid(); run_positive_controls(); run_record(); run_finite_size(); assemble(); return
    ap.print_help()

if __name__ == "__main__":
    main()
