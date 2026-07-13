#!/usr/bin/env python3
# =====================================================================
#  phase_vii_mps_strongcoupling.py
#  Phase VII - Interacting (strong-coupling) modular probe by DMRG/MPS.
#
#  Project: Rigidez de la Incidencia Geometrica.
#  SCOPE: interacting flat-space 1+1 QFT; NO gravity/backreaction/QG.
#         Exit (a) of Proposition 2 (coupling axis). Phase VII, exploratory.
#
#  Object : K_A = -log rho_A of a centered bulk block A, ground state of the
#           mixed-field Ising chain (interacting, non-integrable, gapped), DMRG/MPS.
#  Horn-B : interacting Bisognano-Wichmann family = identity (log Z) + local
#           weighting of the model's OWN local energy density + first descendants.
#  Metric : state-weighted (GNS/KMS) inner product  <A,B>_rho = Re Tr(rho A B)
#           (DEV-5; zero-modes suppressed by weight, not excised).
#  Discriminator : r_op = ||K - P_BW[K]||_rho / ||P_BW[K]||_rho, double-extrapolated
#                  (chi->inf at each L_A, THEN L_A->inf).  Co-primary: r_spec.
#
#  Symmetric apparatus; preregistered decision rule applied verbatim (frozen
#  theta) PLUS the DEV-6 post-hoc reading (theta* = 1e-3, contrast teeth);
#  both graded COMP.  Deviations DEV-1..DEV-6 in preregistration section 7.
#  Frozen physics (SHA-256 5c53a0..fc09f): J=1, N=40, LA in {2..6}, cutoff 1e-13,
#  tol 1e-12, chi-grid {1,1.5,2,3,4}x2^LA + subrank {0.5,0.75}x2^LA, 7 regimes,
#  BW-min/BW-ext, gamma=0.5 foil, seed 20260630, n_boot 400.
# =====================================================================
import os, sys, json, hashlib, datetime, argparse, csv
import numpy as np
import quimb as qu
import quimb.tensor as qtn
from scipy.optimize import curve_fit

# ----------------------------- FROZEN constants ----------------------
SEED          = 20260630
J             = 1.0
N_CHAIN       = 40
N_CHAIN_CHECK = 48
LA_LIST       = [2, 3, 4, 5, 6]
NBOOT         = 400
DMRG_CUTOFF   = 1e-13
DMRG_TOL      = 1e-12
DMRG_SWEEPS   = 40           # implementation cap only; tol governs stopping
GAMMA_FOIL    = 0.5
EXPECTED_HASH = "5c53a0c0153e0bfbf64056bdb6e43b965500189784e5ee8bd9ae8e9748fcf09f"
# --- DEV parameters ---
TAU_REL       = 1e-10        # reported support cut (relative to lambda_max)
K_SUPP_ABS    = 1e-14        # absolute support for -log (kernel -> 0, weight-killed)
SAT_FLAG      = 0.70         # DEV-4 fit-saturation flag (rank / eff_dim)
THETA_STAR    = 1e-3         # DEV-6 reading (b): uncontaminated frozen minimum
TEETH_FACTOR  = 3.0          # operational reading of ">>" for teeth checks

sX = np.array(qu.pauli('X'), dtype=complex)
sY = np.array(qu.pauli('Y'), dtype=complex)
sZ = np.array(qu.pauli('Z'), dtype=complex)
I2 = np.eye(2, dtype=complex)

REGIMES = {
    "Neg-free": dict(hx=1.5, hz=0.0, role="control"),
    "Neg-CFT" : dict(hx=1.0, hz=0.0, role="control"),
    "Neg-E8"  : dict(hx=1.0, hz=0.10, role="diagnostic"),
    "T1"      : dict(hx=0.5, hz=0.5, role="target"),
    "T2"      : dict(hx=1.5, hz=0.5, role="target"),
    "T3"      : dict(hx=0.5, hz=1.0, role="target"),
    "T4"      : dict(hx=1.5, hz=1.0, role="target"),
}

# --------------------------- prereg hash -----------------------------
def verify_hash(path="preregistration_PhaseVII.md"):
    txt = open(path, "r", encoding="utf-8").read()
    frozen = txt.split("<!-- ===== HASH BOUNDARY")[0]
    lines = [ln for ln in frozen.splitlines()
             if not ln.strip().startswith("**SHA-256(§1")
             and "frozen block above the HASH BOUNDARY" not in ln
             and "reproducible via the runner" not in ln]
    recon = "\n".join(lines).rstrip() + "\n"
    h = hashlib.sha256(recon.encode("utf-8")).hexdigest()
    ok = (h == EXPECTED_HASH)
    print(f"SHA-256(§1-§6) recomputed = {h}")
    print(f"expected                  = {EXPECTED_HASH}")
    print("HASH OK" if ok else "HASH MISMATCH")
    return ok

# --------------------------- DMRG ground state -----------------------
def _solve_gs(N, hx, hz, chi):
    H = qtn.SpinHam1D(S=1/2)
    H.add_term(-J, sZ, sZ)
    H.add_term(-hx, sX)
    H.add_term(-hz, sZ)
    M = H.build_mpo(N)
    dmrg = qtn.DMRG2(M, bond_dims=int(chi), cutoffs=DMRG_CUTOFF)
    dmrg.solve(tol=DMRG_TOL, max_sweeps=DMRG_SWEEPS, verbosity=0)
    return dmrg.state, float(dmrg.energy)

class GSCache:
    """DEV-3: solve DMRG once per distinct chi; reuse the identical converged
    state for all chi >= maxbond. A solved cap c0 is 'converged' iff its realized
    maxbond mb0 < c0 (variational optimum did not saturate the cap)."""
    def __init__(self, N, hx, hz):
        self.N, self.hx, self.hz = N, hx, hz
        self.cache = {}   # chi -> (psi, E, mb)
    def get(self, chi):
        chi = int(chi)
        if chi in self.cache:
            return self.cache[chi]
        for c0 in sorted(self.cache):
            psi, E, mb0 = self.cache[c0]
            if mb0 < c0 and chi >= mb0:
                self.cache[chi] = (psi, E, mb0)
                return self.cache[chi]
        psi, E = _solve_gs(self.N, self.hx, self.hz, chi)
        mb = int(max(psi.bond_sizes()))
        self.cache[chi] = (psi, E, mb)
        return self.cache[chi]

def block_rho(psi, N, LA):
    start = (N - LA) // 2
    block = list(range(start, start + LA))
    rho = np.array(psi.partial_trace_to_mpo(block).to_dense())
    rho = 0.5 * (rho + rho.conj().T)
    return rho / np.trace(rho).real

# --------------------------- BW reference family ---------------------
def _embed(op_list, sites, LA):
    op_at = dict(zip(sites, op_list))
    mats = [op_at.get(r, I2) for r in range(LA)]
    M = mats[0]
    for m in mats[1:]:
        M = np.kron(M, m)
    return M

def bw_family(LA, family):
    """Identity (log Z; DEV-5) + local energy-density weighting; 'ext' adds
    first descendants. Returns list of (name, dense op)."""
    ops = [("Id", np.eye(2**LA, dtype=complex))]
    for r in range(LA):
        ops.append((f"X_{r}", _embed([sX], [r], LA)))
        ops.append((f"Z_{r}", _embed([sZ], [r], LA)))
    for r in range(LA - 1):
        ops.append((f"ZZ_{r}", _embed([sZ, sZ], [r, r + 1], LA)))
    if family == "ext":
        for r in range(LA - 1):
            ops.append((f"XX_{r}", _embed([sX, sX], [r, r + 1], LA)))
            ops.append((f"YY_{r}", _embed([sY, sY], [r, r + 1], LA)))
        for r in range(LA - 2):
            ops.append((f"ZZnn_{r}", _embed([sZ, sZ], [r, r + 2], LA)))
    return ops

def foil_string(LA):
    """Non-local X Z...Z X string spanning the block (unit rho-norm automatic:
    S^2 = I)."""
    oplist = [sX] + [sZ] * (LA - 2) + [sX]
    return _embed(oplist, list(range(LA)), LA)

# --------------------------- rho-weighted projection ------------------
def _eig_state(rho):
    w, V = np.linalg.eigh(rho)
    w = np.clip(w, 0.0, None)
    w = w / w.sum()
    return w, V            # ascending

def _K_diag(w):
    logl = np.zeros_like(w)
    m = w > K_SUPP_ABS
    logl[m] = -np.log(w[m])
    return logl            # K_A eigenvalues; 0 on kernel (weight-killed)

def rho_project(rho, LA, family, extra=None, gamma=0.0):
    """Least squares of K (or foiled K) onto span(bw_family) in the GNS metric
    <A,B>_rho = Re Tr(rho A B), via row-weighted vectorization + QR lstsq.
    Returns dict(r_op, rank, cond, sat, supp, P_eigenbasis, w, foil_norm)."""
    d = rho.shape[0]
    w, V = _eig_state(rho)
    K = np.diag(_K_diag(w)).astype(complex)
    ops = [(nm, V.conj().T @ O @ V) for nm, O in bw_family(LA, family)]
    sw = np.sqrt(w)[:, None]
    def vecw(A):
        Aw = sw * A
        return np.concatenate([Aw.real.ravel(), Aw.imag.ravel()])
    def ipr(A, B):
        return float(np.real(np.sum((w[:, None] * A) * B.T)))   # Re Tr(D A B)
    foil_norm = 0.0
    if extra is not None:
        Sp = V.conj().T @ extra @ V
        nS = np.sqrt(max(ipr(Sp, Sp), 1e-30))
        foil_norm = nS
        Kn = np.sqrt(max(ipr(K, K), 0.0))
        K = K + gamma * Kn * (Sp / nS)
    M = np.array([vecw(O) for _, O in ops]).T
    b = vecw(K)
    c, res, rank, sv = np.linalg.lstsq(M, b, rcond=None)
    fit = M @ c
    nf = np.linalg.norm(fit)
    r_op = float(np.linalg.norm(b - fit) / nf) if nf > 1e-14 else float("inf")
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    s = int((w > TAU_REL * w[-1]).sum())
    eff_dim = d * d - (d - s) * (d - s)
    sat = float(rank / eff_dim)
    P = sum(ci * O for ci, (_, O) in zip(c, ops))     # eigenbasis of rho
    return dict(r_op=r_op, rank=int(rank), cond=cond, sat=sat, supp=s,
                P=P, w=w, coeffs={nm: float(ci) for (nm, _), ci in zip(ops, c)},
                foil_norm=foil_norm)

def r_spec_metric(w, P):
    """Co-primary (DEV-2): lowest m true entanglement levels vs the support
    compression of the fitted BW operator, shift-normalized."""
    idx = np.argsort(w)[::-1]                 # descending weight
    sup = idx[w[idx] > TAU_REL * w.max()]
    s = len(sup)
    m = min(8, s)
    xi_true = -np.log(w[sup][:m]); xi_true = xi_true - xi_true[0]
    Ps = P[np.ix_(sup, sup)]
    xi_fit = np.sort(np.linalg.eigvalsh(0.5 * (Ps + Ps.conj().T)))[:m]
    xi_fit = xi_fit - xi_fit[0]
    den = np.linalg.norm(xi_true)
    return float(np.linalg.norm(xi_true - xi_fit) / den) if den > 0 else 0.0

# --------------------------- single measurement ----------------------
def measure_from_state(psi, N, LA, chi):
    rho = block_rho(psi, N, LA)
    ext = rho_project(rho, LA, "ext")
    mn  = rho_project(rho, LA, "min")
    rs  = r_spec_metric(ext["w"], ext["P"])
    lam_min = float(np.linalg.eigvalsh(rho).min())
    return dict(r_op_ext=ext["r_op"], r_op_min=mn["r_op"], r_spec=rs,
                supp=ext["supp"], sat_ext=ext["sat"], cond_ext=ext["cond"],
                rank_ext=ext["rank"], lam_min=lam_min, railed=int(chi < 2**LA))

def foil_from_state(psi, N, LA):
    rho = block_rho(psi, N, LA)
    base = rho_project(rho, LA, "ext")
    foil = rho_project(rho, LA, "ext", extra=foil_string(LA), gamma=GAMMA_FOIL)
    return float(foil["r_op"]), float(base["r_op"]), float(foil["foil_norm"])

# --------------------------- extrapolation ---------------------------
def _pow(x, r, A, p):  return r + A * np.power(x, -p)
def _exp(x, r, A, b):  return r + A * np.exp(-b * x)

def fit_curve(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) == 1 or np.allclose(y, y[0]):
        return dict(kind="flat", popt=None, resid=np.zeros_like(y), ssr=0.0,
                    r_inf=float(y[-1]), expo=np.nan, f=None)
    best = None
    for f, p0, lo, hi, kind in [
        (_pow, [y[-1], y[0]-y[-1], 1.0],  [-1, -1e3, 0.05], [10, 1e3, 8.0], "pow"),
        (_exp, [y[-1], y[0]-y[-1], 0.05], [-1, -1e3, 1e-3], [10, 1e3, 5.0], "exp"),
    ]:
        try:
            popt, _ = curve_fit(f, x, y, p0=p0, bounds=(lo, hi), maxfev=20000)
            resid = y - f(x, *popt); ssr = float(np.sum(resid**2))
            if best is None or ssr < best["ssr"]:
                best = dict(kind=kind, popt=popt, resid=resid, ssr=ssr,
                            r_inf=float(popt[0]), expo=float(popt[2]), f=f)
        except Exception:
            continue
    if best is None:
        best = dict(kind="last", popt=None, resid=np.zeros_like(y), ssr=0.0,
                    r_inf=float(y[-1]), expo=np.nan, f=None)
    # envelope guard: an asymptote far outside the observed envelope is a
    # short-window fit artifact -> fall back to the last (most continuum) point.
    rng_y = float(max(y) - min(y))
    lo_env, hi_env = min(y) - rng_y - 0.1, max(y) + rng_y + 0.1
    if not (lo_env <= best["r_inf"] <= hi_env):
        best = dict(kind=best["kind"] + "!win", popt=None,
                    resid=np.asarray(y) - float(y[-1]), ssr=best["ssr"],
                    r_inf=float(y[-1]), expo=np.nan, f=None)
    return best

def bootstrap_fit(x, y, fit, n=NBOOT, rng=None):
    if rng is None: rng = np.random.default_rng(SEED)
    if fit["f"] is None:
        return np.full(n, fit["r_inf"])
    yhat = fit["f"](np.asarray(x, float), *fit["popt"]); resid = fit["resid"]
    out = np.empty(n)
    for k in range(n):
        yb = yhat + rng.choice(resid, size=len(resid), replace=True)
        try:
            out[k] = fit_curve(x, yb)["r_inf"]
        except Exception:
            out[k] = fit["r_inf"]
    return out

def chi_grid(LA):
    base = 2 ** LA
    full = sorted(set(int(round(f * base)) for f in (1.0, 1.5, 2.0, 3.0, 4.0)))
    sub  = sorted(set(int(round(f * base)) for f in (0.5, 0.75)))
    return sub, full

# --------------------------- per-regime run --------------------------
def run_regime(name, N=N_CHAIN, tag=""):
    cfg = REGIMES[name]
    rng = np.random.default_rng(SEED)
    gs = GSCache(N, cfg['hx'], cfg['hz'])
    print(f"=== {name} hx={cfg['hx']} hz={cfg['hz']} ({cfg['role']}) N={N} ===", flush=True)
    raw_rows = []
    la_res = {}
    for LA in LA_LIST:
        sub, full = chi_grid(LA)
        xs, ye, ym, ysp = [], [], [], []
        for chi in sub + full:
            psi, E, mb = gs.get(chi)
            m = measure_from_state(psi, N, LA, chi)
            raw_rows.append(dict(regime=name, hx=cfg['hx'], hz=cfg['hz'], N=N,
                                 LA=LA, chi=chi, maxbond=mb, E=E, **m))
            t = "sub" if chi < 2**LA else "ful"
            print(f"  LA={LA} chi={chi:4d}[{t}] mb={mb:3d} s={m['supp']:2d} "
                  f"r_ext={m['r_op_ext']:.5f} r_min={m['r_op_min']:.5f} "
                  f"r_spec={m['r_spec']:.5f} sat={m['sat_ext']:.3f}", flush=True)
            if chi >= 2**LA:
                xs.append(chi); ye.append(m['r_op_ext'])
                ym.append(m['r_op_min']); ysp.append(m['r_spec'])
        fe = fit_curve(xs, ye); fm = fit_curve(xs, ym)
        boot = bootstrap_fit(xs, ye, fe, rng=rng)
        la_res[LA] = dict(r_inf=fe['r_inf'], boot=boot.tolist(), expo=fe['expo'],
                          kind=fe['kind'], r_min=fm['r_inf'],
                          r_spec=float(ysp[-1]),
                          sat=float(raw_rows[-1]['sat_ext']),
                          supp=int(raw_rows[-1]['supp']))
        print(f"  -> LA={LA} chi->inf r_ext={fe['r_inf']:.5f}({fe['kind']}) "
              f"r_min={fm['r_inf']:.5f} r_spec={ysp[-1]:.5f}", flush=True)
    # L_A -> inf (nested bootstrap: chi-extrap + L_A-fit residual)
    LAs = np.array(LA_LIST, float)
    yla = np.array([la_res[L]['r_inf'] for L in LA_LIST])
    fitL = fit_curve(LAs, yla)
    resL = fitL['resid'] if len(np.atleast_1d(fitL['resid'])) == len(LAs) else (yla - yla.mean())
    final = np.empty(NBOOT)
    for k in range(NBOOT):
        yb = np.array([rng.choice(np.array(la_res[L]['boot'])) for L in LA_LIST])
        yb = yb + rng.choice(np.asarray(resL, float), size=len(yb), replace=True)
        final[k] = fit_curve(LAs, yb)['r_inf']
    r_inf = float(fitL['r_inf'])
    ci_lo, ci_hi = [float(v) for v in np.percentile(final, [16, 84])]
    r_min_inf = float(fit_curve(LAs, np.array([la_res[L]['r_min'] for L in LA_LIST]))['r_inf'])
    r_spec_inf = float(la_res[LA_LIST[-1]]['r_spec'])
    sat_max = float(max(la_res[L]['sat'] for L in LA_LIST))
    supp_max = int(max(la_res[L]['supp'] for L in LA_LIST))
    out = dict(regime=name, hx=cfg['hx'], hz=cfg['hz'], role=cfg['role'], N=N,
               r_inf=r_inf, ci_lo=ci_lo, ci_hi=ci_hi, r_min_inf=r_min_inf,
               r_spec=r_spec_inf, expo_LA=float(fitL['expo']) if fitL['expo']==fitL['expo'] else -1.0,
               kind_LA=fitL['kind'], sat_max=sat_max, supp_max=supp_max,
               la_res={str(k): {kk: vv for kk, vv in v.items() if kk != 'boot'}
                       for k, v in la_res.items()},
               raw=raw_rows)
    print(f"  ==> {name}: r_inf={r_inf:.5f} CI[{ci_lo:.5f},{ci_hi:.5f}] "
          f"r_min={r_min_inf:.5f} r_spec={r_spec_inf:.5f}", flush=True)
    json.dump(out, open(f"part_{name}{tag}.json", "w"), indent=2)
    return out

def run_foil(N=N_CHAIN):
    """Positive control on the T1 ground state (frozen gamma=0.5), plus the
    same-cell baseline for the contrast D_foil (DEV-6 reading (b))."""
    cfg = REGIMES["T1"]
    gs = GSCache(N, cfg['hx'], cfg['hz'])
    rows = []
    print("=== Pos-FOIL (teeth; gamma=0.5) ===", flush=True)
    for LA in (3, 4, 5, 6):
        for chi in (2**LA, 2 * 2**LA, 4 * 2**LA):
            psi, E, mb = gs.get(chi)
            rf, rb, nA = foil_from_state(psi, N, LA)
            rows.append(dict(LA=LA, chi=chi, r_op_foil=rf, r_op_base=rb,
                             D_foil=rf - rb, string_rho_norm=nA))
            print(f"  FOIL LA={LA} chi={chi:4d} r_foil={rf:.4f} r_base={rb:.5f} "
                  f"D={rf-rb:.4f} |S|_rho={nA:.3f}", flush=True)
    json.dump(rows, open("part_FOIL.json", "w"), indent=2)
    return rows

def run_finite_size():
    """Frozen finite-size check at N=48 for one gapped target cell (T2)."""
    return run_regime("T2", N=N_CHAIN_CHECK, tag="_N48")

# --------------------------- assembly / verdict ----------------------
def assemble():
    S = {}
    for name in REGIMES:
        p = f"part_{name}.json"
        if os.path.exists(p):
            S[name] = json.load(open(p))
    foil = json.load(open("part_FOIL.json")) if os.path.exists("part_FOIL.json") else []
    n48 = json.load(open("part_T2_N48.json")) if os.path.exists("part_T2_N48.json") else None

    floor = max(S["Neg-free"]["r_inf"], S["Neg-CFT"]["r_inf"])
    theta_frozen = max(10 * floor, 1e-3)
    foil_ok = [r for r in foil if np.isfinite(r["r_op_foil"])]
    foil_min = min([r["r_op_foil"] for r in foil_ok], default=float('nan'))
    D_min = min([r["D_foil"] for r in foil_ok], default=float('nan'))
    teeth_frozen = bool(foil_min >= TEETH_FACTOR * theta_frozen)
    teeth_star   = bool(foil_min >= TEETH_FACTOR * THETA_STAR and
                        all(r["D_foil"] > 5 * r["r_op_base"] for r in foil_ok))

    def cell_verdict(s, theta, teeth):
        if not teeth:
            return "NO-TEETH"
        if s["sat_max"] >= SAT_FLAG:
            return "MARGINAL(insufficient-support)"
        if s["ci_hi"] <= theta:
            return "COLLAPSE"
        if s["ci_lo"] > theta:
            return "CRACK(ii-irred?)"
        return "MARGINAL"

    raw_all = []
    for name in S:
        raw_all += S[name]["raw"]
    if n48: raw_all += n48["raw"]
    with open("PhaseVII_raw.csv", "w", newline="") as rf:
        wtr = csv.DictWriter(rf, fieldnames=list(raw_all[0].keys()))
        wtr.writeheader(); wtr.writerows(raw_all)

    with open("PhaseVII_chi_extrap.csv", "w", newline="") as cf:
        cf.write("regime,hx,hz,N,LA,r_ext_inf,fit_kind,expo,r_min_inf,r_spec,sat,supp\n")
        allS = dict(S)
        if n48: allS["T2_N48"] = n48
        for name, s in allS.items():
            for L in LA_LIST:
                d = s["la_res"][str(L)]
                cf.write(f"{name},{s['hx']},{s['hz']},{s['N']},{L},"
                         f"{d['r_inf']:.6f},{d['kind']},{d['expo']:.4f},"
                         f"{d['r_min']:.6f},{d['r_spec']:.6f},{d['sat']:.4f},{d['supp']}\n")

    with open("PhaseVII_verdict.csv", "w", newline="") as vf:
        vf.write("regime,hx,hz,r_inf,ci_lo,ci_hi,r_min_inf,r_spec,sat_max,"
                 "theta_frozen,verdict_frozen,theta_star,verdict_star\n")
        for name in REGIMES:
            if name not in S: continue
            s = S[name]
            if s["role"] == "control":
                vf_frozen = vf_star = ("FLOOR" if name != "Neg-E8" else "DIAG")
            elif s["role"] == "diagnostic":
                vf_frozen = cell_verdict(s, theta_frozen, teeth_frozen) + "[diag]"
                vf_star   = cell_verdict(s, THETA_STAR, teeth_star) + "[diag]"
            else:
                vf_frozen = cell_verdict(s, theta_frozen, teeth_frozen)
                vf_star   = cell_verdict(s, THETA_STAR, teeth_star)
            s["verdict_frozen"], s["verdict_star"] = vf_frozen, vf_star
            vf.write(f"{name},{s['hx']},{s['hz']},{s['r_inf']:.5f},{s['ci_lo']:.5f},"
                     f"{s['ci_hi']:.5f},{s['r_min_inf']:.5f},{s['r_spec']:.5f},"
                     f"{s['sat_max']:.3f},{theta_frozen:.5f},{vf_frozen},"
                     f"{THETA_STAR:.5f},{vf_star}\n")

    with open("PhaseVII_controls.csv", "w", newline="") as cf:
        cf.write("name,hx,hz,role,r_inf,ci_lo,ci_hi,r_min_inf,r_spec,sat_max\n")
        for name in ["Neg-free", "Neg-CFT", "Neg-E8"]:
            if name not in S: continue
            s = S[name]
            cf.write(f"{name},{s['hx']},{s['hz']},{s['role']},{s['r_inf']:.5f},"
                     f"{s['ci_lo']:.5f},{s['ci_hi']:.5f},{s['r_min_inf']:.5f},"
                     f"{s['r_spec']:.5f},{s['sat_max']:.3f}\n")
        for r in foil:
            cf.write(f"FOIL_LA{r['LA']}_chi{r['chi']},0.5,0.5,positive-control,"
                     f"{r['r_op_foil']:.5f},,,{r['r_op_base']:.5f},"
                     f"{r['D_foil']:.5f},{r['string_rho_norm']:.3f}\n")

    def rr(n): return S[n]["r_inf"] if n in S else float('nan')
    hz_track = dict(T3_gt_T1=bool(rr("T3") > rr("T1")),
                    T4_gt_T2=bool(rr("T4") > rr("T2")),
                    values={k: rr(k) for k in ("T1", "T2", "T3", "T4")})

    targets = [k for k in REGIMES if REGIMES[k]["role"] == "target" and k in S]
    def phase(v_key, teeth):
        tv = [S[k][v_key] for k in targets]
        if not teeth:
            return "NO-TEETH: per section 3 no null is trusted under this reading"
        if all(v == "COLLAPSE" for v in tv):
            return "COLLAPSE (third verdict extends to the coupling axis)"
        if any(v.startswith("CRACK") for v in tv):
            return ("CRACK candidate (grade-(ii)-irreducible; requires h_z-tracking "
                    "+ r_spec corroboration + no chi-artifact)")
        return "MARGINAL"

    summary = dict(
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        scope="interacting flat 1+1; NO gravity; Exit (a) of Prop. 2",
        prereg_sha256=EXPECTED_HASH,
        deviations=["DEV-1 support rank-deficiency", "DEV-2 support LSQ (superseded)",
                    "DEV-3 convergence-aware cache", "DEV-4 fit-saturation watch",
                    "DEV-5 rho-weighted GNS metric + identity in family",
                    "DEV-6 frozen-theta unsatisfiable; two-reading protocol"],
        config=dict(seed=SEED, J=J, N=N_CHAIN, LA_list=LA_LIST, n_boot=NBOOT,
                    gamma_foil=GAMMA_FOIL, tau_rel=TAU_REL,
                    cutoff=DMRG_CUTOFF, tol=DMRG_TOL, teeth_factor=TEETH_FACTOR),
        floor=floor, theta_frozen=theta_frozen, theta_star=THETA_STAR,
        foil_min=foil_min, D_foil_min=D_min,
        teeth_frozen=teeth_frozen, teeth_star=teeth_star,
        hz_tracking=hz_track,
        finite_size_check=(dict(regime="T2", N=n48["N"], r_inf=n48["r_inf"],
                                ci_lo=n48["ci_lo"], ci_hi=n48["ci_hi"])
                           if n48 else None),
        per_regime={k: {kk: vv for kk, vv in S[k].items() if kk not in ("raw", "la_res")}
                    for k in S},
        phase_verdict_frozen=phase("verdict_frozen", teeth_frozen),
        phase_verdict_star=phase("verdict_star", teeth_star))
    json.dump(summary, open("PhaseVII_summary.json", "w"), indent=2)
    print(f"\nfloor={floor:.5f}  theta_frozen={theta_frozen:.5f}  theta*={THETA_STAR}")
    print(f"FOIL: min r={foil_min:.4f}  min D={D_min:.4f}  "
          f"teeth(frozen)={teeth_frozen}  teeth(*)={teeth_star}")
    print("hz-tracking:", hz_track)
    if n48:
        print(f"finite-size T2@N=48: r_inf={n48['r_inf']:.5f} "
              f"CI[{n48['ci_lo']:.5f},{n48['ci_hi']:.5f}]")
    print("=============== PHASE VII VERDICT ===============")
    print("frozen rule :", summary["phase_verdict_frozen"])
    print("reading (b) :", summary["phase_verdict_star"])
    print("=================================================")
    return summary

# --------------------------- main ------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-hash", action="store_true")
    ap.add_argument("--regime", type=str, default=None)
    ap.add_argument("--foil", action="store_true")
    ap.add_argument("--finite-size", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="run everything sequentially then assemble (local use)")
    ap.add_argument("--smoke", type=str, default=None)
    args = ap.parse_args()
    if args.verify_hash: sys.exit(0 if verify_hash() else 1)
    if args.smoke:
        global LA_LIST
        LA_LIST = [2, 3, 4]
        run_regime(args.smoke); return
    if args.regime: run_regime(args.regime); return
    if args.foil: run_foil(); return
    if args.finite_size: run_finite_size(); return
    if args.all:
        for r in REGIMES: run_regime(r)
        run_foil(); run_finite_size(); assemble(); return
    if args.assemble: assemble(); return
    ap.print_help()

if __name__ == "__main__":
    main()
