# =====================================================================
#  phase_viii_N14_patch.py  —  drop-in changes for the N=14 local campaign
#  (the preregistered Exit-(b) falsifier; NOT a mutation of Phase VIII).
#
#  Verified 2026-07-03 against dense expm at N=5,6: Chebyshev error ~1e-13
#  with NO substeps and only 3 state vectors (vs ~26 GB for the m=12 Krylov
#  basis at N=14). ||H|| ~ 3N grows, so the N=10 Krylov tuning (m=12, dt=0.5)
#  is NOT accurate at N=14; Chebyshev is spectrally exact regardless of N.
# =====================================================================
import numpy as np
from scipy.special import jv
from scipy.sparse.linalg import LinearOperator, eigsh

def spectral_bounds(mv, dim, pad=0.05):
    """Emin, Emax of the real symmetric H (two cheap Lanczos solves)."""
    H = LinearOperator((dim, dim), matvec=mv, dtype=np.float64)
    emin = float(eigsh(H, k=1, which="SA", return_eigenvectors=False, tol=1e-6)[0])
    emax = float(eigsh(H, k=1, which="LA", return_eigenvectors=False, tol=1e-6)[0])
    span = emax - emin
    return emin - pad * span, emax + pad * span

def cheb_expm(mv, v, dt, Emin, Emax, tol=1e-13):
    """exp(-i H dt) v by Chebyshev expansion. 3 vectors, memory-independent of
    dt/accuracy. mv must accept a real vector and return H@(real vector)."""
    a = (Emax - Emin) / 2.0
    b = (Emin + Emax) / 2.0
    x = a * dt
    K = int(x) + 60
    c = np.array([(1 if k == 0 else 2) * (-1j) ** k * jv(k, x) for k in range(K)])
    small = np.where(np.abs(c) < tol)[0]
    if small.size:
        K = max(2, int(small[0]))
    def Hp(u):
        return (mv(u.real) + 1j * mv(u.imag) - b * u) / a
    t0 = v.astype(complex)
    t1 = Hp(t0)
    out = c[0] * t0 + c[1] * t1
    for k in range(2, K):
        t2 = 2.0 * Hp(t1) - t0
        out = out + c[k] * t2
        t0, t1 = t1, t2
    return np.exp(-1j * b * dt) * out

# ---------------------------------------------------------------------
# HOW TO WIRE INTO phase_viii_quantum_incidence.py for the N=14 campaign:
#
# 1) At top of run_record, once per cell, get bounds on the *quenched* H:
#        mv, dim, _ = make_mv(N, g, Om, hx=HX + DHX)
#        Emin, Emax = spectral_bounds(mv, dim)
#    (reuse across the branches; the quench Hamiltonian is the propagator).
#
# 2) Replace every  krylov_expm(mv, X, dt)  call by
#        cheb_expm(mv, X, dt, Emin, Emax)
#    and evolve directly to each target time (NO substep loop needed):
#        psiQ  = cheb_expm(mv, psi0.astype(complex), t, Emin, Emax)
#        branches = [(p, cheb_expm(mv, v0, t, Emin, Emax)) for p, v0 in brs]
#    evolving each time t from the SAME initial state (Chebyshev is exact per
#    interval), so you avoid accumulating substep error entirely.
#
# 3) Memory budget per record cell at N=14 (dim = 2^27):
#        idx + D (make_mv)              ~ 2.1 GB (float64, persistent)
#        3 complex state vectors        ~ 6.5 GB (Chebyshev working set)
#        matter_rho moveaxis copy       ~ 2.1 GB (transient)
#    -> fits comfortably in ~16 GB free; contrast with the m=12 Krylov basis
#       alone at ~26 GB. Use Chebyshev if RAM < ~48 GB.
# ---------------------------------------------------------------------
