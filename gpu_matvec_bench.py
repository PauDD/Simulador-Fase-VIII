#!/usr/bin/env python3
# Microbenchmark: GPU matvec speed at N=14 (run BEFORE the long campaign).
# Old flip+reshape(-1) was ~3 s/matvec on GPU (non-coalesced). The new
# coalesced (A,2,B) in-place swap should be << 0.3 s/matvec. If it is, the
# ground state (~100-200 matvecs) is seconds and the campaign is ~1-2 h.
import time, numpy as np
import run_phaseVIII_N14 as R
try:
    import cupy as cp
except Exception as e:
    print("no cupy:", e); raise SystemExit

N = 14; xp = cp
mv, dim = R.make_mv(N, 0.4, 1.0, R.HX, xp)          # uses the coalesced swap matvec
v = xp.asarray(np.random.default_rng(0).normal(size=dim).astype(xp.float32))
# warm-up (kernel compile / pool alloc)
for _ in range(2): v = mv(v); cp.cuda.Stream.null.synchronize()
v = v / xp.linalg.norm(v)
t = time.time(); reps = 20
for _ in range(reps): v = mv(v)
cp.cuda.Stream.null.synchronize()
ms = 1000 * (time.time() - t) / reps
print(f"N={N} dim=2^{2*N-1} float32: {ms:.1f} ms/matvec on GPU")
print(f"  -> ground state (~150 matvecs): ~{150*ms/1000:.0f} s")
print(f"  -> one record cell evolution (~1900 matvecs): ~{1900*ms/1000/60:.1f} min")
print("GOOD if ms/matvec < ~300; if it is ~1000+ the flip pattern is still slow.")
print("VRAM used (GB):", round(cp.get_default_memory_pool().used_bytes()/1e9, 2))
