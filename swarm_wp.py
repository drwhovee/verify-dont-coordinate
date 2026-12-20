"""Replication code for 'Verify, Don't Coordinate?' (Hunter, working paper).
Regenerates every table (tables/*.tex) and figure (figures/*.pdf).
Usage: python swarm_wp.py OUTDIR
"""
import sys, os, json
import numpy as np
from scipy import integrate, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True)
NUM = {}

_aN = {}
def aN(N):
    """E[max of N iid N(0,1)]."""
    if N not in _aN:
        f = lambda x: x * N * stats.norm.pdf(x) * stats.norm.cdf(x) ** (N - 1)
        _aN[N] = integrate.quad(f, -12, 12, limit=200)[0]
    return _aN[N]

def sel(D, noise):
    """Selection term a_N-free: D/sqrt(D+noise) (Proposition 1)."""
    return D / np.sqrt(D + noise) if D > 0 else 0.0

def write(name, s):
    open(f"{OUT}/tables/{name}.tex", "w").write(s)

# ---------------- Table 1: a_N ----------------
Ns = [2, 4, 8, 16, 32, 64, 128, 256]
write("tab_aN", " & ".join(f"{N}" for N in Ns) + r" \\ \midrule" "\n" +
      " & ".join(f"{aN(N):.3f}" for N in Ns) + r" \\")
NUM["elast_4_8"] = np.log(aN(8) / aN(4)) / np.log(2)
NUM["elast_128_256"] = np.log(aN(256) / aN(128)) / np.log(2)
write("elast48", f"{NUM['elast_4_8']:.2f}"); write("elast128", f"{NUM['elast_128_256']:.2f}")

# ---------------- Table 2: Monte Carlo check of Proposition 1 ----------------
rng = np.random.default_rng(20261217)
rows = []
for (N, s, r, w) in [(4, 1.0, 0.0, 0.0), (8, 1.0, 0.3, 0.5), (16, 1.0, 0.6, 1.0), (32, 1.5, 0.2, 2.0), (64, 1.0, 0.8, 0.25)]:
    R = 200_000
    Z = rng.standard_normal((R, 1)); e = rng.standard_normal((R, N)); eta = rng.standard_normal((R, N)) * w
    q = s * (np.sqrt(r) * Z + np.sqrt(1 - r) * e); sc = q + eta
    v = q[np.arange(R), sc.argmax(1)]
    D = s * s * (1 - r)
    rows.append(f"{N} & {s:.1f} & {r:.1f} & {w:.2f} & {v.mean():.4f} ({v.std()/np.sqrt(R):.4f}) & {aN(N)*sel(D, w*w):.4f} \\\\")
write("tab_mc", "\n".join(rows))

# ---------------- Table 3 / Fig 1: beta* under relative noise (Prop 2) ----------------
def beta_rel(N, rho0, tau, sigma=1.0, gamma=1.0):
    S = sigma * np.sqrt(1 - rho0)
    return max(0.0, 1 - aN(N) * S / (2 * gamma * np.sqrt(1 + tau * tau)))
rows = []
for rho0, tau in [(0.2, 0), (0.5, 0), (0.8, 0), (0.5, 1), (0.5, 2)]:
    rows.append(f"{rho0:.1f} & {tau:.0f} & " + " & ".join(f"{beta_rel(N, rho0, tau):.2f}" for N in [4, 16, 64, 256]) + r" \\")
write("tab_beta_rel", "\n".join(rows))
fig, ax = plt.subplots(figsize=(5.2, 3.4))
Ngrid = [2, 4, 8, 16, 32, 64, 128, 256]
for rho0, ls in [(0.2, "-"), (0.5, "--"), (0.8, ":")]:
    ax.plot(Ngrid, [beta_rel(N, rho0, 0) for N in Ngrid], ls, color="k", label=fr"$\rho_0={rho0}$")
ax.set_xscale("log", base=2); ax.set_xlabel("Swarm size $N$"); ax.set_ylabel(r"Optimal sharing $\beta^*$")
ax.set_ylim(0, 1); ax.legend(frameon=False); ax.set_title("Perfect verifier, $\\sigma=\\gamma=1$", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig_beta_N.pdf"); plt.close(fig)

# ---------------- Table 4 / Fig 2: beta* under absolute noise (Prop 3) ----------------
bs = np.linspace(0, 1, 2001)
def W_abs(N, rho0, w, sigma=1.0, gamma=1.0, lamG=0.0, K=1):
    S = sigma * np.sqrt(1 - rho0); u2 = (S * (1 - bs)) ** 2
    noise = lamG + w * w / K
    with np.errstate(invalid="ignore", divide="ignore"):
        selt = np.where(u2 > 0, u2 / np.sqrt(u2 + noise + 1e-300), 0.0)
    return gamma * (1 - (1 - bs) ** 2) + aN(N) * selt
def beta_abs(N, rho0, w, **k):
    return bs[np.argmax(W_abs(N, rho0, w, **k))]
ws = [0, 0.25, 0.5, 0.75, 1.0, 1.5]
rows = []
for N in [4, 16, 64]:
    rows.append(f"{N} & " + " & ".join(f"{beta_abs(N, 0.5, w):.2f}" for w in ws) + r" \\")
write("tab_beta_abs", "\n".join(rows))
fig, ax = plt.subplots(figsize=(5.2, 3.4))
wgrid = np.linspace(0, 2, 161)
for N, ls in [(4, "-"), (16, "--"), (64, ":")]:
    ax.plot(wgrid, [beta_abs(N, 0.5, w) for w in wgrid], ls, color="k", label=f"$N={N}$")
ax.set_xlabel(r"Verifier noise $\omega$ (absolute)"); ax.set_ylabel(r"Optimal sharing $\beta^*$")
ax.set_ylim(0, 1.03); ax.legend(frameon=False); ax.set_title(r"$\rho_0=0.5$, $\sigma=\gamma=1$", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig_beta_omega.pdf"); plt.close(fig)
# threshold omega at which beta*=1 first, per N
thr = {}
for N in [4, 16, 64]:
    hit = [w for w in np.linspace(0, 4, 801) if beta_abs(N, 0.5, w) >= 0.999]
    thr[N] = hit[0] if hit else None
NUM["omega_full_share"] = thr

# ---------------- Table 5: hybrid sealed-first design (Monte Carlo) ----------------
# K sealed agents draw independently; N-K builders build on the best sealed attempt (perfect verifier)
def hybrid(N, rho0, K, beta, R, rng, gamma=1.0, sigma=1.0):
    S = sigma * np.sqrt(1 - rho0)
    # draw all N idiosyncratic terms at once so every design at a given N uses the same draws:
    # columns 0..K-1 are the sealed attempts, columns K..N-1 the refiners' own ideas
    e = rng.standard_normal((R, N)); es = e[:, :K]; eh = e[:, K:]
    best_s = es.max(1)
    sealed_best = S * best_s
    if N - K > 0:
        herd = gamma * (1 - (1 - beta) ** 2) + S * ((1 - beta) * eh + beta * best_s[:, None])
        return np.maximum(sealed_best, herd.max(1))
    return sealed_best
rows = []; hyb = {}
for N in [8, 16, 64]:
    for rho0 in [0.5]:
        R = 40_000
        seed = 7 + N
        pure_seal = hybrid(N, rho0, N, 0, R, np.random.default_rng(seed))
        b_star = beta_rel(N, rho0, 0)
        # pure board (Prop 2): all agents build on a common artefact; value = Gamma + aN S (1-b)
        S = np.sqrt(1 - rho0); pure_board = (1 - (1 - b_star) ** 2) + aN(N) * S * (1 - b_star)
        best = (-1, None, None, None)
        for K in range(1, N + 1):
            for beta in np.linspace(0, 1, 21):
                v = hybrid(N, rho0, K, beta, R, np.random.default_rng(seed))
                if v.mean() > best[0]: best = (v.mean(), K, beta, v)
        d = best[3] - pure_seal
        hyb[N] = dict(K=best[1], beta=float(best[2]), V=float(best[0]), seal=float(pure_seal.mean()), board=float(pure_board),
                      gain_vs_seal=float(d.mean()), se=float(d.std() / np.sqrt(R)))
        rows.append(f"{N} & {pure_seal.mean():.3f} & {pure_board:.3f} & {best[0]:.3f} & {best[1]} & {best[2]:.2f} & {d.mean():.3f} ({d.std()/np.sqrt(R):.4f}) \\\\")
write("tab_hybrid", "\n".join(rows))
NUM["hybrid"] = hyb

# ---------------- Section 5: fallible verifier, shared blind spots ----------------
# score = d + lam*g + eta ; K verifiers same family average eta only; M families average g too
def R2(D, lamG, w, K=1, M=1):
    return D / (D + lamG / M + w * w / K)
rows = []
for lamG in [0, 0.25, 1.0]:
    for M in [1, 4]:
        vals = [R2(1.0, lamG, 1.0, K, M) for K in [4, 16, 64, 10**9]]
        rows.append(f"{lamG:.2f} & {M} & " + " & ".join(f"{np.sqrt(v):.2f}" for v in vals) + r" \\")
write("tab_reliability", "\n".join(rows))
# perceived vs true value of best-of-N
fig, ax = plt.subplots(figsize=(5.2, 3.4))
Ngrid2 = [1, 2, 4, 8, 16, 32, 64, 128, 256]
D = 1.0
for noise, ls in [(0.0, "-"), (1.0, "--"), (4.0, ":")]:
    T = D + noise
    ax.plot(Ngrid2, [aN(N) * np.sqrt(T) if N > 1 else 0 for N in Ngrid2], ls, color="0.6")
    ax.plot(Ngrid2, [aN(N) * D / np.sqrt(T) if N > 1 else 0 for N in Ngrid2], ls, color="k", label=fr"$R={np.sqrt(D/T):.2f}$")
ax.set_xscale("log", base=2); ax.set_xlabel("Swarm size $N$"); ax.set_ylabel("Gain of selected attempt")
ax.legend(frameon=False, title="black: true; grey: score", fontsize=8, title_fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig_invisible.pdf"); plt.close(fig)
# naive vs informed choice of N
def Nopt(c, coef):
    best = (-1e9, 1)
    for N in range(1, 2001):
        v = (aN(N) if N > 1 else 0) * coef - c * N
        if v > best[0]: best = (v, N)
    return best[1]
rows = []
for noise in [0.0, 1.0, 4.0]:
    T = D + noise
    for c in [0.01, 0.05]:
        Ni = Nopt(c, D / np.sqrt(T)); Nn = Nopt(c, np.sqrt(T))
        Vi = aN(Ni) * D / np.sqrt(T) - c * Ni if Ni > 1 else 0
        Vn = aN(Nn) * D / np.sqrt(T) - c * Nn if Nn > 1 else 0
        rows.append(f"{np.sqrt(D/T):.2f} & {c:.2f} & {Ni} & {Nn} & {Vi:.3f} & {Vn:.3f} \\\\")
write("tab_naive", "\n".join(rows))

# ---------------- Section 6: budget split (attempts vs verifiers vs board) ----------------
# Two pricing conventions for verifier calls:
#   batch:       one call scores all N attempts (listwise judge); cost = c*N + k*K
#   per-attempt: each attempt needs its own K calls (test suite, pointwise judge); cost = c*N + k*N*K
# K = 0 means no verifier: selection is random and the selection gain is zero.
def budget(B, c, k, lamG, w=1.0, rho0=0.5, M=1, gamma=1.0, per_attempt=False):
    S2 = 1 - rho0
    best = (-1e9,)
    for K in [0] + list(range(M, int(B / k) + 1, M)):  # equal calls per family: K is a multiple of M
        unit = c + k * K if per_attempt else c
        Nmax = int((B - (0 if per_attempt else k * K)) / unit + 1e-9)
        if Nmax < 1: continue
        for N in range(1, Nmax + 1):
            if K == 0:
                V = gamma * (1 - (1 - bs) ** 2)
            else:
                noise = lamG / M + w * w / K
                u2 = S2 * (1 - bs) ** 2
                selt = np.where(u2 > 0, u2 / np.sqrt(u2 + noise), 0.0)
                V = gamma * (1 - (1 - bs) ** 2) + (aN(N) if N > 1 else 0) * selt
            j = V.argmax()
            if V[j] > best[0]: best = (V[j], N, K, bs[j])
    V, N, K, b = best
    vcost = k * K * (N if per_attempt else 1)
    return dict(V=V, N=N, K=K, beta=b, vshare=vcost / B)
bud = {}
for conv, pa in [("batch", False), ("per_attempt", True)]:
    rows = []
    for lamG in [0.0, 0.25, 1.0]:
        for M in [1, 4]:
            r = budget(B=2.0, c=0.04, k=0.04, lamG=lamG, M=M, per_attempt=pa)
            bud[f"{conv}_{lamG}_{M}"] = {kk: float(vv) for kk, vv in r.items()}
            rows.append(f"{lamG:.2f} & {M} & {r['N']} & {r['K']} & {r['vshare']:.2f} & {r['beta']:.2f} & {r['V']:.3f} \\\\")
    write("tab_budget" if not pa else "tab_budget_pa", "\n".join(rows))
NUM["budget"] = bud

# ---------------- Section 4: joint choice of swarm size and sharing (absolute noise) ----------------
def joint_abs(w, c, rho0=0.5, Nmax=400):
    S2 = 1 - rho0; best = (-1e9,)
    for N in range(1, Nmax + 1):
        u2 = S2 * (1 - bs) ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            selt = np.where(u2 > 0, u2 / np.sqrt(u2 + w * w + 1e-300), 0.0)
        V = (1 - (1 - bs) ** 2) + (aN(N) if N > 1 else 0) * selt - c * N
        j = V.argmax()
        if V[j] > best[0]: best = (V[j], N, bs[j])
    return best
rows = []; jnt = {}
for w in [0, 0.25, 0.5, 0.75, 1.0, 1.5]:
    cells = []
    for c in [0.02, 0.005]:
        V, N, b = joint_abs(w, c)
        jnt[f"{w}_{c}"] = dict(N=N, beta=float(b), V=float(V))
        cells.append(f"{N} & {b:.2f}")
    rows.append(f"{w:.2f} & " + " & ".join(cells) + r" \\")
write("tab_joint", "\n".join(rows))
NUM["joint"] = jnt

json.dump(NUM, open(f"{OUT}/tables/numbers.json", "w"), indent=1, default=float)
print(json.dumps(NUM, indent=1, default=float))
