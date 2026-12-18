"""Fast tests of thecov/shotnoise_trispectrum.py (the pppp shot-noise trispectrum terms).

* the tree-level kernels against the momentum identity of the notes (Eq. app_Zp_identity),
* the angular coefficients C^{nn'}_L (Eq. B.6) against direct quadrature,
* the shell-average quadrature (_pair_grid) on exact averages,
* the pair moments (Eq. B.16) against a brute-force sum, for both backends,
* the exact double coincidences against their plane-parallel, local limit (compute_double_pp, the
  analogue of Wadekar & Scoccimarro Eq. 92) for a survey in the far field.
"""

import numpy as np
import pytest
from scipy.special import spherical_jn

import thecov.shotnoise_trispectrum as T

PARAMS = dict(f=0.53, calH=55.0, b1v=1.3, b2v=-0.4, bG2v=-0.09)


@pytest.fixture(scope="module")
def pk():
    k = np.logspace(-4, 1.5, 600)
    return T.LinearPk(k, 2e4 * k / (1 + (k / 0.02) ** 2.6))


# ---------------------------------------------------------------------------------------------
# Kernels and angular algebra
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("A, B", [("d", "d"), ("d", "p"), ("p", "p")])
def test_momentum_bispectrum_identity(pk, A, B):
    """B_pAB = B_{v_s AB} + P_{dv A}(-k2) P_{vB}(-k3) + P_{dv B}(-k3) P_{vA}(-k2) (Eq. app_Zp_identity).

    Holds only with Z2^c(-k1, -k2) in the tree-level bispectrum (the momentum kernel is odd)."""
    rng = np.random.default_rng(1)
    K1, K2 = 0.1 * rng.normal(size=(50, 3)), 0.1 * rng.normal(size=(50, 3))
    K3 = -K1 - K2
    lhs = T.tree_bispectrum(("p", A, B), K1, K2, K3, PARAMS, pk)
    rhs = (T.tree_bispectrum(("v", A, B), K1, K2, K3, PARAMS, pk)
           + T.Plin_XY("d", A, -K2, PARAMS, pk) * T.Plin_XY("v", B, -K3, PARAMS, pk)
           + T.Plin_XY("d", B, -K3, PARAMS, pk) * T.Plin_XY("v", A, -K2, PARAMS, pk))
    np.testing.assert_allclose(lhs, rhs, rtol=0, atol=1e-12 * np.max(np.abs(lhs)))


@pytest.mark.parametrize("n, npr", [(1, 0), (0, 1), (2, 0), (2, 2), (3, 1), (4, 0), (2, 3)])
def test_angular_C_matches_quadrature(n, npr):
    """<(qhat.xhat)^n (qhat.xhat')^n' e^{i q s qhat.shat}>_qhat = sum_L i^L j_L(qs) C_L (Eq. B.6),
    for xhat, xhat', shat coplanar (s = x - x')."""
    import sympy as sp

    mu, mup, c = sp.symbols("mu mup c")
    x_pos = np.array([40.0, 25.0, 300.0])
    xp_pos = x_pos - np.array([0.0, 0.0, 60.0])  # s along z
    x, xp = x_pos / np.linalg.norm(x_pos), xp_pos / np.linalg.norm(xp_pos)
    u, wu = np.polynomial.legendre.leggauss(60)
    ph = (np.arange(120) + 0.5) * 2 * np.pi / 120
    U, PH = np.meshgrid(u, ph, indexing="ij")
    W = wu[:, None] / 2 / 120 * np.ones_like(PH)
    qh = np.stack([np.sqrt(1 - U**2) * np.cos(PH), np.sqrt(1 - U**2) * np.sin(PH), U], -1)
    qs = 3.7
    num = np.sum(W * (qh @ x) ** n * (qh @ xp) ** npr * np.exp(1j * qs * U))
    sub = {mu: x[2], mup: xp[2], c: x @ xp}
    ana = sum(1j**L * spherical_jn(L, qs) * complex(e.subs(sub))
              for L, e in T.angular_C(n, npr).items())
    assert abs(num - ana) < 1e-12


def test_needed_monomials_are_closed_under_swap():
    monos = set(T.needed_monomials(4))
    assert all((e2, e1, e3) in monos for e1, e2, e3 in monos)
    assert len(monos) < 11 * 11 * 3


# ---------------------------------------------------------------------------------------------
# Shell averages
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("near", ["minus", "plus"])
@pytest.mark.parametrize("k1, k2", [(0.3, 0.3), (0.1, 0.25)])
def test_pair_grid_exact_averages(near, k1, k2):
    K1, K2, mu1, mu2, w = T._pair_grid(k1, k2, near, 24, 24, 14)
    c = np.sum(K1 * K2, axis=1) / (k1 * k2)
    np.testing.assert_allclose(np.sum(w), 1.0, atol=1e-13)
    np.testing.assert_allclose(np.sum(w * c**2), 1 / 3, atol=1e-13)
    np.testing.assert_allclose(np.sum(w * mu1**2 * mu2**2), 1 / 9, atol=1e-13)
    np.testing.assert_allclose(np.sum(w * mu1 * mu2 * c), 1 / 9, atol=1e-13)


# ---------------------------------------------------------------------------------------------
# Pair moments
# ---------------------------------------------------------------------------------------------


def _brute_force_moments(pos, w, ds, nsbin, monos):
    """Ordered pairs i != j: sum w_i w_j mu^e1 mu'^e2 c^e3, mu = xhat_i.shat, mu' = xhat_j.shat."""
    i, j = np.nonzero(~np.eye(len(pos), dtype=bool))
    s = pos[i] - pos[j]
    sn = np.linalg.norm(s, axis=1)
    sh = s / sn[:, None]
    xi = pos[i] / np.linalg.norm(pos[i], axis=1)[:, None]
    xj = pos[j] / np.linalg.norm(pos[j], axis=1)[:, None]
    mu, mup, c = np.sum(xi * sh, 1), np.sum(xj * sh, 1), np.sum(xi * xj, 1)
    b = np.minimum((sn / ds).astype(int), nsbin - 1)
    N = np.zeros((nsbin, len(monos)))
    for m, (e1, e2, e3) in enumerate(monos):
        N[:, m] = np.bincount(b, weights=w[i] * w[j] * mu**e1 * mup**e2 * c**e3, minlength=nsbin)
    return N


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_pair_moments_brute_force(backend):
    if backend == "numba" and not T.HAVE_NUMBA:
        pytest.skip("numba not installed")
    rng = np.random.default_rng(2)
    n = 150
    pos = rng.normal(size=(n, 3)) * 50 + np.array([0.0, 0.0, 300.0])
    w = rng.uniform(0.5, 2.0, n)
    ds, smax = 5.0, 400.0
    nsbin = int(np.ceil(smax / ds))
    monos = np.array(T.needed_monomials(4))
    M, sw, sws, npairs = T.count_pairs(pos, w, ds, nsbin, smax, monos, np.arange(n), nproc=2,
                                       backend=backend)
    N = T.symmetrise_pairs(M, sw, sws, monos)["N"]
    ref = _brute_force_moments(pos, w, ds, nsbin, monos)
    assert npairs == n * (n - 1) // 2
    np.testing.assert_allclose(N, ref, rtol=0, atol=1e-12 * np.max(np.abs(ref)))


# ---------------------------------------------------------------------------------------------
# Exact double coincidences vs the plane-parallel, local limit
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def far_field(pk):
    """A 1000 Mpc/h box of randoms 20 Gpc/h away: one line of sight, window >> correlation length.

    NZ = alpha x the density of the randoms, as for a real catalogue (the exact pair sums are
    normalised by the randoms, the window integrals by NZ). About 5 s with numba.
    """
    if not T.HAVE_NUMBA:
        pytest.skip("numba not installed (the numpy pair counts take minutes here)")
    rng = np.random.default_rng(1)
    n, L, alpha = 30000, 1000.0, 0.05
    pos = rng.uniform(-L / 2, L / 2, (n, 3)) + np.array([0.0, 0.0, 20000.0])
    nz = np.full(n, alpha * n / L**3)
    fkp = 1 / (1 + nz * 1e4)
    var = np.full(n, 300.0**2)
    rnd = dict(POSITION=pos, NZ=nz, WEIGHT_FKP=fkp, VAR_U=var, WEIGHT=np.ones(n))
    win = T.window_integrals(rnd, alpha)
    weights = alpha * fkp**2 * var  # w12_weights: alpha w^2 WEIGHT VAR_U
    ds, smax = 0.5, 250.0  # pairs beyond ~200 Mpc/h contribute < 1e-3
    nsbin = int(np.ceil(smax / ds))
    monos = T.needed_monomials(4)
    M, sw, sws, _ = T.count_pairs(pos, weights, ds, nsbin, smax, monos, np.arange(n),
                                  nproc=min(4, T._default_nproc()))
    pairs = T.symmetrise_pairs(M, sw, sws, monos)
    kedges, kmid = T.kbins(0.02, 0.16, 0.02)
    exact = T.compute_double(win, pairs, PARAMS, pk, kedges)
    pp = T.compute_double_pp(win, PARAMS, pk, kmid)
    return kmid, exact, pp


def test_far_field_exact_matches_plane_parallel(far_field):
    """In the far field the exact double coincidences reduce to Wadekar & Scoccimarro Eq. 92.

    Compared where the local approximation and the random sampling are both under control: the
    l = 0, 2 diagonals at k >= 0.07 and the l = 0 off-diagonal with |k1 - k2| >= 0.04 (measured:
    agreement to 1-3%, seed-to-seed scatter ~3%; window effects are larger at the lowest k, for
    l = 4, and near zeros of the l1 != l2 blocks). 8% catches a missing coincidence (x2), a wrong
    l2 phase (sign) or a wrong normalisation."""
    kmid, exact, pp = far_field
    E, P = exact["cov"], pp["cov"]
    assert exact["max_rel_imag"] < 1e-8
    diag = kmid >= 0.07
    for a in (0, 1):  # l = 0, 2
        ratio = P[a, a].diagonal()[diag] / E[a, a].diagonal()[diag]
        np.testing.assert_allclose(ratio, 1.0, atol=0.08, err_msg=f"diagonal, l = {2 * a}")
    sep = np.abs(np.subtract.outer(kmid, kmid)) >= 0.039
    np.testing.assert_allclose(P[0, 0][sep] / E[0, 0][sep], 1.0, atol=0.08, err_msg="off-diagonal")


def test_plane_parallel_coincidences_equal_for_even_ells(far_field):
    """P(k1 - k2) and P(k1 + k2) give the same even-l shell averages: the factor 2 of Eq. 92."""
    _, _, pp = far_field
    a, b = pp["per_coincidence"]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * np.max(np.abs(a)))


# ---------------------------------------------------------------------------------------------
# thecov interface (ShotNoiseTrispectrumCovariance)
# ---------------------------------------------------------------------------------------------

KBINS = (0.02, 0.12, 0.02)  # kmin, kmax, dk: 5 bins, to keep the shell averages fast


@pytest.fixture(scope="module")
def pv_shell(tmp_path_factory):
    """3000 PV randoms in a z < 0.1-like shell with NZ = alpha x the density of the randoms."""
    rng = np.random.default_rng(3)
    n, alpha = 3000, 0.05
    r = rng.uniform(100.0**3, 300.0**3, n) ** (1 / 3)
    ct, ph = rng.uniform(0.5, 1.0, n), rng.uniform(0.0, np.pi, n)
    st = np.sqrt(1 - ct**2)
    pos = np.stack([r * st * np.cos(ph), r * st * np.sin(ph), r * ct], axis=-1)
    volume = np.pi * 0.5 * (300.0**3 - 100.0**3) / 3
    nz = np.full(n, alpha * n / volume)
    rnd = dict(POSITION=pos, NZ=nz, WEIGHT_FKP=1 / (1 + nz * 1e4), VAR_U=(27.0 * r) ** 2 + 300.0**2,
               WEIGHT=np.ones(n))
    path = tmp_path_factory.mktemp("pv") / "randoms.npz"
    np.savez(path, **rnd)
    return rnd, alpha, str(path)


def _geometry(rnd, alpha, velocity=True):
    import thecov.geometry

    return thecov.geometry.SurveyGeometry(rnd, alpha=alpha, velocity=velocity, kmax_window=0.02)


def _wrapper(rnd, alpha, pk):
    sn = T.ShotNoiseTrispectrumCovariance(_geometry(rnd, alpha), block="pppp")
    sn.set_kbins(*KBINS)
    sn.set_linear_matter_pk(pk)
    sn.set_params(fgrowth=PARAMS["f"], calH=PARAMS["calH"], b1=PARAMS["b1v"], b2=PARAMS["b2v"],
                  bG2=PARAMS["bG2v"])
    return sn


@pytest.fixture(scope="module")
def command_line_run(pv_shell, pk, tmp_path_factory):
    """prepare -> paircount -> merge -> compute (single, double, double_pp), as the job arrays."""
    import json

    _, alpha, path = pv_shell
    out = str(tmp_path_factory.mktemp("sn_pppp"))
    T.prepare(path, alpha, out, ds=0.5)
    T.paircount_task(out, 1, 0, nproc=2)
    T.merge_pairs(out)
    params = str(tmp_path_factory.mktemp("in") / "params.json")
    with open(params, "w") as fh:
        json.dump(PARAMS, fh)
    pk_path = params.replace("params.json", "pk.txt")
    np.savetxt(pk_path, np.c_[pk.k, pk.pk])
    comps = {}
    for c in ("single", "double", "double_pp"):
        f = T.compute_component(out, c, params, pk_path, *KBINS, nproc=2)
        comps[c] = np.load(f)["cov"]
    return out, comps


@pytest.mark.parametrize("pairs", ["in-process", "loaded"])
def test_wrapper_matches_command_line(pv_shell, pk, command_line_run, pairs):
    rnd, alpha, _ = pv_shell
    out, comps = command_line_run
    sn = _wrapper(rnd, alpha, pk)
    if pairs == "in-process":
        sn.set_pair_counts(ds=0.5, nthreads=2)
    else:
        sn.load_pair_counts(out)
    sn.compute_covariance(nproc=2)
    for c in ("single", "double"):
        np.testing.assert_allclose(sn.components[c], comps[c], rtol=1e-9,
                                   atol=1e-12 * np.max(np.abs(comps[c])), err_msg=c)
    total = comps["single"] + comps["double"]
    for a, l1 in enumerate((0, 2, 4)):
        for b, l2 in enumerate((0, 2, 4)):
            np.testing.assert_allclose(sn.get_ell_cov(l1, l2).cov, total[a, b], rtol=1e-9,
                                       atol=1e-12 * np.max(np.abs(total)))


def test_wrapper_plane_parallel(pv_shell, pk, command_line_run):
    rnd, alpha, _ = pv_shell
    _, comps = command_line_run
    sn = _wrapper(rnd, alpha, pk).compute_covariance(double="plane-parallel", nproc=2)
    assert set(sn.components) == {"single", "double_pp"}
    np.testing.assert_allclose(sn.components["double_pp"], comps["double_pp"], rtol=1e-9)


def test_wrapper_behaves_like_a_thecov_covariance(pv_shell, pk):
    rnd, alpha, _ = pv_shell
    # few |k1 -+ k2| segments to save time; nmu, nphi keep the mu1 and psi integrals exact, which
    # the k1 <-> k2 symmetry checked below needs
    coarse = dict(double="plane-parallel", nproc=1, nmu=24, nphi=24, nseg=4)
    sn = _wrapper(rnd, alpha, pk).compute_covariance(**coarse)
    nk = len(sn.kmid)
    assert sn.cov.shape == (3 * nk, 3 * nk)
    np.testing.assert_allclose(sn.cov, sn.cov.T, rtol=0, atol=1e-12 * np.max(np.abs(sn.cov)))
    np.testing.assert_allclose((sn + sn).cov, 2 * sn.cov)
    sn2 = _wrapper(rnd, alpha, pk)
    sn2.pk_renorm = 2.0
    np.testing.assert_allclose(sn2.compute_covariance(**coarse).cov, 4 * sn.cov)


def test_wrapper_fork_matches_spawn(pv_shell, pk, command_line_run):
    rnd, alpha, _ = pv_shell
    _, comps = command_line_run
    sn = _wrapper(rnd, alpha, pk).compute_covariance(double="plane-parallel", nproc=2,
                                                     start_method="fork")
    for c in ("single", "double_pp"):
        np.testing.assert_allclose(sn.components[c], comps[c], rtol=1e-9, err_msg=c)
    with pytest.raises(ValueError, match="start_method"):
        _wrapper(rnd, alpha, pk).compute_covariance(double="plane-parallel", nproc=2,
                                                    start_method="thread")


def test_linear_pk_from_callable_drops_zeros_outside_range(pk):
    # cosmoprimo's pk_kz returns 0 outside its k table
    f = lambda k: np.where((k > 2e-5) & (k < 10.0), pk(k), 0.0)
    tab = T.LinearPk.from_callable(f)
    assert tab.k[0] > 2e-5 and tab.k[-1] < 10.0
    k = np.geomspace(1e-4, 5.0, 50)
    np.testing.assert_allclose(tab(k), pk(k), rtol=1e-3)
    assert np.all(tab(np.array([1e-6, 30.0])) > 0)
    with pytest.raises(ValueError, match="contiguous"):
        T.LinearPk.from_callable(lambda k: np.where(np.abs(k - 0.1) < 0.01, 0.0, pk(k)))


def test_wrapper_rejects_unimplemented_blocks():
    with pytest.raises(NotImplementedError, match="gggg"):
        T.ShotNoiseTrispectrumCovariance(None, block="gggg")


def test_wrapper_needs_a_momentum_geometry(pv_shell, pk):
    rnd, alpha, _ = pv_shell
    sn = T.ShotNoiseTrispectrumCovariance(_geometry(rnd, alpha, velocity=False))
    sn.set_kbins(*KBINS)
    with pytest.raises(ValueError, match="velocity=True"):
        sn.set_pair_counts()


def test_wrapper_rejects_pairs_from_other_randoms(pv_shell, pk, command_line_run):
    rnd, alpha, _ = pv_shell
    out, _ = command_line_run
    other = dict(rnd, WEIGHT_FKP=0.5 * rnd["WEIGHT_FKP"])
    with pytest.raises(ValueError, match="I22"):
        _wrapper(other, alpha, pk).load_pair_counts(out)
