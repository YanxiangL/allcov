"""Shot-noise (coincidence) terms of the non-Gaussian covariance, C^T, of the power spectrum
multipoles. Implemented: the momentum auto block pppp. The other blocks of the notes (gggg, ppgg,
pgpg, pggg, pgpp) are to be added here, one entry of SUPPORTED_BLOCKS each.

Equation numbers refer to Sec. 3.1 and Appendices A-B of the notes ("Analytical covariance matrix
of peculiar velocity power spectrum, ...", sn_ng_main.tex / sn_ng_appendix.tex).

Two interfaces, the same numbers:
* ShotNoiseTrispectrumCovariance: a thecov covariance object, used like
  covariance.RegularTrispectrumCovariance and added to GaussianCovariance etc. with "+":

      geometry = thecov.geometry.SurveyGeometry(pv_randoms, ..., alpha=alpha, velocity=True)
      sn = ShotNoiseTrispectrumCovariance(geometry, block="pppp")
      sn.set_kbins(kmin, kmax, dk)
      sn.set_linear_matter_pk(lambda k: plin.pk_kz(k, zeff))
      sn.set_params(fgrowth=f, calH=100 * cosmo.efunc(zeff) / (1 + zeff), b1=b1v)
      sn.set_pair_counts(subsample=0.5, nthreads=32)  # or sn.load_pair_counts("sn_pppp/")
      sn.compute_covariance()                         # double="plane-parallel" to compare
      covariance = gaussian + sn

  The pairs are counted with numba threads and the shell averages in nproc worker processes,
  started with "spawn" (one BLAS thread each). Spawned workers re-import the calling script,
  so put its body under `if __name__ == "__main__":` (as for any multiprocessing script).
  Alternatives: start_method="fork" needs no guard (Python >= 3.12 then warns that fork() is
  called from a multi-threaded process, the idle numba threads); nproc=1 starts no workers.
  Large catalogues: count the pairs with the command line job array below and load them with
  load_pair_counts.
* The command line (job arrays), below.

What is computed
----------------
For P^pp_l1(k1) x P^pp_l2(k2), a = b = c = d = p:

* Single coincidences (Sec. 3.1.3, Eqs. 3.22, 3.36, 3.40, Table 8). Every merged pair is pp, so
  each of the four coincidences contributes
      (2l1+1)(2l2+1) / I22^2 x [ J34S <L_l1 L_l2 B_{p,dv,p}> + J34 <L_l1 L_l2 2 P_pv P_vp> ]
  with J34S = int n^3 w^4 S^pp, J34 = int n^3 w^4 (local plane-parallel and slowly varying window
  approximations; tree-level bispectrum; shell averages at the bin centres).
* Double coincidences (Sec. 3.1.4, Eqs. 3.42, 3.57; App. B). The pp x pp correlator is
  S^pp(x) S^pp(x') <dv(x) dv(x')> (Table 10). Evaluated exactly in configuration space from the
  weighted pair moments of the PV randoms (Eq. B.16), keeping each object's line of sight
  (Eqs. B.4, B.9, B.15), for both coincidences and all four estimator terms (Table 9).
* Double coincidences, plane-parallel and local ("double_pp", for comparison only; the analogue of
  Eq. 92 of Wadekar & Scoccimarro, arXiv:1910.02914v3): one line of sight and a window slowly
  varying on the correlation length, so the pair sum collapses to J24S P_dvdv(k1 -+ k2),
      (2l1+1)(2l2+1) J24S / I22^2 < L_l1 L_l2 [P_dvdv(k1 - k2) + P_dvdv(k1 + k2)] >,
  J24S = int n^2 w^4 (S^pp)^2. Needs no pair counts. `combine` uses the exact "double" unless
  --double plane-parallel. This employs the plane-parallel approximation for the double 
  coincidences instead of the exact configuration-space evaluation, but it is much faster. 
  This will test whether the plane-parallel approximation is sufficient compared to the exact 
  evaluation.

Pipeline (job-array friendly)
-----------------------------
1. prepare     once: reads the PV randoms, computes I22, J34, J34S from all of them and the
               pair-count weights alpha w^2 S^pp of a (sub)sample; writes <out>/windows.npz and
               <out>/windows.json (with an id hashed from the inputs).
2. paircount   job array: task t counts the unordered pairs (i < j) with i = t mod n_tasks, using
               --nproc numba threads (--backend numpy: worker processes, same result, ~5x
               slower). Only the moments that `compute --component double` uses are counted
               (needed_monomials). Each task writes <out>/pairs/part_<t>_of_<n>.npz.
               Resubmitting a task whose file exists with the same settings does nothing.
3. merge       sums the parts (checks they are complete and from the same windows) and
               symmetrises to ordered pairs: <out>/pairs.npz.
4. compute     job array over the components ("single", "double"; see `list`). Needs the
               cosmology: linear P(k) and a JSON file of parameters. Writes
               <out>/component_<name>.npz. --component double_pp (plane-parallel comparison)
               runs on request only and needs no pair counts.
5. combine     adds the components into C^T_pppp: <out>/cov_T_pppp.npz (with --double
               plane-parallel: single + double_pp, <out>/cov_T_pppp_planeparallel.npz).

    python -m thecov.shotnoise_trispectrum prepare --randoms pv_randoms.fits --alpha 0.005 \\
        --out-dir sn_pppp/ --subsample 0.2 --ds 0.25 --ell-max 4
    python -m thecov.shotnoise_trispectrum list --n-tasks 64
    python -m thecov.shotnoise_trispectrum paircount --out-dir sn_pppp/ --n-tasks 64 --nproc 32
    python -m thecov.shotnoise_trispectrum merge --out-dir sn_pppp/
    python -m thecov.shotnoise_trispectrum compute --out-dir sn_pppp/ --component single \\
        --params params.json --pk plin_z.txt --kmin 0.009 --kmax 0.396 --dk 0.009 --nproc 32
    python -m thecov.shotnoise_trispectrum compute ... --component double
    python -m thecov.shotnoise_trispectrum combine --out-dir sn_pppp/

SLURM_ARRAY_TASK_ID is used if --task-id is omitted (paircount: the task; compute: the index of
the component in COMPONENTS). --nproc defaults to the physical cores this process may use (not the
hardware threads that SLURM_CPUS_PER_TASK counts on SMT machines such as Perlmutter).

Conventions
-----------
* Units: positions in Mpc/h, k in h/Mpc, P_L in (Mpc/h)^3, velocities in km/s, so the conformal
  Hubble rate calH = a H = 100 E(z) / (1 + z) in km/s / (Mpc/h). VAR_U = sigma_eps^2 + sigma_v^2
  in (km/s)^2, as in SurveyGeometry(velocity=True).
* Normalisation: the output is divided by I22^pp I22^pp computed from the randoms (window
  normalisation, as the kernels of thecov.kernels); --i22 overrides it. The command line applies
  no pk_renorm (do it at assembly, as for the Gaussian blocks); ShotNoiseTrispectrumCovariance
  multiplies by pk_renorm^2, as RegularTrispectrumCovariance.
* Tree-level bispectrum (Eq. 3.37, with the argument signs of the contraction):
      B_abc(k1,k2,k3) = 2 Z2^c(-k1,-k2) Z1^a(k1) Z1^b(k2) P(k1) P(k2) + cyclic.
  For the density kernels Z2(-q1,-q2) = Z2(q1,q2); for the momentum kernel Z2^p is odd, and
  the minus signs matter (they reproduce Eq. A.16, see the tests).
* Data vector order of the output: [P_l(k bins) for l in ells], l-major.

Where the equations of the notes are implemented
------------------------------------------------
Equation numbers are those of the compiled notes, in which the shot-noise section is Sec. 3.1
(sn_ng_main.tex) and the appendices are A and B (sn_ng_appendix.tex); the LaTeX labels are given
in brackets so that the references can be followed if the numbering changes. Tables are numbered
as in the full notes: Table 8 = tab:sn_single_args, Table 9 = tab:sn_legendre,
Table 10 = tab:sn_double_summary, Table 11 = tab:app_C.

  Eq. 3.3  [eq:sn_P_hat]        estimator and its normalisation I22   -> window_integrals
  Eq. 3.6  [eq:sn_CT]           C^T: four estimator terms E1-E4, 1/4 each
  Eq. 3.11 [eq:sn_windows]      W11 = n w, W12 = n w^2                -> window_integrals
  Eq. 3.26 [eq:sn_S]            S^pp = sigma_eps^2 + sigma_v^2 = VAR_U
  Eq. 3.36 [eq:sn_case3]        pp merged vertex: S^pp B_{a,dv,d} + 2 P_av P_vd -> _single_row
  Eq. 3.37 [eq:sn_tree_B]       tree-level bispectrum                 -> tree_bispectrum
  Eq. 3.40 (unlabelled)         one single coincidence, local plane-parallel -> compute_single
  Table 8                       legs and windows of the four single coincidences -> SINGLE_ROWS
  Eqs. 3.42, 3.57 [eq:sn_double_int, eq:sn_double_int2]  double coincidences -> compute_double
  Eqs. 3.51-3.53 [eq:sn_double_rule, eq:sn_xi_fourier], Table 10  S S <O O>, linear correlator
  Table 9                       Legendre placements E1-E4           -> DOUBLE_COINCIDENCES
  Eq. 3.58 (unlabelled)         slowly varying window limit (W&S Eq. 92) -> compute_double_pp
  Eqs. A.2-A.4 [eq:app_Zdelta]  F2, G2 and the density kernels        -> _F2G2, Z1, Z2
  Eqs. A.10, A.11 [eq:app_Zp2]  momentum kernels Z^p                  -> Z1, Z2
  Eq. A.14 [eq:app_Zvs]         mass-weighted velocity kernel Z^{v_s} -> Z2 (field 'v')
  Eq. A.16 (unlabelled)         B_pAB = B_{v_s AB} + P P + P P (checked in the tests)
  Eqs. B.3, B.4 [eq:app_shell, eq:app_shell2]  exact shell average of the phase -> bin_averaged_jl
  Eq. B.5                       c = xhat.xhat' from (mu, mu')        -> angular_C, _pair_rows
  Eq. B.6, Table 11             angular coefficients C^{nn'}_L        -> angular_C
  Eqs. B.7, B.8                 azimuthal integral and projection for C -> angular_C
  Eq. B.9 [eq:app_Xi]           Xi^(m)_L(s)                           -> Xi
  Eqs. B.10-B.14 [eq:app_xi_t] exact linear correlators              -> correlator_terms
  Eq. B.15 (unlabelled)         first estimator term of (ad, bc)      -> compute_double
  Eq. B.16 [eq:app_moments]     weighted pair moments of the randoms  -> count_pairs,
                                                                         symmetrise_pairs
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import time
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.special import eval_legendre, roots_legendre, spherical_jn

from . import base

try:  # optional: the pair counts with --backend numpy are identical, ~5x slower
    import numba

    HAVE_NUMBA = True
except ImportError:
    numba = None
    HAVE_NUMBA = False

logger = logging.getLogger("shotnoise_trispectrum")

# Blocks with an implementation (the other blocks of the notes are to be added here)
SUPPORTED_BLOCKS = ("pppp",)

COMPONENTS = (
    "single",
    "double",
)  # the job array over components; "double" is the exact one
ALL_COMPONENTS = COMPONENTS + (
    "double_pp",
)  # double_pp: plane-parallel comparison, on request
DEFAULT_ELLS = (0, 2, 4)
# Correlators <O^A(x) O^B(x')> of the double coincidences of this block (pp x pp: S S <dv dv>);
# they fix which pair moments are counted (needed_monomials).
PAIR_CORRELATORS = (("d", "d"),)


# =================================================================================================
# 1. Inputs: randoms, window integrals, cosmology
# =================================================================================================


def load_randoms(path: str) -> dict:
    """PV randoms with Cartesian positions (Mpc/h, observer at the origin).

    Columns: POSITION (N, 3) or X, Y, Z; NZ (number density of the PV sample, (h/Mpc)^3);
    WEIGHT_FKP (w^p); VAR_U (sigma_eps^2 + sigma_v^2, (km/s)^2); WEIGHT (optional, default 1).
    Reads .npz or FITS (fitsio). The random file from DESI only contains RA, DEC, and Z. Need to
    convert them to Cartesian positions before using this function using the fiducial cosmology.
    """
    if path.endswith(".npz"):
        with np.load(path) as f:
            d = {k: f[k] for k in f.files}
    else:
        import fitsio

        arr = fitsio.read(path)
        d = {name: arr[name] for name in arr.dtype.names}
    return normalize_randoms(d, path)


def normalize_randoms(d, name: str = "randoms") -> dict:
    """Columns of load_randoms as float arrays, from a dict or a Catalog (e.g. the randoms of a
    SurveyGeometry)."""
    if "POSITION" in d:
        pos = np.asarray(d["POSITION"], dtype="f8").reshape(-1, 3)
    elif all(k in d for k in ("X", "Y", "Z")):
        pos = np.stack([np.asarray(d[k], dtype="f8") for k in ("X", "Y", "Z")], axis=-1)
    else:
        raise KeyError(f"{name}: needs a POSITION column or X, Y, Z columns (Mpc/h).")
    missing = [k for k in ("NZ", "WEIGHT_FKP", "VAR_U") if k not in d]
    if missing:
        raise KeyError(f"{name}: missing columns {missing}.")
    n = len(pos)
    out = {"POSITION": pos}
    for k in ("NZ", "WEIGHT_FKP", "VAR_U"):
        out[k] = np.asarray(d[k], dtype="f8").reshape(n)
    out["WEIGHT"] = (
        np.asarray(d["WEIGHT"], dtype="f8").reshape(n) if "WEIGHT" in d else np.ones(n)
    )
    return out


def window_integrals(randoms: dict, alpha: float) -> dict:
    """Window integrals from the randoms (density n / alpha): sum_i alpha f(x_i) ~ int n f
    (the replacement of integrals by sums over randoms stated after Eq. B.15, also in equation
    3.9).

    Follows SurveyGeometry.W_cat, W_ij = alpha NZ^(i-1) WEIGHT_FKP^j WEIGHT:
        I22  = int n^2 w^2           (normalisation I^pp_22 of P^pp, Eq. 3.3)
        J34  = int n^3 w^4           (single coincidence, S_n = 1)
        J34S = int n^3 w^4 S^pp      (single coincidence, S_n = S^pp)
        J24S = int n^2 w^4 (S^pp)^2  (double coincidence, plane-parallel/local only; I24 of
                                      Wadekar & Scoccimarro with S^pp in both pair weights)

    J34 and J34S are the bracket int W11 W12 W11 S_n of Eq. 3.40, with W11 = n w and W12 = n w^2
    (Eq. 3.11) for a pp merged pair and p outer legs, and S_n in {1, S^pp} (Eqs. 3.22, 3.36).
    J24S is int (W12 S^pp)^2, the window of the slowly varying window limit (Eq. 3.58 for pp).
    VAR_U is S^pp = sigma_eps^2 + sigma_v^2 (Eq. 3.26).

    Parameters
    ----------
    randoms : dict
        Columns of normalize_randoms (NZ, WEIGHT_FKP, WEIGHT, VAR_U).
    alpha : float
        N_data / N_randoms of the PV sample, so that sum over randoms x alpha = int n.

    Returns
    -------
    dict with float entries I22, J34, J34S, J24S.
    """
    nz, fkp, w, var = (randoms[k] for k in ("NZ", "WEIGHT_FKP", "WEIGHT", "VAR_U"))
    return {
        "I22": float(alpha * np.sum(nz * fkp**2 * w)),
        "J34": float(alpha * np.sum(nz**2 * fkp**4 * w)),
        "J34S": float(alpha * np.sum(nz**2 * fkp**4 * w * var)),
        "J24S": float(alpha * np.sum(nz * fkp**4 * w * var**2)),
    }


class LinearPk:
    """Linear power spectrum from a table, log-log interpolated, P(0) = 0.

    Below the table: P ~ k^n with the slope of the first two points; above: P ~ k^n with the slope
    of the last two points.
    """

    def __init__(self, k, pk):
        """Tabulated P_L(k): k in h/Mpc and P_L in (Mpc/h)^3, both positive (any order)."""
        k, pk = np.asarray(k, dtype="f8"), np.asarray(pk, dtype="f8")
        order = np.argsort(k)
        self.k, self.pk = k[order], pk[order]
        if np.any(self.k <= 0) or np.any(self.pk <= 0):
            raise ValueError("The P(k) table must have k > 0 and P > 0.")
        self.lnk, self.lnp = np.log(self.k), np.log(self.pk)
        self.n_lo = (self.lnp[1] - self.lnp[0]) / (self.lnk[1] - self.lnk[0])
        self.n_hi = (self.lnp[-1] - self.lnp[-2]) / (self.lnk[-1] - self.lnk[-2])

    @classmethod
    def from_callable(cls, func, kmin: float = 1e-5, kmax: float = 50.0, n: int = 3000):
        """Tabulates P_L(k) = func(k) (e.g. lambda k: plin.pk_kz(k, z) of cosmoprimo). Points
        outside the range where func is positive (cosmoprimo returns 0 beyond its k table) are
        dropped and replaced by the power-law extrapolation of __call__."""
        k = np.geomspace(kmin, kmax, n)
        pk = np.asarray(func(k), dtype="f8").reshape(n)
        # cosmoprimo's pk_kz is 0 above k ~ 10 h/Mpc, and log P of the table needs P > 0
        good = np.flatnonzero(np.isfinite(pk) & (pk > 0))
        if len(good) < 2 or len(good) != good[-1] - good[0] + 1:
            raise ValueError("func(k) must be positive on one contiguous k range.")
        if len(good) < n:
            logger.info(
                f"P_L(k) tabulated on {k[good[0]]:.3g} <= k <= {k[good[-1]]:.3g} h/Mpc (func <= 0 "
                f"outside), power-law extrapolation beyond."
            )
        return cls(k[good], pk[good])

    def __call__(self, k):
        """P_L(|k|) for an array of wavenumbers k (h/Mpc); 0 at k = 0 (so that the 1/k of the
        velocity kernels never multiplies a non-zero P_L there)."""
        k = np.asarray(k, dtype="f8")
        out = np.zeros_like(k)
        pos = k > 0
        lk = np.log(k[pos])
        val = np.interp(lk, self.lnk, self.lnp)
        lo, hi = lk < self.lnk[0], lk > self.lnk[-1]
        val[lo] = self.lnp[0] + self.n_lo * (lk[lo] - self.lnk[0])
        val[hi] = self.lnp[-1] + self.n_hi * (lk[hi] - self.lnk[-1])
        out[pos] = np.exp(val)
        return out


def load_pk(path: str) -> LinearPk:
    """Two columns (k [h/Mpc], P_L [(Mpc/h)^3]) from a text or .npy file."""
    arr = np.load(path) if path.endswith(".npy") else np.loadtxt(path)
    arr = np.asarray(arr)
    if arr.ndim != 2 or 2 not in arr.shape:
        raise ValueError(f"{path}: expected two columns k, P(k).")
    if arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    return LinearPk(arr[:, 0], arr[:, 1])


def bias_relations(b1: float) -> dict:
    """Optional defaults for the PV-tracer bias, in the basis of Eq. A.4
    (delta ⊃ b2/2 delta^2 + bG2 G2, with the G2 kernel (q1.q2)^2 - 1).

    * bG2: coevolution (zero Lagrangian tidal bias), bG2 = -2/7 (b1 - 1).
    * b2_LL: local Lagrangian with b2^L = 0; in this basis b2 = 0 exactly.
    * b2_lazeyras: separate-universe halo fit of Lazeyras et al. 2016,
      b2^(s2 basis) = 0.412 - 2.143 b1 + 0.929 b1^2 + 0.008 b1^3, converted to this basis with
      b2 = b2^(s2) + 4/3 bG2. Calibrated on halos with b1 >~ 1; check the coefficients against the
      paper before relying on it.
    """
    bG2 = -2.0 / 7.0 * (b1 - 1.0)
    b2_s2 = 0.412 - 2.143 * b1 + 0.929 * b1**2 + 0.008 * b1**3
    return {"bG2": bG2, "b2_LL": 0.0, "b2_lazeyras": b2_s2 + 4.0 / 3.0 * bG2}


def load_params(path: str) -> dict:
    """JSON with f, calH (km/s/(Mpc/h)), b1v, b2v, bG2v. b2v may be "lazeyras" or "local_lagrangian"
    and bG2v may be "coevolution" (see bias_relations); optional qdamp (h/Mpc) for Xi(s).

    These are the parameters of the kernels of Appendix A: the growth rate f, the conformal
    Hubble rate calH = a H of Z1^v = i calH f mu / k (Eq. A.10), and the bias b1v, b2v, bG2v of
    the PV tracers (Eq. A.4; b2v and bG2v enter only the density leg of B_{p,dv,p}).
    """
    with open(path) as fh:
        p = json.load(fh)
    return resolve_params(p, path)


def resolve_params(p: dict, name: str = "params") -> dict:
    """Checks f, calH, b1v, b2v, bG2v and replaces the named bias relations by numbers.

    Returns a copy of p with f, calH, b1v, b2v, bG2v as floats ("lazeyras", "local_lagrangian"
    and "coevolution" evaluated with bias_relations(b1v)); other keys (e.g. qdamp) are kept.
    name is used in the error messages.
    """
    p = dict(p)
    for k in ("f", "calH", "b1v", "b2v", "bG2v"):
        if k not in p:
            raise KeyError(f"{name}: missing parameter {k}.")
    rel = bias_relations(float(p["b1v"]))
    if isinstance(p["bG2v"], str):
        if p["bG2v"] != "coevolution":
            raise ValueError(f"bG2v = {p['bG2v']!r}: use a number or 'coevolution'.")
        p["bG2v"] = rel["bG2"]
    if isinstance(p["b2v"], str):
        key = {"lazeyras": "b2_lazeyras", "local_lagrangian": "b2_LL"}.get(p["b2v"])
        if key is None:
            raise ValueError(
                f"b2v = {p['b2v']!r}: use a number, 'lazeyras' or 'local_lagrangian'."
            )
        p["b2v"] = rel[key]
    for k in ("f", "calH", "b1v", "b2v", "bG2v"):
        p[k] = float(p[k])
    return p


# =================================================================================================
# 2. Perturbation-theory kernels (Appendix A) and the tree-level bispectrum
# =================================================================================================
# Vectors have shape (..., 3); the line of sight is z (the shell average is rotation invariant).


def _norm(v):
    """|v| and 1/|v| (0 where v = 0, so that kernel terms multiplied by P(0) = 0 vanish)."""
    k = np.sqrt(np.sum(v * v, axis=-1))
    with np.errstate(divide="ignore"):
        inv = np.where(k > 0, 1.0 / np.where(k > 0, k, 1.0), 0.0)
    return k, inv


def Z1(field: str, k, p: dict):
    """Linear redshift-space kernels Z1^X(k), line of sight z, for wavevectors k of shape (..., 3).

    * 'd': PV-tracer density, Z1^dv = b1v + f mu^2 (Eq. A.3 with the galaxy bias from the PV sample).
    * 'p' or 'v': momentum or velocity, Z1^p = Z1^v = i calH f mu / k (Eq. A.10; the density
      weighting of the momentum has no effect at linear order).

    mu = khat . z. Returns a complex array of shape k.shape[:-1]; 0 for the velocity at k = 0.
    """
    _, inv = _norm(k)
    muk = k[..., 2] * inv  # mu = khat . z
    if field == "d":
        return p["b1v"] + p["f"] * muk**2 + 0j
    if field in ("p", "v"):
        return 1j * p["calH"] * p["f"] * muk * inv
    raise ValueError(field)


def _F2G2(q1, q2):
    """Real-space SPT kernels F2(q1, q2), G2(q1, q2) (Eq. A.2) and cos = q1hat . q2hat.

    The shift term (q1hat.q2hat)/2 (q1/q2 + q2/q1) is written as (q1.q2)/2 (1/q1^2 + 1/q2^2),
    which stays finite (zero) when q1 or q2 vanishes.
    """
    _, i1 = _norm(q1)
    _, i2 = _norm(q2)
    dot = np.sum(q1 * q2, axis=-1)
    cos = dot * i1 * i2
    # (q1.q2)/2 (1/q1^2 + 1/q2^2) = cos/2 (q2/q1 + q1/q2), finite form with the inverse norms
    shift = 0.5 * dot * (i1**2 + i2**2)
    return 5 / 7 + shift + 2 / 7 * cos**2, 3 / 7 + shift + 4 / 7 * cos**2, cos


def Z2(field: str, q1, q2, p: dict):
    """Second-order redshift-space kernels Z2^X(q1, q2), line of sight z, k = q1 + q2.

    * 'd': PV-tracer density, Eq. A.4 with (b1v, b2v, bG2v); even under (q1, q2) -> (-q1, -q2).
    * 'p': line-of-sight momentum p = (1 + dv) v, Eq. A.11 (non-linear velocity, density
      weighting with b1v only, and the redshift-space remapping term); odd under the sign flip.
    * 'v': mass-weighted redshift-space velocity v_s = p_s / (1 + delta_s), Eq. A.14. Used only
      to check Eq. A.16 (B_pAB = B_{v_s AB} + P P + P P) in the tests.

    Returns a complex array of shape q1.shape[:-1].
    """
    k = q1 + q2
    _, ik = _norm(k)
    _, i1 = _norm(q1)
    _, i2 = _norm(q2)
    f, H = p["f"], p["calH"]
    F2, G2, cos = _F2G2(q1, q2)
    mu = k[..., 2] * ik
    mu1, mu2 = q1[..., 2] * i1, q2[..., 2] * i2
    mu1_q1, mu2_q2 = q1[..., 2] * i1**2, q2[..., 2] * i2**2  # mu_i / q_i
    if field == "d":
        b1 = p["b1v"]
        return (
            b1 * F2
            + f * mu**2 * G2
            + 0.5
            * f
            * k[..., 2]  # the equation is fk\mu, which is also f*k*k[2]/k = f*k[2]
            * (mu1_q1 * (b1 + f * mu2**2) + mu2_q2 * (b1 + f * mu1**2))
            + 0.5 * p["b2v"]
            + p["bG2v"] * (cos**2 - 1.0)
            + 0j
        )
    mu_k = k[..., 2] * ik**2  # mu / k
    if field == "p":
        return (
            1j
            * H
            * f
            * (
                mu_k * G2
                + 0.5 * p["b1v"] * (mu1_q1 + mu2_q2)
                + f * (mu1_q1 * mu2**2 + mu2_q2 * mu1**2)
            )
        )
    if field == "v":
        # f/2 k^2 mu1 mu2 / (q1 q2) = f/2 k^2 (mu1/q1)(mu2/q2)
        return (
            1j
            * H
            * f
            * mu_k
            * (G2 + 0.5 * f * np.sum(k * k, axis=-1) * mu1_q1 * mu2_q2)
        )
    raise ValueError(field)


def Plin_XY(X: str, Y: str, k, p: dict, pk: LinearPk):
    """P_XY(k) = Z1^X(k) Z1^Y(-k) P_L(k), with <X(k) Y(k')> = (2pi)^3 delta_D(k+k') P_XY(k).

    The linear redshift-space cross spectrum defined after Eq. 3.37, line of sight z; e.g. the
    2 P_pv(K_a) P_vp(-K_d) term of the pp merged vertex (Eq. 3.36). Complex in general (P_pv is
    imaginary); P_dvdv is real.
    """
    kn, _ = _norm(k)
    return Z1(X, k, p) * Z1(Y, -k, p) * pk(kn)


def tree_bispectrum(fields: tuple[str, str, str], K1, K2, K3, p: dict, pk: LinearPk):
    """Tree-level bispectrum B_abc(K1, K2, K3), K1 + K2 + K3 = 0 (Eq. 3.37):

        B_abc = 2 Z2^c(-K1, -K2) Z1^a(K1) Z1^b(K2) P_L(K1) P_L(K2) + cyclic,

    i.e. the second-order kernel of each leg is evaluated at minus the wavevectors of the other
    two legs, as the Wick contraction of <a(K1) b(K2) c^(2)(K3)> gives. This matters only for the
    odd momentum kernel Z2^p (Eq. A.11); with Z2(+K1, +K2) the identity Eq. A.16 fails. The factor
    of 2 is because the kernel Z2 is symmetric under the exchange of its two arguments.

    fields: kernel names of the three legs ('d', 'p' or 'v', see Z1 and Z2); K1, K2, K3: arrays
    (..., 3). For a single coincidence the legs are (outer 1, merged, outer 2) with the
    wavevectors of Table 8, e.g. B_{p,dv,p}(k1, k2 - k1, -k2) for i' = j (Eq. 3.36).
    """
    a, b, c = fields
    # P_L of each leg and the linear kernel of each leg at its own wavevector
    P1, P2, P3 = (pk(_norm(K)[0]) for K in (K1, K2, K3))
    Za, Zb, Zc = Z1(a, K1, p), Z1(b, K2, p), Z1(c, K3, p)
    return 2.0 * (
        Z2(c, -K1, -K2, p) * Za * Zb * P1 * P2
        + Z2(a, -K2, -K3, p) * Zb * Zc * P2 * P3
        + Z2(b, -K3, -K1, p) * Zc * Za * P3 * P1
    )


# =================================================================================================
# 3. Single coincidences (Sec. 3.1.3)
# =================================================================================================

# Leg wavevectors (outer 1, merged, outer 2) of the four single coincidences, Table 8, in terms of
# k1, k2. For pppp every merged pair is pp and every outer leg is p. The rows follow from the rule
# stated before Table 8: with the phase exp(-i sum_P K_P . x_P) of Table 5 [tab:sn_coincidences],
# the bispectrum leg at object P has argument K_P. The rows form the conjugate pairs
# (i'=j, i=j') and (i=j, i'=j') (all wavevectors negated).
SINGLE_ROWS = {
    "i'=j": lambda k1, k2: (k1, k2 - k1, -k2),
    "i=j": lambda k1, k2: (-k1, k1 + k2, -k2),
    "i=j'": lambda k1, k2: (-k1, k1 - k2, k2),
    "i'=j'": lambda k1, k2: (k1, -k1 - k2, k2),
}

# The merged leg of each row is k1 -+ k2 up to sign: its P_L and the 1/|k1 -+ k2| of the kernels
# peak where |k1 - k2| ("minus": khat2 ~ khat1) or |k1 + k2| ("plus": khat2 ~ -khat1) is smallest.
SINGLE_NEAR = {"i'=j": "minus", "i=j": "plus", "i=j'": "minus", "i'=j'": "plus"}

_SSTATE: dict = {}


def _k_nodes(kmin: float, kmax: float, nseg: int, ngl: int = 8):
    """Composite Gauss-Legendre quadrature on [kmin, kmax], segments halving in width towards kmin.

    nseg segments of ngl nodes each; the first segment has width 2^-(nseg-1) (kmax - kmin), so the
    integrable peak of P_L(K) / K^n at K -> kmin = |k1 - k2| is resolved. Returns (nodes, weights).
    """
    x, w = roots_legendre(ngl)
    e = np.concatenate([[0.0], np.geomspace(2.0 ** -(nseg - 1), 1.0, nseg)])
    edges = kmin + (kmax - kmin) * e
    a, b = edges[:-1, None], edges[1:, None]
    return (0.5 * (b - a) * x + 0.5 * (b + a)).ravel(), (0.5 * (b - a) * w).ravel()


def _pair_grid(k1: float, k2: float, near: str, nmu: int, nphi: int, nseg: int):
    """Nodes and weights of the joint shell average <f> = int dOmega1/4pi dOmega2/4pi f at |k1| = k1,
    |k2| = k2, line of sight z, resolving the peak at small |k1 - k2| (near = "minus") or |k1 + k2|
    (near = "plus").

    khat1 = (sqrt(1-mu1^2), 0, mu1); khat2 at angle theta from khat1 and azimuth psi about it.
    theta is integrated through K = |k1 -+ k2| (dcos(theta) = K dK / (k1 k2)) with segments refined
    towards K_min = |k1 - k2|; Gauss-Legendre in mu1 and the trapezoid rule in psi are exact for the
    polynomial dependence on mu1 and cos(psi) once K is fixed. Returns K1, K2 (n, 3), mu1, mu2, w.
    """
    # Three integration variables (the azimuth of khat1 about the line of sight z is trivial: the
    # integrand depends on khat1, khat2 only through their angles to z and to each other):
    #   mu1 = khat1 . z                      Gauss-Legendre nodes x, weights wx on [-1, 1]
    #   psi = azimuth of khat2 about khat1   nphi midpoints on [0, 2 pi) (trapezoid rule)
    #   cos = khat1 . khat2 = cos(theta)     through K = |k1 -+ k2|, nodes of _k_nodes
    x, wx = roots_legendre(nmu)
    psi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    K, wK = _k_nodes(abs(k1 - k2), k1 + k2, nseg)
    # K^2 = k1^2 + k2^2 - 2 k1 k2 cos(theta) for K = |k1 - k2| ("minus"); for K = |k1 + k2| the
    # sign of the cosine flips ("plus"). The clip only removes rounding errors at cos = +-1.
    cos = np.clip((k1**2 + k2**2 - K**2) / (2 * k1 * k2), -1.0, 1.0)
    if near == "plus":
        cos = -cos
    # dcos(theta) = K dK / (k1 k2): weight in cos(theta) of each K node
    wcos = wK * K / (k1 * k2)
    # 3-D grid, axes (mu1, psi, cos): mu1 = khat1 . z, ps = psi, ct = cos(theta) = khat1 . khat2
    mu1, ps, ct = np.meshgrid(x, psi, cos, indexing="ij")
    # averages, not integrals: int dmu1 / 2, int dcos(theta) / 2, int dpsi / (2 pi); sum(wt) = 1
    wt = (wx[:, None, None] / 2) * (wcos[None, None, :] / 2) / nphi * np.ones_like(ps)
    # s1 = sin of the angle between khat1 and z; st = sin(theta), theta the angle khat1-khat2
    s1, st = np.sqrt(1 - mu1**2), np.sqrt(1 - ct**2)
    # khat1 in the x-z plane (its azimuth about z is set to 0)
    k1hat = np.stack([s1, np.zeros_like(s1), mu1], axis=-1)
    # orthonormal frame about khat1: e2 = (mu1, 0, -s1), e3 = y, so that
    # khat2 = cos(theta) khat1 + sin(theta) [cos(psi) e2 + sin(psi) e3]
    k2hat = np.stack(
        [
            ct * s1 + st * np.cos(ps) * mu1,
            st * np.sin(ps),
            ct * mu1 - st * np.cos(ps) * s1,
        ],
        axis=-1,
    )
    mu2 = k2hat[..., 2]
    return (
        k1 * k1hat.reshape(-1, 3),
        k2 * k2hat.reshape(-1, 3),
        mu1.ravel(),
        mu2.ravel(),
        wt.ravel(),
    )


def _grids(k1, k2):
    """_pair_grid for both peaks, with the Legendre weights L_l1(mu1) L_l2(mu2) w.

    Returns {"minus": (K1, K2, LLw), "plus": (...)} with LLw of shape (nell, nell, nnodes), so
    that LLw @ f is the shell average <L_l1 L_l2 f> for every (l1, l2) at once.
    """
    out = {}
    for near in ("minus", "plus"):
        K1, K2, mu1, mu2, wt = _pair_grid(k1, k2, near, *_SSTATE["grid"])
        L1 = np.array([eval_legendre(ell, mu1) for ell in _SSTATE["ells"]])
        L2 = np.array([eval_legendre(ell, mu2) for ell in _SSTATE["ells"]])
        out[near] = (K1, K2, L1[:, None, :] * L2[None, :, :] * wt[None, None, :])
    return out


def _single_init(pk_table, params, ells, nmu, nphi, nseg):
    """Worker initialiser of the shell averages (compute_single, compute_double_pp): stores P_L,
    the parameters, the multipoles and the grid sizes in the module state _SSTATE of the worker
    (P_L is passed as a table so that it pickles for spawned workers)."""
    _SSTATE["pk"] = LinearPk(*pk_table)
    _SSTATE["p"] = params
    _SSTATE["ells"] = tuple(ells)
    _SSTATE["grid"] = (nmu, nphi, nseg)


def _single_row(task):
    """Shell averages <L_l1 L_l2 B_S> and <L_l1 L_l2 B_1> for one k1 and all k2, all four rows.

    The two terms of the pp merged vertex (Eq. 3.36), which multiply different window integrals:
        B_S = B_{p,dv,p}(K_a, K_m, K_d)          (times S^pp, window J34S)
        B_1 = 2 P_pv(K_a) P_vp(-K_d)             (window J34)
    with (K_a, K_m, K_d) the legs of Table 8. <...> is the joint average over khat1, khat2 of
    Eq. 3.40 at the bin centres, L_l1(khat1 . z) L_l2(khat2 . z), line of sight z.

    task = (ik1, k1, k2s). Returns (ik1, outS, out1, imag) with outS, out1 of shape
    (4 rows, nell, nell, len(k2s)) and imag the largest imaginary part met (should be ~0).
    """
    ik1, k1, k2s = task
    p, pk = _SSTATE["p"], _SSTATE["pk"]
    nell = len(_SSTATE["ells"])
    outS = np.zeros((len(SINGLE_ROWS), nell, nell, len(k2s)))
    out1 = np.zeros_like(outS)
    imag = 0.0
    for ik2, k2 in enumerate(k2s):
        grids = _grids(k1, k2)
        for r, (name, legs) in enumerate(SINGLE_ROWS.items()):
            K1, K2, LLw = grids[SINGLE_NEAR[name]]
            Ka, Km, Kd = legs(K1, K2)
            # pp merged vertex, Eq. 3.36: S^pp B_{p,dv,p} + 2 P_pv(K_a) P_vp(-K_d); the window
            # factors J34S and J34 multiply them at the end
            BS = tree_bispectrum(("p", "d", "p"), Ka, Km, Kd, p, pk)
            B1 = 2.0 * Plin_XY("p", "v", Ka, p, pk) * Plin_XY("v", "p", -Kd, p, pk)
            imag = max(
                imag, float(np.max(np.abs(BS.imag))), float(np.max(np.abs(B1.imag)))
            )
            # BLAS matrix-vector product; ~0.1% of the time per (k1, k2), the rest is the kernels
            outS[r, :, :, ik2] = LLw @ BS.real
            out1[r, :, :, ik2] = LLw @ B1.real
    return ik1, outS, out1, imag


def compute_single(
    win: dict,
    params: dict,
    pk: LinearPk,
    kmid: np.ndarray,
    ells=DEFAULT_ELLS,
    nmu: int = 16,
    nphi: int = 16,
    nseg: int = 10,
    nproc: int = 1,
    i22: float | None = None,
    start_method: str = "spawn",
) -> dict:
    """C^T from the four single coincidences (Eq. 3.40 summed over the rows of Table 8).

    For pppp each row contributes
        (2l1+1)(2l2+1) / I22^2 [ J34S <L_l1 L_l2 B_{p,dv,p}> + J34 <L_l1 L_l2 2 P_pv P_vp> ],
    the factorised form of Eq. 3.22 with the pp merged vertex of Eq. 3.36. The local
    plane-parallel approximation makes the four estimator terms of Eq. 3.6 equal, which cancels
    their 1/4 (text before Eq. 3.40). Shell averages at the bin centres, quadrature _pair_grid.

    Parameters
    ----------
    win : dict
        Window integrals (window_integrals): I22, J34, J34S.
    params : dict
        f, calH, b1v, b2v, bG2v (resolve_params).
    pk : LinearPk
        Linear matter power spectrum at the effective redshift.
    kmid : array
        Bin centres (h/Mpc).
    ells : tuple
        Multipoles.
    nmu, nphi, nseg : int
        Quadrature of the shell average (see _pair_grid). The default 16, 16, 10 agrees with
        24, 24, 14 to ~3e-9 (dk = 0.009, kmax = 0.4); 8, 8, 5 is already off by ~9%.
    nproc : int
        Worker processes over k1 (1: run in this process).
    i22 : float, optional
        Overrides win["I22"] in the normalisation.
    start_method : str
        "spawn" or "fork", see _pool.

    Returns
    -------
    dict with "cov" (nell, nell, nk, nk), "rows" (the four rows separately, names in
    "row_names"), "shell_BS", "shell_B1" (the shell averages before the window factors) and
    "max_rel_imag" (largest imaginary part relative to the result, should be ~0).
    """
    kmid = np.asarray(kmid, dtype="f8")
    ells = tuple(int(ell) for ell in ells)
    nk, nell = len(kmid), len(ells)
    tasks = [(i, kmid[i], kmid) for i in range(nk)]
    args = ((pk.k, pk.pk), params, ells, nmu, nphi, nseg)
    shS = np.zeros((len(SINGLE_ROWS), nell, nell, nk, nk))
    sh1 = np.zeros_like(shS)
    imag = 0.0
    t0 = time.time()
    # Using a multiprocessing pool to parallelize the computation over k1
    with _pool(nproc, _single_init, args, start_method) as pool:
        it = (
            map(_single_row, tasks)
            if pool is None
            else pool.imap_unordered(_single_row, tasks)
        )
        for ik1, oS, o1, im in it:
            shS[:, :, :, ik1, :] = oS
            sh1[:, :, :, ik1, :] = o1
            imag = max(imag, im)
    logger.info(f"single: {nk} x {nk} k pairs in {time.time() - t0:.1f} s.")
    I22 = win["I22"] if i22 is None else i22
    # (2l1+1)(2l2+1) / (I22^pp)^2 of Eq. 3.40, times the window integral of each S_n
    pref = (
        np.array([[(2 * l1 + 1) * (2 * l2 + 1) for l2 in ells] for l1 in ells])[
            None, :, :, None, None
        ]
        / I22**2
    )
    rows = pref * (win["J34S"] * shS + win["J34"] * sh1)
    scale = max(np.max(np.abs(shS)), np.max(np.abs(sh1)), 1e-300)
    return {
        "cov": rows.sum(axis=0),
        "rows": rows,
        "row_names": np.array(list(SINGLE_ROWS)),
        "shell_BS": shS,
        "shell_B1": sh1,
        "max_rel_imag": imag / scale,
    }


# =================================================================================================
# 4. Double coincidences: angular algebra (Appendix B.2, Eq. B.6-B.9, Table 11)
# =================================================================================================


@lru_cache(maxsize=None)
def angular_C(n: int, npr: int) -> dict:
    """C^{n n'}_L(mu, mu', c) of Eq. B.6 as sympy expressions, by the projection of the azimuthal
    average (Eqs. B.7-B.8; the projection is Eq. B.8). Returns {L: expr}, zeros omitted.

    Defined by <(qhat.xhat)^n (qhat.xhat')^n'>_phi = sum_L C^{nn'}_L L_L(qhat.shat), with shat as
    the polar axis and mu = xhat.shat, mu' = xhat'.shat, c = xhat.xhat' (Eqs. B.4, B.5). c is
    kept as a variable: the products of the sines give powers of (c - mu mu'), so the result can
    contain c^2. On the pair geometry (Eq. B.5) (c - mu mu')^2 = (1 - mu^2)(1 - mu'^2), which
    reduces these expressions to the forms linear in c listed in Table 11.
    """
    import sympy as sp

    # Frame with shat along z and xhat, xhat' in the x-z plane (the observer, x and x' are coplanar,
    # App. B "Geometry"); q is the Fourier wavevector of the correlator (Eq. 3.53):
    #   mu  = xhat . shat         (cosine of the line of sight at x with the separation)
    #   mup = xhat' . shat        (mu' of the notes, the same at x')
    #   c   = xhat . xhat'        (cosine between the two lines of sight, Eq. B.5)
    #   u   = qhat . shat         (the argument of L_L(qhat . shat) in Eq. B.6)
    #   cp  = cos(phi), phi the azimuth of qhat about shat (averaged over in Eqs. B.6-B.7)
    #   sx  = sqrt(1 - mu^2), sy = sqrt(1 - mu'^2): the x components of xhat and xhat', kept as
    #         symbols so that the products sx sy can be replaced by c - mu mu' below
    mu, mup, c, u, cp, sx, sy = sp.symbols("mu mup c u cp sx sy")
    # su = sqrt(1 - u^2), the component of qhat perpendicular to shat
    su = sp.sqrt(1 - u**2)
    # xhat = (sx, 0, mu), xhat' = (sy, 0, mup), qhat = (su cos phi, su sin phi, u), with s along z
    # a = qhat . xhat and b = qhat . xhat', the two kernel angles of Eq. B.6
    a = u * mu + su * sx * cp
    b = u * mup + su * sy * cp
    # expr = (qhat . xhat)^n (qhat . xhat')^n', the left-hand side of Eq. B.6 before averaging
    expr = sp.expand(a**n * b**npr)
    # azimuthal average: <cos^k phi> = 0 for odd k, binomial(k, k/2) / 2^k for even k
    # poly: expr as a polynomial in cp; avg: its average over phi, a function of (u, mu, mu', sx, sy)
    poly = sp.Poly(expr, cp)
    avg = 0
    for (kpow,), coeff in poly.terms():
        if kpow % 2 == 0:
            avg += coeff * sp.Rational(math.comb(kpow, kpow // 2), 2**kpow)
    avg = sp.expand(avg)
    # sx sy = c - mu mu', sx^2 = 1 - mu^2, sy^2 = 1 - mu'^2 (both points on the same side of s)
    # Each term sx^ex sy^ey is split into (sx sy)^m with m = min(ex, ey), and the leftover even
    # powers sx^rx or sy^ry; out is then a polynomial in (u, mu, mu', c) only.
    out = 0
    for (ex, ey), coeff in sp.Poly(avg, sx, sy).terms():
        m = min(ex, ey)
        rx, ry = ex - m, ey - m
        if rx % 2 or ry % 2:
            raise RuntimeError(
                "odd power of a single sine left after the azimuthal average"
            )
        out += (
            coeff
            * (c - mu * mup) ** m
            * (1 - mu**2) ** (rx // 2)
            * (1 - mup**2) ** (ry // 2)
        )
    out = sp.expand(out)
    # Legendre projection in u (Eq. B.8): C_L = (2L+1)/2 int_{-1}^{1} du out(u) L_L(u), so that
    # out = sum_L C_L L_L(u) (Eq. B.6); out has degree n + n' in u, hence L <= n + n'.
    # res = {L: C^{nn'}_L(mu, mu', c)}
    res = {}
    for L in range(n + npr + 1):
        CL = sp.expand(
            sp.Rational(2 * L + 1, 2)
            * sp.integrate(sp.expand(out * sp.legendre(L, u)), (u, -1, 1))  # type: ignore
        )
        if CL != 0:
            res[L] = CL
    return res


def correlator_terms(A: str, B: str, params: dict) -> dict:
    """<O^A(x) O^B(x')> = sum_{(m, L)} poly_{m,L}(mu, mu', c) Xi^(m)_L(s) (Eqs. 3.53, B.9).

    A, B in {'d' (PV-tracer density, b1v), 'v'}. The polynomials include i^L and the kernel
    constants (complex sympy expressions with the numerical parameters substituted).

    This is the compact form Eq. B.14, sum_t c_t g_t Xi^(m_t)_{L_t}, with the terms of equal
    (m, L) collected: the kernels Z1^A(q; xhat) at x and Z1^B(-q; xhat') at x' (Eq. 3.53) are
    expanded in powers of qhat.xhat and qhat.xhat', each power is projected with angular_C, and
    the q integral with e^{i q.s} gives i^L Xi^(m)_L(s) (Eq. B.9; m = number of velocity legs).
    For pppp, A = B = 'd' gives xi_{dv dv} of Eq. B.10 (the pp x pp correlator S S <dv dv>,
    Table 10, with S^pp in the pair weights).
    """
    import sympy as sp

    qa, qb = sp.symbols("qa qb")  # qhat . xhat, qhat . xhat'
    f, H, b1 = sp.Float(params["f"]), sp.Float(params["calH"]), sp.Float(params["b1v"])

    def kern(field, at_x):
        """Z1 of `field` as a polynomial in qhat.xhat (at x) or qhat.xhat' (at x', argument -q),
        and its power m of 1/q."""
        q = qa if at_x else qb
        sign = 1 if at_x else -1  # Z1(-q) at x'
        if field == "d":
            return b1 + f * q**2, 0
        if field == "v":
            return sign * sp.I * H * f * q, 1  # times 1/q^1
        raise ValueError(field)

    ka, ma = kern(A, True)
    kb, mb = kern(B, False)
    m = ma + mb
    prod = sp.Poly(sp.expand(ka * kb), qa, qb)
    terms: dict = {}
    for (n, npr), coeff in prod.terms():
        for L, CL in angular_C(n, npr).items():
            terms[(m, L)] = terms.get((m, L), 0) + coeff * sp.I**L * CL
    return {key: sp.expand(val) for key, val in terms.items() if sp.expand(val) != 0}


# Legendre placement (Table 9): for each coincidence, the four estimator terms E1-E4 give the
# position (0: x, mu; 1: x', mu') of L_l1 and of L_l2. phase2 is the sign of the k2 phase of
# Eq. 3.42 (e^{+i k2.s}) / Eq. 3.57 (e^{-i k2.s}), which gives (phase2 i)^l2 in Eq. B.4.
# "ad,bc" is the coincidence i = j', i' = j (merged pairs ad at x, bc at x'); "ac,bd" is i = j,
# i' = j' (ac at x, bd at x'), App. B.4. For pppp both use the same pair moments.For "placement",
# 0 means x, mu; 1 means x', mu'.
DOUBLE_COINCIDENCES = {
    "ad,bc": {"phase2": +1, "placements": ((0, 1), (0, 0), (1, 1), (1, 0))},
    "ac,bd": {"phase2": -1, "placements": ((0, 0), (0, 1), (1, 0), (1, 1))},
}


def moment_coefficients(poly, l1: int, l2: int, place: tuple[int, int]) -> list:
    """Monomials ((e1, e2, e3), complex coefficient) of L_l1(mu_P1) L_l2(mu_P2) poly(mu, mu', c).

    These are the coefficients gamma^(t)_{l1 l2, e} of the expansion before Eq. B.17,
    L_l1 L_l2 g_t = sum_e gamma_e mu^e1 mu'^e2 c^e3, for one correlator term poly (from
    correlator_terms) and one Legendre placement (DOUBLE_COINCIDENCES; place[i] = 0: mu, 1: mu').
    Contracted with the pair moments N_e (Eq. B.16) they give the window part of Eq. B.15.
    """
    import sympy as sp

    mu, mup, c = sp.symbols("mu mup c")
    var = (mu, mup)
    expr = sp.expand(
        sp.legendre(l1, var[place[0]]) * sp.legendre(l2, var[place[1]]) * poly  # type: ignore
    )
    return [
        (e, complex(v)) for e, v in sp.Poly(expr, mu, mup, c).terms()
    ]  # create list of monomials and their coefficients


# Generic parameter values, used only by needed_monomials to decide WHICH pair moments N_e the
# pair counter accumulates; the covariance itself uses the user's f, calH, b1v (compute_double
# calls correlator_terms with them).
# * f, calH, b1v only scale the coefficients gamma_e of the monomials mu^e1 mu'^e2 c^e3; they do
#   not change which monomials appear, so any generic values give the same moment list.
# * This keeps the pair counts cosmology independent: count_pairs can run before set_params, and
#   the saved moments can be reused for any f, calH, b1v (e.g. in an MCMC) without recounting.
# * Special values (f = 0, b1v = 0, or an exact cancellation between terms) would zero some
#   gamma_e and drop those moments, so counts reused later with other parameters would be
#   incomplete. These arbitrary values avoid that; calH only scales terms, so 1.0 is safe.
# * needed_monomials is lru_cached and needs hashable arguments, so it cannot take a params dict.
_GENERIC_PARAMS = {"f": 0.5317, "calH": 1.0, "b1v": 1.3171}


@lru_cache(maxsize=None)
def needed_monomials(ell_max: int, correlators=PAIR_CORRELATORS) -> tuple:
    """The moments (e1, e2, e3) that compute_double uses for even l1, l2 <= ell_max, both
    coincidences and all placements, closed under e1 <-> e2 (symmetrise_pairs needs the swap).
    For pppp and ell_max = 4: 50 of the 11 x 11 x 3 = 363 moments up to mu^10 mu'^10 c^2.

    The bound e1, e2 <= l1 + l2 + 2 of the text after Eq. B.16 allows ~240 moments per s bin; only
    those with a non-zero coefficient gamma (moment_coefficients) are counted, which is what makes
    the pair loop cheap. c^2 appears because angular_C keeps c as a variable.
    """
    need = set()
    ells = range(0, int(ell_max) + 1, 2)
    for A, B in correlators:
        terms = correlator_terms(A, B, _GENERIC_PARAMS)
        for l1 in ells:
            for l2 in ells:
                for spec in DOUBLE_COINCIDENCES.values():
                    for place in spec["placements"]:
                        for poly in terms.values():
                            need |= {
                                e for e, _ in moment_coefficients(poly, l1, l2, place)
                            }
    need |= {(e2, e1, e3) for e1, e2, e3 in need}
    return tuple(sorted(tuple(int(x) for x in e) for e in need))


def bin_averaged_jl(ell: int, kedges, s, ngl: int = 8):
    """jbar_l(k s) = int_bin k^2 j_l(k s) dk / int_bin k^2 dk, shape (nk, ns).

    The bin average of the exact shell average of the phase, Eq. B.3: for a k bin of finite width
    j_l(ks) is replaced by jbar_l (text after Eq. B.3). ngl Gauss-Legendre nodes per bin.
    """
    x, w = roots_legendre(ngl)
    out = np.empty((len(kedges) - 1, len(s)))
    for i, (lo, hi) in enumerate(zip(kedges[:-1], kedges[1:])):
        kk = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        ww = w * kk**2
        out[i] = (ww[:, None] * spherical_jn(ell, kk[:, None] * s[None, :])).sum(
            0
        ) / ww.sum()
    return out


def Xi(
    m: int, L: int, s, pk: LinearPk, qdamp: float, qmax_factor: float = 6.0, dq=None
):
    """Xi^(m)_L(s) = int q^2 dq / (2 pi^2) q^-m P_L(q) j_L(q s) exp(-(q/qdamp)^2) (Eq. B.9).

    The damping regulates the discrete pair sum at q >> 2 kmax, which the shell-averaged phase does
    not probe (App. B.3). It must leave q ~ |k1 +- k2| <= 2 kmax undamped: qdamp = 3 kmax biased
    the off-diagonal elements low by up to ~10%; the default 10 kmax agrees with the plane-parallel
    limit to <~1% in a far-field test. Vary qdamp to check. In a PV-like test (r < 300 Mpc/h,
    dk = 0.009, kmax = 0.4) the result converges as ~qdamp^-2: 10 kmax is low by ~0.5% on the
    l = 0 diagonal at kmax (~0.1% at k = 0.1, <0.1% for l = 2, 4); 20 kmax by ~0.15%.

    m: number of velocity legs (powers of 1/q); L: order of the spherical Bessel function; s:
    separations (Mpc/h). Midpoint rule on 0 < q < qmax_factor qdamp with a step dq fine enough
    for both the damping and the oscillation of j_L(q smax). Returns an array of shape s.
    """
    s = np.asarray(s, dtype="f8")
    smax = max(float(np.max(s)), 1.0)
    qmax = qmax_factor * qdamp
    if dq is None:
        dq = min(qdamp / 200.0, np.pi / (16.0 * smax))
    q = np.arange(0.5 * dq, qmax, dq)  # midpoint rule
    integrand = q ** (2 - m) * pk(q) * np.exp(-((q / qdamp) ** 2)) * dq / (2 * np.pi**2)
    out = np.empty_like(s)
    for i0 in range(0, len(s), 256):  # blocks of s to limit memory
        sb = s[i0 : i0 + 256]
        out[i0 : i0 + 256] = integrand @ spherical_jn(L, q[:, None] * sb[None, :])
    return out


def compute_double(
    win: dict,
    pairs: dict,
    params: dict,
    pk: LinearPk,
    kedges,
    ells=DEFAULT_ELLS,
    qdamp: float | None = None,
    i22: float | None = None,
) -> dict:
    """C^T from the two double coincidences, all four estimator terms each (Eq. B.15 summed over
    Table 9), shape (nell, nell, nk, nk).

    Exact in configuration space (App. B): each object keeps its own line of sight and no
    slowly-varying-window approximation is made. For each coincidence (Eq. 3.42: ad,bc; Eq. 3.57:
    ac,bd) and estimator term E1-E4,

        (2l1+1)(2l2+1) / (4 I22^2) (-i)^l1 (+-i)^l2
            x sum_n jbar_l1(k1 s_n) jbar_l2(k2 s_n) sum_t [sum_e gamma^(t)_e N_e(s_n)] Xi_t(s_n),

    which is Eq. B.15 with the x, x' integrals replaced by the pair moments N_e of Eq. B.16 (the
    pair weights carry W12 S^pp at both ends, i.e. the pp x pp correlator S S <dv dv> of Eq. 3.51
    and Table 10). The sum over s bins is done directly, with Xi evaluated at the weighted mean
    separation of each bin; this equals the kernel route of Eqs. B.17-B.18.

    Parameters
    ----------
    win : dict
        Window integrals; only I22 is used (normalisation).
    pairs : dict
        Ordered-pair moments (symmetrise_pairs): N (ns, nmono), sumw, s_eff, monomials.
    params : dict
        f, calH, b1v (and optionally qdamp), see resolve_params.
    pk : LinearPk
        Linear matter power spectrum.
    kedges : array
        k-bin edges (h/Mpc); the Bessel functions are bin-averaged (bin_averaged_jl).
    ells : tuple
        Even multipoles, <= the ell_max of the pair counts.
    qdamp : float, optional
        Damping of P_L in Xi; default params["qdamp"] or 10 kedges[-1].
    i22 : float, optional
        Overrides win["I22"].

    Returns
    -------
    dict with "cov", "per_coincidence" (ad,bc and ac,bd separately, names in
    "coincidence_names"), "max_rel_imag" (should be ~0) and the "qdamp" used.
    """
    kedges = np.asarray(kedges, dtype="f8")
    ells = tuple(int(ell) for ell in ells)
    N, s_eff, sw = pairs["N"], pairs["s_eff"], pairs["sumw"]
    good = sw != 0
    N, s = N[good], s_eff[good]
    column = {tuple(int(x) for x in m): i for i, m in enumerate(pairs["monomials"])}
    if qdamp is None:
        # qdamp = params.get("qdamp", 3.0 * kedges[-1])
        qdamp = params.get("qdamp", 10.0 * kedges[-1])
    terms = correlator_terms(
        "d", "d", params
    )  # pp x pp: S S <dv dv>, S in the pair weights
    xis = {key: Xi(key[0], key[1], s, pk, qdamp) for key in terms}  # type: ignore
    jbar = {ell: bin_averaged_jl(ell, kedges, s) for ell in set(ells)}
    I22 = win["I22"] if i22 is None else i22
    nk, nell = len(kedges) - 1, len(ells)
    cov = np.zeros((nell, nell, nk, nk), dtype="c16")
    per_coinc = {name: np.zeros_like(cov) for name in DOUBLE_COINCIDENCES}
    for a, l1 in enumerate(ells):
        for b, l2 in enumerate(ells):
            # prefactor of Eq. 3.6: the 1/4 weights each of the four estimator terms
            pref = (2 * l1 + 1) * (2 * l2 + 1) / (4.0 * I22**2)
            for name, spec in DOUBLE_COINCIDENCES.items():
                # shell-averaged phase, Eq. B.4: (-i)^l1 for k1, (+i)^l2 (ad,bc) or (-i)^l2 (ac,bd)
                phase = (-1j) ** l1 * (spec["phase2"] * 1j) ** l2
                for place in spec["placements"]:
                    G = np.zeros(len(s), dtype="c16")  # sum over (m, L) of moments x Xi
                    for key, poly in terms.items():
                        mom = np.zeros(len(s), dtype="c16")
                        for (e1, e2, e3), coef in moment_coefficients(
                            poly, l1, l2, place
                        ):
                            col = column.get((e1, e2, e3))
                            if col is None:
                                raise ValueError(
                                    f"Needs the moment mu^{e1} mu'^{e2} c^{e3}, which was not "
                                    f"counted: prepare with a larger --ell-max."
                                )
                            mom += coef * N[:, col]
                        G += mom * xis[key]
                    # sum over s bins of jbar_l1(k1 s) G(s) jbar_l2(k2 s), for all (k1, k2)
                    block = pref * phase * (jbar[l1] * G[None, :]) @ jbar[l2].T
                    per_coinc[name][a, b] += block
                    cov[a, b] += block
    scale = max(float(np.max(np.abs(cov.real))), 1e-300)  # type: ignore
    return {
        "cov": cov.real,  # type: ignore
        "per_coincidence": np.array([per_coinc[n].real for n in DOUBLE_COINCIDENCES]),  # type: ignore
        "coincidence_names": np.array(list(DOUBLE_COINCIDENCES)),
        "max_rel_imag": float(np.max(np.abs(cov.imag))) / scale,  # type: ignore
        "qdamp": qdamp,
    }


def _double_pp_row(task):
    """<L_l1 L_l2 P_dvdv(k1 - k2)> and <L_l1 L_l2 P_dvdv(k1 + k2)> for one k1 and all k2.

    The shell averages of the slowly varying window limit (Eq. 3.58 for pp): "ad,bc" gives
    P(k1 - k2), "ac,bd" P(k1 + k2). task = (ik1, k1, k2s); returns (ik1, out) with out of shape
    (2, nell, nell, len(k2s)).
    """
    ik1, k1, k2s = task
    p, pk = _SSTATE["p"], _SSTATE["pk"]
    nell = len(_SSTATE["ells"])
    out = np.zeros((2, nell, nell, len(k2s)))
    for ik2, k2 in enumerate(k2s):
        grids = _grids(k1, k2)
        # P_dvdv(K) = Z1^dv(K) Z1^dv(-K) P_L(K), real and even in K
        K1, K2, LLw = grids["minus"]
        out[0, :, :, ik2] = LLw @ Plin_XY("d", "d", K1 - K2, p, pk).real
        K1, K2, LLw = grids["plus"]
        out[1, :, :, ik2] = LLw @ Plin_XY("d", "d", K1 + K2, p, pk).real
    return ik1, out


def compute_double_pp(
    win: dict,
    params: dict,
    pk: LinearPk,
    kmid,
    ells=DEFAULT_ELLS,
    nmu: int = 16,
    nphi: int = 16,
    nseg: int = 10,
    nproc: int = 1,
    i22: float | None = None,
    start_method: str = "spawn",
) -> dict:
    """Plane-parallel, local double coincidences (comparison for compute_double):
        (2l1+1)(2l2+1) J24S / I22^2 < L_l1 L_l2 [P_dvdv(k1 - k2) + P_dvdv(k1 + k2)] >.

    With one line of sight the four estimator terms of each coincidence are equal (the 1/4
    cancels), and with a window slowly varying on the correlation length the pair sum of
    W12^S W12^S xi(s) e^{-i(k1 -+ k2).s} is J24S P_dvdv(k1 -+ k2): "ad,bc" gives k1 - k2, "ac,bd"
    k1 + k2. For even l2 the two are equal (k2 -> -k2), the factor 2 of Wadekar & Scoccimarro
    Eq. 92. Shell averages at the bin centres on the grid of compute_single (_pair_grid).

    This is Eq. 3.58 (the slowly varying window limit of Eqs. 3.42 and 3.57) for pp x pp, with
    I24 -> J24S = int (n w^2 S^pp)^2 and Z1^2 -> Z1^dv(K) Z1^dv(-K). The notes do not use this
    limit: near the diagonal the contributing separations ~ 1/|k1 - k2| reach the window scale
    (text after Eq. 3.58). Arguments as compute_single (win needs I22, J24S); returns "cov",
    "per_coincidence", "coincidence_names" and "max_rel_imag" (0, the integrand is real).
    """
    if "J24S" not in win:
        raise KeyError("windows.json has no J24S: rerun prepare with this version.")
    kmid = np.asarray(kmid, dtype="f8")
    ells = tuple(int(ell) for ell in ells)
    nk, nell = len(kmid), len(ells)
    tasks = [(i, kmid[i], kmid) for i in range(nk)]
    args = ((pk.k, pk.pk), params, ells, nmu, nphi, nseg)
    sh = np.zeros((2, nell, nell, nk, nk))
    t0 = time.time()
    with _pool(nproc, _single_init, args, start_method) as pool:
        it = (
            map(_double_pp_row, tasks)
            if pool is None
            else pool.imap_unordered(_double_pp_row, tasks)
        )
        for ik1, o in it:
            sh[:, :, :, ik1, :] = o
    logger.info(f"double_pp: {nk} x {nk} k pairs in {time.time() - t0:.1f} s.")
    I22 = win["I22"] if i22 is None else i22
    pref = (
        np.array([[(2 * l1 + 1) * (2 * l2 + 1) for l2 in ells] for l1 in ells])[
            None, :, :, None, None
        ]
        * win["J24S"]
        / I22**2
    )
    per_coinc = pref * sh
    return {
        "cov": per_coinc.sum(axis=0),
        "per_coincidence": per_coinc,
        "coincidence_names": np.array(list(DOUBLE_COINCIDENCES)),
        "max_rel_imag": 0.0,
    }


# =================================================================================================
# 5. Pair moments (Eq. B.16): numba threads or numpy processes, and the job array
# =================================================================================================

_PSTATE: dict = {}


def _pair_init(pos, weights, ds, nsbin, smax, monos, jblock):
    """Worker initialiser of the numpy pair counts: stores the randoms, their distances r = |x|,
    pair weights and the s binning in the module state _PSTATE of the worker."""
    _PSTATE.update(
        pos=pos,
        r=np.sqrt(np.sum(pos**2, axis=1)),
        w=weights,
        ds=ds,
        nsbin=nsbin,
        smax=smax,
        monos=monos,
        emax=int(monos[:, :2].max()),
        cmax=int(monos[:, 2].max()),
        jblock=jblock,
    )


def _powers(x, emax):
    """[x^0, x^1, ..., x^emax] as an array of shape (emax + 1, len(x))."""
    out = np.empty((emax + 1, len(x)))
    out[0] = 1.0
    for e in range(1, emax + 1):
        out[e] = out[e - 1] * x
    return out


def _pair_rows(rows):
    """Moments over the pairs (i, j > i) for the rows i in `rows`, with x = x_i, x' = x_j.

    s = x_i - x_j, mu = xhat_i . shat = (r_i^2 - x_i.x_j) / (r_i s),
    mu' = xhat_j . shat = (x_i.x_j - r_j^2) / (r_j s), c = xhat_i . xhat_j.
    Accumulates the dense grid of moments with matrix products and returns the columns `monos`.

    The unordered half of the sum of Eq. B.16 (symmetrise_pairs adds the pairs (j, i)), with the
    angles of Eqs. B.4 and B.5. numpy backend; _nb_pair_rows is the numba equivalent. Returns
    (M (nsbin, len(monos)), sum of w_i w_j per bin, sum of w_i w_j s per bin, number of pairs).
    """
    pos, r, w = _PSTATE["pos"], _PSTATE["r"], _PSTATE["w"]
    ds, nsbin, smax, emax, cmax, jblock = (
        _PSTATE[k] for k in ("ds", "nsbin", "smax", "emax", "cmax", "jblock")
    )
    monos = _PSTATE["monos"]
    M = np.zeros((nsbin, emax + 1, emax + 1, cmax + 1))
    sumw = np.zeros(nsbin)
    sumws = np.zeros(nsbin)
    npairs = 0
    # M[b, e1, e2, e3] = sum over pairs in s bin b of w_i w_j mu^e1 mu'^e2 c^e3: the dense grid of
    # all moments up to mu^emax mu'^emax c^cmax. Only the columns `monos` are returned at the end.
    # sumw, sumws: sum of w_i w_j and of w_i w_j s per s bin (normalisation and mean s of each bin).
    # xi, ri, wi: positions (Mpc/h, observer at the origin), distances |x_i| and weights of the
    # rows i handled by this call (one task of the pool).
    xi, ri, wi = pos[rows], r[rows], w[rows]
    n = len(pos)
    # Loop over the partners j in blocks [j0, j1) of jblock randoms, so the (len(rows), jblock)
    # arrays below fit in memory. Only j > i is needed (unordered pairs), so the first block starts
    # after the smallest row; the mask below removes the remaining j <= i.
    for j0 in range(int(rows.min()) + 1, n, jblock):
        j1 = min(n, j0 + jblock)
        # dot[a, b] = x_i . x_j for every row i = rows[a] and partner j = j0 + b (one matrix product)
        dot = xi @ pos[j0:j1].T
        rj = r[j0:j1]
        # pair separation s = |x_i - x_j| from s^2 = r_i^2 + r_j^2 - 2 x_i.x_j; the clip removes the
        # tiny negative values rounding can give for (nearly) coincident points
        s2 = ri[:, None] ** 2 + rj[None, :] ** 2 - 2.0 * dot
        s = np.sqrt(np.clip(s2, 0.0, None))
        # keep the pairs with j > i (each unordered pair once; symmetrise_pairs adds (j, i)),
        # s > 0 (drop i = j and duplicated positions, where shat is undefined) and s < smax
        mask = (np.arange(j0, j1)[None, :] > rows[:, None]) & (s > 0) & (s < smax)
        # ii, jj: indices of the kept pairs into the rows (xi, ri, wi) and into the block [j0, j1)
        ii, jj = np.nonzero(mask)
        if len(ii) == 0:
            continue
        # sv, dv: s and x_i . x_j of the kept pairs (1D, one entry per pair); rI, rJ: r_i and r_j
        sv, dv = s[ii, jj], dot[ii, jj]
        rI, rJ = ri[ii], rj[jj]
        # The three angles of the pair with shat = (x_i - x_j) / s (Eqs. B.4, B.5):
        #   mu  = xhat_i . shat = x_i . (x_i - x_j) / (r_i s) = (r_i^2 - x_i.x_j) / (r_i s)
        #   mup = xhat_j . shat = x_j . (x_i - x_j) / (r_j s) = (x_i.x_j - r_j^2) / (r_j s)
        #   c   = xhat_i . xhat_j = x_i.x_j / (r_i r_j)
        # clipped to [-1, 1] against rounding so the powers below stay bounded.
        mu = np.clip((rI**2 - dv) / (rI * sv), -1, 1)
        mup = np.clip((dv - rJ**2) / (rJ * sv), -1, 1)
        c = np.clip(dv / (rI * rJ), -1, 1)
        # pair weight w_i w_j, where each w is alpha w^2 S^pp of that random (prepare_arrays), so
        # w_i w_j is the per-pair weight of the moments N_e of Eq. B.16
        ww = wi[ii] * w[j0:j1][jj]
        # s bin of each pair, bins of width ds starting at 0; the minimum guards s just below smax
        # from landing in bin nsbin through rounding
        ib = np.minimum((sv / ds).astype(np.int32), nsbin - 1)
        sumw += np.bincount(ib, weights=ww, minlength=nsbin)
        sumws += np.bincount(ib, weights=ww * sv, minlength=nsbin)
        npairs += len(ii)
        # sort by s bin (stable radix-like sort on small ints), then one small matrix product per bin
        order = np.argsort(ib, kind="stable")
        ib, mu, mup, c, ww = ib[order], mu[order], mup[order], c[order], ww[order]
        # A[e3][e1, p] = w_p mu_p^e1 c_p^e3 for pair p: the mu and c factors with the weight folded
        # in, built for each power of c by repeated multiplication
        A = [_powers(mu, emax) * ww]
        for _ in range(cmax):
            A.append(A[-1] * c)
        # Bp[e2, p] = mup_p^e2: the mu' factor
        Bp = _powers(mup, emax)
        # counts[b] = number of pairs in s bin b; after the sort the pairs of bin b are the
        # contiguous slice edges[b]:edges[b + 1]
        counts = np.bincount(ib, minlength=nsbin)
        edges = np.concatenate([[0], np.cumsum(counts)])
        for bidx in np.flatnonzero(counts):
            sl = slice(edges[bidx], edges[bidx + 1])
            # sum_p A[e3][e1, p] Bp[e2, p] = sum_p w_p mu_p^e1 mu'_p^e2 c_p^e3 for all (e1, e2) at
            # once: a (emax+1, npair) x (npair, emax+1) matrix product per power of c
            for e3 in range(cmax + 1):
                M[bidx, :, :, e3] += A[e3][:, sl] @ Bp[:, sl].T
    # keep only the moments compute_double uses (needed_monomials): columns (e1, e2, e3) of monos
    return M[:, monos[:, 0], monos[:, 1], monos[:, 2]], sumw, sumws, npairs


if HAVE_NUMBA:
    assert numba is not None

    @numba.njit(cache=True)
    def _nb_pair_rows(
        pos, r, w, rows, ds, nsbin, smax, E1, E2, E3, emax, cmax, M, sumw, sumws
    ):
        """Same moments as _pair_rows, one pair at a time; M[s bin, monomial] for `rows`.

        Accumulates into M, sumw, sumws in place (Eq. B.16, pairs j > i, 0 < s < smax) and returns
        the number of pairs. E1, E2, E3: exponents of mu, mu', c of each counted monomial.
        """
        n = pos.shape[0]
        nmono = E1.shape[0]
        pm = np.empty(emax + 1)
        pp = np.empty(emax + 1)
        pc = np.empty(cmax + 1)
        smax2 = smax * smax
        npairs = 0
        for ii in range(rows.shape[0]):
            i = rows[ii]
            x0, x1, x2 = pos[i, 0], pos[i, 1], pos[i, 2]
            ri = r[i]
            wi = w[i]
            for j in range(i + 1, n):
                d0 = x0 - pos[j, 0]
                d1 = x1 - pos[j, 1]
                d2 = x2 - pos[j, 2]
                s2 = d0 * d0 + d1 * d1 + d2 * d2
                if s2 >= smax2 or s2 == 0.0:
                    continue
                s = np.sqrt(s2)
                rj = r[j]
                dot = x0 * pos[j, 0] + x1 * pos[j, 1] + x2 * pos[j, 2]
                mu = min(1.0, max(-1.0, (ri * ri - dot) / (ri * s)))
                mup = min(1.0, max(-1.0, (dot - rj * rj) / (rj * s)))
                c = min(1.0, max(-1.0, dot / (ri * rj)))
                ww = wi * w[j]
                b = min(int(s / ds), nsbin - 1)
                sumw[b] += ww
                sumws[b] += ww * s
                pm[0] = ww
                pp[0] = 1.0
                for e in range(1, emax + 1):
                    pm[e] = pm[e - 1] * mu
                    pp[e] = pp[e - 1] * mup
                pc[0] = 1.0
                for e in range(1, cmax + 1):
                    pc[e] = pc[e - 1] * c
                for m in range(nmono):
                    M[b, m] += pm[E1[m]] * pp[E2[m]] * pc[E3[m]]
                npairs += 1
        return npairs

    @numba.njit(parallel=True, cache=True)
    def _nb_count_pairs(pos, w, rows, ds, nsbin, smax, E1, E2, E3, emax, cmax, nchunk):
        """Threads over nchunk strided subsets of rows, each with its own accumulators.

        Thread-local moment arrays summed at the end, as described in App. B.5. Strided subsets
        balance the work, since row i has n - i - 1 partners j > i. Returns (M, sumw, sumws,
        npairs) as _pair_rows.
        """
        r = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2 + pos[:, 2] ** 2)
        M = np.zeros((nchunk, nsbin, E1.shape[0]))
        sw = np.zeros((nchunk, nsbin))
        sws = np.zeros((nchunk, nsbin))
        npr = np.zeros(nchunk, dtype=np.int64)
        assert numba is not None
        for k in numba.prange(nchunk):
            npr[k] = _nb_pair_rows(
                pos,
                r,
                w,
                rows[k::nchunk],
                ds,
                nsbin,
                smax,
                E1,
                E2,
                E3,
                emax,
                cmax,
                M[k],
                sw[k],
                sws[k],
            )
        return M.sum(axis=0), sw.sum(axis=0), sws.sum(axis=0), npr.sum()


def _resolve_backend(backend: str) -> str:
    """'auto' -> 'numba' if installed, else 'numpy'; checks an explicit choice."""
    if backend == "auto":
        return "numba" if HAVE_NUMBA else "numpy"
    if backend == "numba" and not HAVE_NUMBA:
        raise ImportError("--backend numba but numba is not installed.")
    if backend not in ("numba", "numpy"):
        raise ValueError(f"backend {backend!r} not in (auto, numba, numpy).")
    return backend


def count_pairs(
    pos,
    weights,
    ds,
    nsbin,
    smax,
    monos,
    rows,
    nproc=1,
    backend="auto",
    row_block=64,
    jblock=16384,
    start_method="spawn",
):
    """Unordered-pair moments M[s bin, m] = sum w_i w_j mu^e1 mu'^e2 c^e3 with (e1, e2, e3) =
    monos[m], over the pairs (i in rows, j > i). backend "numba": nproc threads; "numpy": nproc
    processes over blocks of rows (same result; start_method of the process pool).

    The weights are alpha w^2 S^pp per random (prepare_arrays), so M is the unordered half of the
    pair moments N_e of Eq. B.16; symmetrise_pairs turns it into N. pos: (n, 3) in Mpc/h, observer
    at the origin; ds, nsbin, smax: the s binning; rows: the outer-loop indices of this task (all
    rows, or every n_tasks-th for one job-array task). row_block, jblock: numpy block sizes.
    Returns (M, sumw, sumws, npairs); sumw, sumws give the weighted mean s of each bin.
    """
    rows = np.asarray(rows, dtype=np.int64)
    monos = np.asarray(monos, dtype=np.int64).reshape(-1, 3)
    if _resolve_backend(backend) == "numba":
        assert numba is not None  # the numba backend is only chosen when HAVE_NUMBA
        # NUMBA_NUM_THREADS is created when numba loads, so the type checker cannot see it
        nthreads = max(1, min(int(nproc), numba.config.NUMBA_NUM_THREADS))  # pyright: ignore[reportAttributeAccessIssue, reportPrivateImportUsage]
        numba.set_num_threads(nthreads)
        M, sumw, sumws, npairs = _nb_count_pairs(
            np.ascontiguousarray(pos, dtype="f8"),
            np.ascontiguousarray(weights, dtype="f8"),
            rows,
            float(ds),
            int(nsbin),
            float(smax),
            np.ascontiguousarray(monos[:, 0]),
            np.ascontiguousarray(monos[:, 1]),
            np.ascontiguousarray(monos[:, 2]),
            int(monos[:, :2].max()),
            int(monos[:, 2].max()),
            4 * nthreads,  # 4 chunks per thread
        )
        return M, sumw, sumws, int(npairs)
    blocks = [rows[i : i + row_block] for i in range(0, len(rows), row_block)]
    M = np.zeros((nsbin, len(monos)))
    sumw, sumws, npairs = np.zeros(nsbin), np.zeros(nsbin), 0
    args = (pos, weights, ds, nsbin, smax, monos, jblock)
    with _pool(nproc, _pair_init, args, start_method) as pool:
        it = (
            map(_pair_rows, blocks)
            if pool is None
            else pool.imap_unordered(_pair_rows, blocks)
        )
        for m, sw, sws, npr in it:
            M += m
            sumw += sw
            sumws += sws
            npairs += npr
    return M, sumw, sumws, npairs


def symmetrise_pairs(M, sumw, sumws, monos) -> dict:
    """Ordered-pair moments from the unordered ones: the pair (j, i) has s -> -s, mu -> -mu',
    mu' -> -mu, c -> c, so N[e1, e2, e3] = M[e1, e2, e3] + (-1)^(e1+e2) M[e2, e1, e3].

    N is the pair moment of Eq. B.16 (the sum there runs over ordered pairs (m, m'), m at x and m'
    at x'). Returns {"N", "sumw" (ordered), "s_eff" (weighted mean s per bin, 0 if empty),
    "monomials"}, the input of compute_double.
    """
    monos = [tuple(int(x) for x in m) for m in np.asarray(monos).reshape(-1, 3)]
    column = {m: i for i, m in enumerate(monos)}
    swap = [column[(e2, e1, e3)] for e1, e2, e3 in monos]
    sign = np.array([(-1.0) ** (e1 + e2) for e1, e2, _ in monos])
    N = M + sign[None, :] * M[:, swap]
    sw = 2 * sumw
    with np.errstate(invalid="ignore", divide="ignore"):
        s_eff = np.where(sumw > 0, sumws / np.where(sumw > 0, sumw, 1), 0.0)
    return {
        "N": N,
        "sumw": sw,
        "s_eff": s_eff,
        "monomials": np.array(monos, dtype=np.int64),
    }


class _pool:
    """Context manager: a Pool of nproc workers, or None if nproc <= 1.

    "spawn" (default) starts the workers with one BLAS thread each; the calling script needs an
    `if __name__ == "__main__"` guard. "fork" needs no guard, but the workers inherit the parent's
    threads (Python >= 3.12 warns when numba threads exist).

    Why processes and spawn: the shell averages are many small numpy operations, so threads are
    GIL-bound (1.3x on 6 cores vs 2.3x with processes, 12x12 k bins). Spawn avoids forking a
    process that already runs numba threads, and keeps BLAS usable in the workers.
    """

    def __init__(self, nproc, initializer, initargs, start_method="spawn"):
        """nproc workers, each running initializer(*initargs) once at start."""
        if start_method not in ("spawn", "fork"):
            raise ValueError(f"start_method = {start_method!r}: use 'spawn' or 'fork'.")
        self.nproc, self.init, self.args = int(nproc), initializer, initargs
        self.start_method = start_method
        self.pool = None

    def __enter__(self):
        """Starts the Pool and returns it; with nproc <= 1 runs the initializer here and returns
        None (the caller then maps in this process)."""
        if self.nproc <= 1:
            self.init(*self.args)
            return None
        if self.start_method == "fork":
            self.pool = mp.get_context("fork").Pool(self.nproc, self.init, self.args)
            return self.pool
        keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        old = {k: os.environ.get(k) for k in keys}
        for k in keys:
            os.environ[k] = (
                "1"  # inherited by the spawned workers before they import numpy
            )
        try:
            self.pool = mp.get_context("spawn").Pool(self.nproc, self.init, self.args)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return self.pool

    def __exit__(self, *_):
        """Closes and joins the Pool, and clears the module state set by the initializers."""
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
        _SSTATE.clear()
        _PSTATE.clear()
        return False


# =================================================================================================
# 6. thecov interface
# =================================================================================================


class ShotNoiseTrispectrumCovariance(base.PowerSpectrumMultipolesCovariance):
    """Shot-noise trispectrum covariance C^T of one block, as a thecov covariance object.

    Same steps as covariance.RegularTrispectrumCovariance; the result adds to the other thecov
    covariances with "+". Implemented: block="pppp" with a momentum geometry
    (SurveyGeometry(velocity=True), randoms with NZ, WEIGHT_FKP, VAR_U).

    * Normalisation: divided by I22^2 = geometry.I("22")^2, as GaussianCovariance, and multiplied by
      pk_renorm^2, as RegularTrispectrumCovariance.
    * The pieces are kept in .components (arrays (nell, nell, nk, nk)): "single" and "double"
      (exact) or "double_pp" (plane-parallel, compute_covariance(double="plane-parallel")).
    """

    def __init__(self, geometry=None, block: str = "pppp"):
        """geometry: a SurveyGeometry (velocity=True for pppp) whose randoms define the windows
        and the pair counts; block: one of SUPPORTED_BLOCKS."""
        base.PowerSpectrumMultipolesCovariance.__init__(self, geometry=geometry)
        self.logger = logging.getLogger("ShotNoiseTrispectrumCovariance")
        if block not in SUPPORTED_BLOCKS:
            raise NotImplementedError(
                f"block {block!r}: implemented {SUPPORTED_BLOCKS}."
            )
        self.block = block
        self._ells = DEFAULT_ELLS
        self._pk_lin = None
        self._params = None
        self._pairs = None
        self._pair_meta = None
        self.components = {}

    # ---- inputs
    def set_kbins(self, kmin: float, kmax: float, dk: float, ells=DEFAULT_ELLS):  # type: ignore
        """Linear k bins as in the other thecov covariances, and the multipoles ells."""
        self._ells = tuple(int(ell) for ell in ells)
        base.PowerSpectrumMultipolesCovariance.set_kbins(self, kmin, kmax, dk)
        return self

    def set_linear_matter_pk(self, pk):
        """Linear matter P(k) at the effective redshift: a function of k (h/Mpc), a (k, P) table or
        a LinearPk."""
        if isinstance(pk, LinearPk):
            self._pk_lin = pk
        elif callable(pk):
            self._pk_lin = LinearPk.from_callable(pk)
        else:
            self._pk_lin = LinearPk(*pk)
        return self

    def set_params(
        self,
        fgrowth: float,
        calH: float,
        b1: float,
        b2="lazeyras",
        bG2="coevolution",
        qdamp: float | None = None,
    ):
        """Growth rate f, conformal Hubble rate calH = 100 E(z) / (1 + z) in km/s/(Mpc/h), and the
        bias of the PV tracers (b2: number, "lazeyras" or "local_lagrangian"; bG2: number or
        "coevolution", see bias_relations). qdamp: see Xi (default 10 kmax)."""
        p = {"f": fgrowth, "calH": calH, "b1v": b1, "b2v": b2, "bG2v": bG2}
        if qdamp is not None:
            p["qdamp"] = float(qdamp)
        self._params = resolve_params(p)
        return self

    def _geometry(self):
        """self.geometry checked to be a SurveyGeometry (velocity=True for pppp). Returning it
        lets the type checker know it is not None in the methods that use it."""
        from . import geometry as geometry_module

        if not isinstance(self.geometry, geometry_module.SurveyGeometry):
            raise NotImplementedError("Only SurveyGeometry is supported.")
        if self.block == "pppp" and not self.geometry.velocity:
            raise ValueError(
                "block pppp needs a momentum geometry: SurveyGeometry(velocity=True)."
            )
        return self.geometry

    def _randoms(self) -> dict:
        """The geometry randoms as normalize_randoms columns (NZ, WEIGHT_FKP, WEIGHT, VAR_U)."""
        return normalize_randoms(self._geometry()._randoms, "geometry randoms")

    def _windows(self) -> dict:
        """window_integrals of the geometry randoms; checks that I22 equals geometry.I("22"), the
        normalisation of the Gaussian term, so that the two terms are normalised alike."""
        win = window_integrals(self._randoms(), self._geometry().alpha)
        i22 = self._geometry().I("22")
        if not np.isclose(win["I22"], i22, rtol=1e-10):
            raise RuntimeError(
                f"I22 from the randoms {win['I22']} != geometry.I('22') {i22}."
            )
        return win

    def set_pair_counts(
        self,
        subsample: float = 1.0,
        seed: int = 42,
        ds: float = 0.25,
        smax: float | None = None,
        ell_max: int | None = None,
        nthreads: int | None = None,
        backend: str = "auto",
        start_method: str = "spawn",
    ):
        """Counts the pairs of (a subsample of) the geometry randoms in this process (see the
        command line for the settings). Cost ~ (subsample N)^2 / 2 pairs. numba: nthreads
        threads; numpy: nthreads worker processes started with start_method.

        These are the pair moments N_e of Eq. B.16 needed by the exact double coincidences.
        subsample: fraction of the randoms used (their weights are rescaled, prepare_arrays);
        seed: of the subsample; ds, smax: s bin width and maximum separation (Mpc/h; default
        all pairs). The binning error is ~ds^2: in a PV-like test ds = 0.25 biases the l = 0
        diagonal low by ~0.15% at k = 0.4 (0.5: ~0.6%). Do not cut smax: pairs beyond 400 Mpc/h
        still change the l = 2, 4 diagonals by tens of percent. ell_max: largest multipole the moments must serve (default max(ells)).
        """
        ell_max = max(self._ells) if ell_max is None else ell_max
        nthreads = _default_nproc() if nthreads is None else nthreads
        meta, pos, weights = prepare_arrays(
            self._randoms(), self._geometry().alpha, subsample, seed, ds, smax, ell_max
        )
        t0 = time.time()
        M, sumw, sumws, npairs = count_pairs(
            pos,
            weights,
            meta["ds"],
            meta["nsbin"],
            meta["smax"],
            meta["monomials"],
            np.arange(len(pos)),
            nproc=nthreads,
            backend=backend,
            start_method=start_method,
        )
        self.logger.info(f"{npairs} pairs in {time.time() - t0:.1f} s.")
        self._pairs = symmetrise_pairs(M, sumw, sumws, meta["monomials"])
        self._pair_meta = meta
        return self

    def load_pair_counts(self, out_dir: str):
        """Pair counts of the command line (prepare, paircount, merge in out_dir), checked against
        the randoms of the geometry."""
        meta = read_meta(out_dir)
        win = self._windows()
        if meta["n_randoms"] != len(self._randoms()["NZ"]) or not np.isclose(
            meta["alpha"], self._geometry().alpha, rtol=1e-12
        ):
            raise ValueError(
                f"{out_dir} was prepared from other randoms or another alpha."
            )
        for k, v in win.items():
            if k in meta and not np.isclose(meta[k], v, rtol=1e-8):
                raise ValueError(
                    f"{out_dir}: {k} = {meta[k]} but {v} from the geometry randoms."
                )
        with np.load(os.path.join(out_dir, "pairs.npz")) as f:
            if json.loads(str(f["meta"]))["windows_id"] != meta["id"]:
                raise ValueError(f"{out_dir}/pairs.npz comes from different windows.")
            self._pairs = {k: f[k] for k in ("N", "sumw", "s_eff", "monomials")}
        self._pair_meta = meta
        return self

    # ---- covariance
    def compute_covariance(
        self,
        ells=None,
        double: str = "exact",
        nproc: int | None = None,
        nmu: int = 16,
        nphi: int = 16,
        nseg: int = 10,
        start_method: str = "spawn",
    ):
        """C^T = single + double coincidences; double = "exact" (needs the pair counts) or
        "plane-parallel". nproc: worker processes of the shell averages (default: physical
        cores), started with start_method ("spawn": guard the calling script; "fork": no guard).

        single: compute_single (Eq. 3.40 over Table 8); double: compute_double (Eq. B.15 over
        Table 9) or compute_double_pp (Eq. 3.58). nmu, nphi, nseg: quadrature of the shell
        averages (_pair_grid). Stores the pieces in .components and pk_renorm^2 times their sum
        as the covariance of each (l1, l2) block.
        """
        if ells is not None:
            self._ells = tuple(int(ell) for ell in ells)
        self._mshape = (self.kbins, self.kbins)
        if self._pk_lin is None or self._params is None:
            raise ValueError("Call set_linear_matter_pk and set_params first.")
        if self.dk is None:
            raise ValueError("Call set_kbins first.")
        nproc = _default_nproc() if nproc is None else nproc
        win = self._windows()
        ells = self._ells
        # edges from kmid, the bins of the other thecov terms: base.kedges can have one bin fewer
        # than base.kmid from floating-point rounding in np.arange (e.g. kmax = 10 dk)
        # kedges, kmid = np.asarray(self.kedges, dtype="f8"), np.asarray(self.kmid, dtype="f8")
        kmid = np.asarray(self.kmid, dtype="f8")
        kedges = np.append(kmid - self.dk / 2, kmid[-1] + self.dk / 2)
        self.components = {
            "single": compute_single(
                win,
                self._params,
                self._pk_lin,
                kmid,
                ells,
                nmu=nmu,
                nphi=nphi,
                nseg=nseg,
                nproc=nproc,
                start_method=start_method,
            )["cov"]
        }
        if double == "exact":
            if self._pairs is None or self._pair_meta is None:
                raise ValueError(
                    "double='exact' needs set_pair_counts or load_pair_counts."
                )
            if max(ells) > self._pair_meta["ell_max"]:
                raise ValueError(
                    f"ells up to {max(ells)} but pairs counted for ell_max "
                    f"{self._pair_meta['ell_max']}."
                )
            self.components["double"] = compute_double(
                win, self._pairs, self._params, self._pk_lin, kedges, ells
            )["cov"]
        elif double == "plane-parallel":
            self.components["double_pp"] = compute_double_pp(
                win,
                self._params,
                self._pk_lin,
                kmid,
                ells,
                nmu=nmu,
                nphi=nphi,
                nseg=nseg,
                nproc=nproc,
                start_method=start_method,
            )["cov"]
        else:
            raise ValueError(f"double = {double!r}: use 'exact' or 'plane-parallel'.")
        # np.sum (not sum, which starts from the int 0): components always holds 'single'
        total = np.sum(list(self.components.values()), axis=0)
        for a, l1 in enumerate(ells):
            for b, l2 in enumerate(ells):
                if b >= a:
                    self.set_ell_cov(l1, l2, self.pk_renorm**2 * total[a, b])
        return self


# =================================================================================================
# 7. Stages and command line
# =================================================================================================


def _sha(*arrays) -> str:
    """sha256 of the shapes and float64 contents of arrays (part of the windows id)."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a, dtype="f8")
        h.update(str(a.shape).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def prepare_arrays(
    rnd: dict,
    alpha: float,
    subsample: float = 1.0,
    seed: int = 42,
    ds: float = 0.25,
    smax: float | None = None,
    ell_max: int = 4,
):
    """Window integrals from all randoms; pair-count positions and weights from a subsample.
    Returns (meta, positions, pair weights); meta without the "randoms" path and the id.

    Subsampling by a fraction `subsample` multiplies the density of the randoms by it, so the
    pair weights use alpha / subsample.

    The pair weight of each random is alpha w^2 WEIGHT S^pp, i.e. the factor
    [w^a w^d S^ad](x_m) of Eq. B.16 times the alpha of the sum-to-integral replacement, for a pp
    merged pair. smax defaults to the diagonal of the bounding box (all pairs); nsbin =
    ceil(smax / ds). meta also lists the counted moments (needed_monomials(ell_max)).
    """
    from .kernels import w12_weights

    win = window_integrals(rnd, alpha)
    n = len(rnd["POSITION"])
    if not 0 < subsample <= 1:
        raise ValueError("subsample must be in (0, 1].")
    if subsample < 1:
        sel = np.sort(
            np.random.default_rng(seed).choice(
                n, int(round(subsample * n)), replace=False
            )
        )
    else:
        sel = np.arange(n)
    pos = rnd["POSITION"][sel]
    # pair weight alpha w^2 WEIGHT VAR_U = W12^pp S^pp per random (Eq. B.16 for pp x pp)
    weights = w12_weights(
        alpha / subsample, rnd["WEIGHT_FKP"][sel], rnd["WEIGHT"][sel], rnd["VAR_U"][sel]
    )
    extent = pos.max(0) - pos.min(0)
    smax_eff = (
        float(np.sqrt(np.sum(extent**2))) * 1.0001 if smax is None else float(smax)
    )
    nsbin = int(math.ceil(smax_eff / ds))
    meta = {
        "alpha": float(alpha),
        "n_randoms": int(n),
        "subsample": float(subsample),
        "n_pairs_randoms": int(len(sel)),
        "seed": int(seed),
        "ds": float(ds),
        "smax": smax_eff,
        "nsbin": nsbin,
        "ell_max": int(ell_max),
        "monomials": [
            list(m) for m in needed_monomials(int(ell_max))
        ],  # counted moments
        **win,
    }
    return meta, pos, weights


def prepare(
    randoms_path: str,
    alpha: float,
    out_dir: str,
    subsample: float = 1.0,
    seed: int = 42,
    ds: float = 0.25,
    smax: float | None = None,
    ell_max: int = 4,
    overwrite=False,
) -> dict:
    """prepare_arrays for a file of randoms; writes <out>/windows.json and <out>/windows.npz."""
    meta, pos, weights = prepare_arrays(
        load_randoms(randoms_path), alpha, subsample, seed, ds, smax, ell_max
    )
    meta = {"randoms": os.path.abspath(randoms_path), **meta}
    win = {k: meta[k] for k in ("I22", "J34", "J34S", "J24S")}
    nsbin, nsel = meta["nsbin"], meta["n_pairs_randoms"]
    meta["id"] = hashlib.sha256(
        (json.dumps(meta, sort_keys=True) + _sha(pos, weights)).encode()
    ).hexdigest()
    path = os.path.join(out_dir, "windows.json")
    if os.path.exists(path) and not overwrite:
        with open(path) as fh:
            old = json.load(fh)
        if old.get("id") == meta["id"]:
            logger.info(f"{out_dir} already prepared with these inputs.")
            return old
        raise ValueError(
            f"{out_dir} holds different windows; use another directory or --overwrite."
        )
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "windows.npz"), POSITION=pos, PAIR_WEIGHT=weights)
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2)
    logger.info(
        f"Prepared {out_dir}: I22 = {win['I22']:.6g}, J34 = {win['J34']:.6g}, "
        f"J34S = {win['J34S']:.6g}, {nsel} randoms for the pairs, {nsbin} s bins, "
        f"{len(meta['monomials'])} moments."
    )
    return meta


def read_meta(out_dir: str) -> dict:
    """The windows.json written by prepare."""
    with open(os.path.join(out_dir, "windows.json")) as fh:
        return json.load(fh)


def paircount_task(
    out_dir: str, n_tasks: int, task_id: int, nproc: int = 1, backend: str = "auto"
) -> str:
    """One job-array task of the pair counts: rows i = task_id, task_id + n_tasks, ... of the
    unordered pairs (i, j > i), written to <out>/pairs/part_<task>_of_<n>.npz.

    Skips the task if its file exists from the same windows (resubmission is safe); raises if it
    exists from other windows. Returns the path of the part.
    """
    meta = read_meta(out_dir)
    part_dir = os.path.join(out_dir, "pairs")
    os.makedirs(part_dir, exist_ok=True)
    path = os.path.join(part_dir, f"part_{task_id:04d}_of_{n_tasks:04d}.npz")
    if os.path.exists(path):
        with np.load(path) as f:
            if json.loads(str(f["meta"])).get("windows_id") == meta["id"]:
                logger.info(f"{path} already done.")
                return path
        raise ValueError(f"{path} exists from different windows; remove it.")
    with np.load(os.path.join(out_dir, "windows.npz")) as f:
        pos, w = f["POSITION"], f["PAIR_WEIGHT"]
    rows = np.arange(task_id, len(pos), n_tasks)  # strided rows balance the j > i work
    t0 = time.time()
    backend = _resolve_backend(backend)
    M, sumw, sumws, npairs = count_pairs(
        pos,
        w,
        meta["ds"],
        meta["nsbin"],
        meta["smax"],
        meta["monomials"],
        rows,
        nproc=nproc,
        backend=backend,
    )
    dt = time.time() - t0
    logger.info(
        f"paircount task {task_id}/{n_tasks} ({backend}, nproc {nproc}): {npairs} pairs "
        f"in {dt:.1f} s ({npairs / max(dt, 1e-9) / 1e6:.2f} M pairs/s)."
    )
    pmeta = {
        "windows_id": meta["id"],
        "task_id": task_id,
        "n_tasks": n_tasks,
        "npairs": npairs,
        "backend": backend,
    }
    tmp = path + ".tmp.npz"
    np.savez(tmp, M=M, sumw=sumw, sumws=sumws, meta=json.dumps(pmeta))
    os.replace(tmp, path)
    return path


def merge_pairs(out_dir: str) -> str:
    """Sums the paircount parts and symmetrises them (symmetrise_pairs) into <out>/pairs.npz.

    Checks that all n_tasks parts are present and come from the windows of out_dir.
    """
    meta = read_meta(out_dir)
    paths = sorted(glob.glob(os.path.join(out_dir, "pairs", "part_*_of_*.npz")))
    if not paths:
        raise FileNotFoundError(f"No pair-count parts in {out_dir}/pairs.")
    M = sumw = sumws = None
    seen, n_tasks, npairs = set(), None, 0
    for p in paths:
        with np.load(p) as f:
            pm = json.loads(str(f["meta"]))
            if pm["windows_id"] != meta["id"]:
                raise ValueError(f"{p} comes from different windows.")
            if n_tasks is None:
                n_tasks = pm["n_tasks"]
            elif pm["n_tasks"] != n_tasks:
                raise ValueError("Parts from job arrays with different n_tasks.")
            seen.add(pm["task_id"])
            npairs += pm["npairs"]
            M = f["M"] if M is None else M + f["M"]
            sumw = f["sumw"] if sumw is None else sumw + f["sumw"]
            sumws = f["sumws"] if sumws is None else sumws + f["sumws"]
    assert n_tasks is not None  # paths is not empty, so the loop set it
    missing = sorted(set(range(n_tasks)) - seen)
    if missing:
        raise ValueError(f"Missing paircount tasks: {missing}.")
    out = symmetrise_pairs(M, sumw, sumws, meta["monomials"])
    path = os.path.join(out_dir, "pairs.npz")
    np.savez(
        path,
        **out,
        meta=json.dumps({"windows_id": meta["id"], "npairs_unordered": npairs}),
    )
    logger.info(f"Merged {len(paths)} parts ({npairs} unordered pairs) into {path}.")
    return path


def kbins(kmin, kmax, dk):
    """Edges and centres as base.FourierBinned: kedges = arange(kmin, kmax + dk/2, dk).

    Used by the command line; the centres are derived from the edges, so the two always agree.
    (ShotNoiseTrispectrumCovariance instead takes the bins of base, see compute_covariance.)
    """
    kedges = np.arange(kmin, kmax + dk / 2, dk)
    return kedges, 0.5 * (kedges[1:] + kedges[:-1])


def compute_component(
    out_dir: str,
    component: str,
    params_path: str,
    pk_path: str,
    kmin,
    kmax,
    dk,
    ells=DEFAULT_ELLS,
    nproc=1,
    i22=None,
    nmu=16,
    nphi=16,
    nseg=10,
) -> str:
    """One job-array task of the covariance: component "single" (compute_single), "double"
    (compute_double, needs pairs.npz) or "double_pp" (compute_double_pp).

    params_path: JSON of load_params; pk_path: table of load_pk; kmin, kmax, dk: k bins (kbins).
    Writes <out>/component_<name>.npz (cov (nell, nell, nk, nk), the sub-terms and the settings in
    meta) and returns its path.
    """
    meta = read_meta(out_dir)
    params = load_params(params_path)
    pk = load_pk(pk_path)
    kedges, kmid = kbins(kmin, kmax, dk)
    if component == "single":
        res = compute_single(
            meta,
            params,
            pk,
            kmid,
            ells,
            nmu=nmu,
            nphi=nphi,
            nseg=nseg,
            nproc=nproc,
            i22=i22,
        )
    elif component == "double":
        if max(ells) > meta["ell_max"]:
            raise ValueError(
                f"ells up to {max(ells)} but prepared with --ell-max {meta['ell_max']}."
            )
        with np.load(os.path.join(out_dir, "pairs.npz")) as f:
            if json.loads(str(f["meta"]))["windows_id"] != meta["id"]:
                raise ValueError("pairs.npz comes from different windows.")
            pairs = {k: f[k] for k in ("N", "sumw", "s_eff", "monomials")}
        res = compute_double(meta, pairs, params, pk, kedges, ells, i22=i22)
    elif component == "double_pp":
        res = compute_double_pp(
            meta,
            params,
            pk,
            kmid,
            ells,
            nmu=nmu,
            nphi=nphi,
            nseg=nseg,
            nproc=nproc,
            i22=i22,
        )
    else:
        raise ValueError(f"component {component!r} not in {ALL_COMPONENTS}.")
    if res["max_rel_imag"] > 1e-8:
        logger.warning(
            f"{component}: relative imaginary part {res['max_rel_imag']:.2e}."
        )
    cmeta = {
        "component": component,
        "windows_id": meta["id"],
        "params": params,
        "pk": os.path.abspath(pk_path),
        "kmin": kmin,
        "kmax": kmax,
        "dk": dk,
        "ells": list(ells),
        "i22": meta["I22"] if i22 is None else i22,
        "max_rel_imag": res["max_rel_imag"],
    }
    if component in ("single", "double_pp"):
        cmeta.update(nmu=nmu, nphi=nphi, nseg=nseg)
    else:
        cmeta["qdamp"] = res["qdamp"]
    path = os.path.join(out_dir, f"component_{component}.npz")
    # Any: otherwise the type checker matches **arrays against savez's allow_pickle: bool
    arrays: dict[str, Any] = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    np.savez(path, kmid=kmid, kedges=kedges, **arrays, meta=json.dumps(cmeta))
    logger.info(f"Wrote {path}.")
    return path


def to_matrix(cov4):
    """(nell, nell, nk, nk) -> (nell nk, nell nk), l-major."""
    nell, _, nk, _ = cov4.shape
    return cov4.transpose(0, 2, 1, 3).reshape(nell * nk, nell * nk)


def combine(out_dir: str, double: str = "exact") -> str:
    """Sum of the components; double = "exact" (default) or "plane-parallel" (double_pp).

    Checks that the components share the windows, parameters, P(k), multipoles, normalisation and
    k bins. Writes <out>/cov_T_pppp.npz (or cov_T_pppp_planeparallel.npz) with cov (the l-major
    matrix, to_matrix), cov4 (nell, nell, nk, nk), kmid and ells; returns the path.
    """
    if double == "exact":
        components, name = COMPONENTS, "cov_T_pppp.npz"
    elif double == "plane-parallel":
        components, name = ("single", "double_pp"), "cov_T_pppp_planeparallel.npz"
    else:
        raise ValueError(f"double = {double!r}: use 'exact' or 'plane-parallel'.")
    total, metas, kmid = None, {}, None
    for comp in components:
        with np.load(os.path.join(out_dir, f"component_{comp}.npz")) as f:
            m = json.loads(str(f["meta"]))
            metas[comp] = m
            kmid = f["kmid"] if kmid is None else kmid
            if not np.allclose(kmid, f["kmid"]):
                raise ValueError("Components with different k bins.")
            total = f["cov"] if total is None else total + f["cov"]
    assert total is not None and kmid is not None  # components is not empty
    keys = ("windows_id", "params", "pk", "ells", "i22")
    first = metas[components[0]]
    for comp, m in metas.items():
        diff = [k for k in keys if m[k] != first[k]]
        if diff:
            raise ValueError(f"Component {comp} differs in {diff}.")
    path = os.path.join(out_dir, name)
    np.savez(
        path,
        cov=to_matrix(total),
        cov4=total,
        kmid=kmid,
        ells=np.array(first["ells"]),
        meta=json.dumps({"components": metas, "double": double}),
    )
    logger.info(f"Wrote {path}.")
    return path


def _task_id(arg):
    """The --task-id argument, else $SLURM_ARRAY_TASK_ID, else None (run all tasks)."""
    if arg is not None:
        return arg
    if "SLURM_ARRAY_TASK_ID" in os.environ:
        return int(os.environ["SLURM_ARRAY_TASK_ID"])
    return None


def _default_nproc():
    """Physical cores this process may run on. SLURM_CPUS_PER_TASK and the affinity mask count
    hardware threads (2 per core on Perlmutter); hyperthreads do not help these kernels."""
    # return int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    try:
        cpus = os.sched_getaffinity(0)
    except AttributeError:  # not Linux
        return os.cpu_count() or 1
    cores = set()
    for cpu in cpus:
        try:
            with open(
                f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ) as fh:
                cores.add(
                    fh.read().strip()
                )  # the same string for both threads of a core
        except OSError:
            cores.add(str(cpu))
    return max(1, len(cores))


def main(argv=None):
    """Command line: python -m thecov.shotnoise_trispectrum {prepare, list, paircount, merge,
    compute, combine} (see the module docstring)."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--randoms", required=True)
    p.add_argument(
        "--alpha", type=float, required=True, help="N_data / N_randoms of the PV sample"
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--subsample", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--ds",
        type=float,
        default=0.25,
        help="s bin width (Mpc/h); 0.25 biases C^T low by ~0.15%% at k = 0.4 (0.5: ~0.6%%)",
    )
    p.add_argument("--smax", type=float, default=None, help="default: all pairs")
    p.add_argument("--ell-max", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("list")
    p.add_argument("--n-tasks", type=int, required=True)

    p = sub.add_parser("paircount")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-tasks", type=int, required=True)
    p.add_argument(
        "--task-id", type=int, default=None, help="default $SLURM_ARRAY_TASK_ID or all"
    )
    p.add_argument(
        "--nproc",
        type=int,
        default=None,
        help="threads (numba) or processes (numpy); default: physical cores available",
    )
    p.add_argument(
        "--backend",
        choices=("auto", "numba", "numpy"),
        default="auto",
        help="auto: numba if installed",
    )

    p = sub.add_parser("merge")
    p.add_argument("--out-dir", required=True)

    p = sub.add_parser("compute")
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--component",
        choices=ALL_COMPONENTS,
        default=None,
        help="default: COMPONENTS[$SLURM_ARRAY_TASK_ID] (single, double); double_pp, "
        "the plane-parallel comparison, only on request",
    )
    p.add_argument("--task-id", type=int, default=None)
    p.add_argument("--params", required=True)
    p.add_argument("--pk", required=True)
    p.add_argument("--kmin", type=float, required=True)
    p.add_argument("--kmax", type=float, required=True)
    p.add_argument("--dk", type=float, required=True)
    p.add_argument("--ells", type=int, nargs="+", default=list(DEFAULT_ELLS))
    p.add_argument(
        "--i22", type=float, default=None, help="override I22^pp (normalisation)"
    )
    p.add_argument(
        "--nmu",
        type=int,
        default=16,
        help="single, double_pp: Gauss-Legendre nodes in mu1",
    )
    p.add_argument(
        "--nphi",
        type=int,
        default=16,
        help="single, double_pp: nodes in the azimuth of khat2 about khat1",
    )
    p.add_argument(
        "--nseg",
        type=int,
        default=10,
        help="single, double_pp: segments (8 nodes each) "
        "in |k1 -+ k2|, halving towards the minimum",
    )
    p.add_argument("--nproc", type=int, default=None)

    p = sub.add_parser("combine")
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--double",
        choices=("exact", "plane-parallel"),
        default="exact",
        help="double coincidences: exact (default) or plane-parallel (double_pp)",
    )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    if args.cmd == "prepare":
        prepare(
            args.randoms,
            args.alpha,
            args.out_dir,
            args.subsample,
            args.seed,
            args.ds,
            args.smax,
            args.ell_max,
            args.overwrite,
        )
    elif args.cmd == "list":
        print(f"paircount: {args.n_tasks} tasks (--array=0-{args.n_tasks - 1})")
        for i, c in enumerate(COMPONENTS):
            print(f"compute task {i}: {c}")
        print(
            "on request: compute --component double_pp (plane-parallel comparison, no pairs)"
        )
    elif args.cmd == "paircount":
        nproc = args.nproc or _default_nproc()
        tid = _task_id(args.task_id)
        for t in range(args.n_tasks) if tid is None else [tid]:
            paircount_task(args.out_dir, args.n_tasks, t, nproc, args.backend)
    elif args.cmd == "merge":
        merge_pairs(args.out_dir)
    elif args.cmd == "compute":
        comp = args.component
        if comp is None:
            tid = _task_id(args.task_id)
            comps = COMPONENTS if tid is None else [COMPONENTS[tid]]
        else:
            comps = [comp]
        for c in comps:
            compute_component(
                args.out_dir,
                c,
                args.params,
                args.pk,
                args.kmin,
                args.kmax,
                args.dk,
                args.ells,
                args.nproc or _default_nproc(),
                args.i22,
                args.nmu,
                args.nphi,
                args.nseg,
            )
    elif args.cmd == "combine":
        combine(args.out_dir, args.double)


if __name__ == "__main__":
    main()
