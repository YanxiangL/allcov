import thecov.geometry
import thecov.covariance
import thecov.shotnoise_trispectrum

# Libraries to handle basic cosmology and catalog manipulations
from mpytools import Catalog
import mockfactory.utils
import cosmoprimo
import numpy as np

from scipy.interpolate import interp1d
from pypower import PowerSpectrumMultipoles



# Everything runs inside main(): the shot-noise trispectrum below computes its shell averages in
# worker processes started with "spawn", which re-import this script. Code at module level would
# then be re-run by every worker (reading the randoms, building the geometry).
def main():
    # Define fiducial cosmology used in calculations
    cosmo = cosmoprimo.fiducial.DESI()

    # Load random catalog
    randoms = Catalog.read("/pscratch/sd/l/lgong/pv_cov/Updated_Combined_AbacusSummit_clustering_randoms200.fits")
    # Any catalog filtering/manipulations should go here

    # The characteristic amplitude of the power spectrum
    P0_characteristic = 5e8
    # Fractional distance uncertainty of the Fundamental Plane / Tully-Fisher relations
    sigma_dist = 0.27
    # Nonlinear velocity dispersion in km/s
    sigma_v_nl = 300.0
    # Hubble constant in km/s/(Mpc/h), so that H0 * D is in km/s for D in Mpc/h
    H0 = 100.0
    # Whether RA and Dec are in degrees.
    degree = True
    # The Nyquist wavelength of the window FFTs should be at least as large as the largest k-bin used in covariance calculations.
    kmax_window = 0.08
    # Multiply the box size inferred from the catalog by this factor to get the box size used in window FFTs.
    # Larger boxpad yields smaller k-fundamental.
    boxpad = 2.0
    # The ratio of the number of galaxies to the number of randoms. Should be used in covariance calculations to properly account
    # for shot noise.
    alpha = 0.005
    # Maixmum number of samples used in the Monte Carlo integration of the trispectrum covariance. Should be set to a large number for
    # accurate results, but can be reduced for faster tests.
    kmodes_sampled = 5000

    # Comoving distance in Mpc/h
    distance = cosmo.comoving_radial_distance(randoms["Z"])

    # Directly compute the measured velocity uncertainty from random catalogs
    #alpha_velocity = np.load("/pscratch/sd/l/lgong/pv_cov/conversion_factor_alpha_from_logdist_to_velocity_abacus_random200.npy")
    # Velocity variance <u^2(x)> in (km/s)^2: measurement uncertainty plus nonlinear velocity dispersion
    #randoms["VAR_U"] = (randoms["LOGDIST_ERR"]/alpha_velocity)**2 + sigma_v_nl**2
    randoms["VAR_U"] = (sigma_dist * H0 * distance)**2 + sigma_v_nl**2

    # Convert sky coordinates to cartesian using fiducial cosmology
    randoms["POSITION"] = mockfactory.utils.sky_to_cartesian(
        cosmo.comoving_radial_distance(randoms["Z"]),
        randoms["RA"],
        randoms["DEC"],
        degree=degree,
    )


    # Create geometry object to be used in covariance calculation
    geometry = thecov.geometry.SurveyGeometry(
        randoms,
        kmax_window=kmax_window,  # Nyquist wavelength of window FFTs
        boxpad=boxpad,  # multiplies the box size inferred from catalog
        alpha=alpha,  # N_galaxies / N_randoms
        velocity=True,
        kmodes_sampled=kmodes_sampled,  # max N samples used in integration
        #resume_file="/pscratch/sd/l/lgong/pv_cov/resume_BGS_pv_DESIY1_P0_P2_P4_Gaussian_w_SN.pkl"
    )

    """
    geometry = thecov.geometry.BoxGeometry(
        volume = 3.56e7,
        nbar = 0.0027597553081437727
    )
    """
    dk = 0.009
    kmin = 1 * dk
    kmax = 44 * dk 


    # kmin, kmax, dk = 0.0, 0.5, 0.005

    gaussian = thecov.covariance.GaussianCovariance(geometry)
    gaussian.set_kbins(kmin, kmax, dk)

    """
    powerspectra = np.load('/pscratch/sd/l/lgong/pv_cov/pk_model_output.npz')
    k_mom = powerspectra['k_mom']
    pk_mom = powerspectra['pk_mom']

    # DESI DR1 mock average peculiar velocity power spectrum
    kmode = k_mom[:1000]
    P0 = pk_mom[:1000]
    P2 = pk_mom[1000:2000]
    P4 = pk_mom[2000:3000]
    """

    # Yan's analytically predicted DESI DR1 peculiar velocity power spectrum
    pv = np.load('/pscratch/sd/l/lgong/pv_cov/Pkmulti_mom.npy')
    length = 1000
    P0 = pv[1, :length]
    P2 = pv[1, length:2*length]
    P4 = pv[1, 2*length:]

    kmode = pv[0]
    kmode = kmode[:length]


    '''
    # DESI real data galaxy clustering power spectrum
    pk = PowerSpectrumMultipoles.load('/global/cfs/cdirs/desi/survey/catalogs/Y1/LSS/iron/LSScats/v1.5/unblinded/desipipe/baseline_2pt/pk/pkpoles_LRG_NGC_z0.4-0.6.npy')
    kmode = pk.k

    # Extract your multipoles (automatically normalized, real-valued, and shot-noise corrected!)
    P0 = pk(ell=0)
    P2 = pk(ell=2)
    P4 = pk(ell=4)

    # You can even extract complex cross-poles or format it beautifully
    print(f"Available multipoles: {pk.ells}")
    print(f"Shot noise applied: {pk.shotnoise}")
    '''

    P0 = interp1d(kmode, P0, kind="cubic", bounds_error=False, fill_value="extrapolate")(gaussian.kmid)
    P2 = interp1d(kmode, P2, kind="cubic", bounds_error=False, fill_value="extrapolate")(gaussian.kmid)
    P4 = interp1d(kmode, P4, kind="cubic", bounds_error=False, fill_value="extrapolate")(gaussian.kmid)

    # Load input power spectra (P0, P2, P4) for the Gaussian covariance

    gaussian.set_galaxy_pk_multipole(P0, 0)
    gaussian.set_galaxy_pk_multipole(P2, 2)
    gaussian.set_galaxy_pk_multipole(P4, 4)

    gaussian.compute_covariance()

    # raise ValueError(
    #     "This is not a test. Just a script to check that the code runs without errors. Should be deleted or converted to a real test."
    # )
    """
    # Galaxy bias b1 and effective redshift zeff
    b1, zeff = 2.0, 0.5

    t0 = thecov.covariance.RegularTrispectrumCovariance(geometry)
    t0.set_kbins(kmin, kmax, dk)

    plin = cosmo.get_fourier()

    t0.set_linear_matter_pk(np.vectorize(lambda k: plin.pk_kz(k, zeff)))

    # Other bias parameters will be automatically determined
    # assuming local lagrangian approximation if not given
    t0.set_params(fgrowth=cosmo.growth_rate(zeff), b1=b1)
    t0.compute_covariance()

    # Creating a new geometry object with finer grid for SSC calcs.
    # Larger boxpad yields smaller k-fundamental.
    geometry_ssc = thecov.geometry.SurveyGeometry(
        randoms, kmax_window=0.1, boxpad=2.0, alpha=0.1
    )
    ssc = thecov.covariance.SuperSampleCovariance(geometry_ssc)
    ssc.set_kbins(kmin, kmax, dk)
    ssc.set_linear_matter_pk(np.vectorize(lambda k: plin.pk_kz(k, zeff)))
    ssc.set_params(fgrowth=cosmo.growth_rate(zeff), b1=b1)
    ssc.compute_covariance()

    covariance = gaussian + t0 + ssc
    """

    covariance = gaussian

    np.save('/pscratch/sd/l/lgong/pv_cov/BGS_DESIY1_P0_P2_P4_Gaussian_analytic_cov_w_shotshoise_mock_like_kmax_win0.08_kmin0.009_dk0.009_sigmadist0.27.npy', covariance.cov)

    # ---- Shot-noise trispectrum (SN-NG) of the momentum auto block, C^T_pppp
    # (single + double coincidences, thecov/shotnoise_trispectrum.py).
    # Effective redshift and linear bias of the PV sample: CHECK, use the values of Pkmulti_mom.npy.
    zeff_pv = 0.07
    b1_pv = 1.0
    # Randoms used for the pair counts of the double coincidences: a random subsample of the
    # geometry randoms (the window integrals use all of them). ~1e5 gives ~1-2% noise on the
    # high-k diagonal of the double term, ~1e6 ~0.5%. Cost ~ N^2 / 2 pairs.
    n_randoms_pairs = 1e6

    plin = cosmo.get_fourier()
    sn = thecov.shotnoise_trispectrum.ShotNoiseTrispectrumCovariance(geometry, block="pppp")
    sn.set_kbins(kmin, kmax, dk)
    # tabulated on 1e-5 < k < 50 h/Mpc; beyond cosmoprimo's table (P = 0) power-law extrapolated
    sn.set_linear_matter_pk(np.vectorize(lambda k: plin.pk_kz(k, zeff_pv)))
    sn.set_params(
        fgrowth=cosmo.growth_rate(zeff_pv),
        calH=100.0 * cosmo.efunc(zeff_pv) / (1.0 + zeff_pv),  # conformal Hubble rate, km/s/(Mpc/h)
        b1=b1_pv,  # b2, bG2 from the Lazeyras and coevolution relations
    )
    # numba threads and worker processes default to the physical cores of this job
    # pair moments for the exact double coincidences (wide-angle, each object's line of sight);
    # alternatively count them with the command line job array and use sn.load_pair_counts(dir)
    sn.set_pair_counts(subsample=min(1.0, n_randoms_pairs / distance.size))
    sn.compute_covariance()  # double="plane-parallel" for the Wadekar & Scoccimarro approximation

    np.savez(
        '/pscratch/sd/l/lgong/pv_cov/BGS_DESIY1_P0_P2_P4_SN_trispectrum_pppp_components_kmax_win0.08_kmin0.009_dk0.009_sigmadist0.27.npz',
        k=sn.kmid, ells=np.array(sn._ells), **sn.components,
    )
    # same (ell, k) layout and pk_renorm convention as the Gaussian term, so they add directly
    covariance = gaussian + sn
    np.save('/pscratch/sd/l/lgong/pv_cov/BGS_DESIY1_P0_P2_P4_Gaussian_SN_trispectrum_analytic_cov_w_shotshoise_mock_like_kmax_win0.08_kmin0.009_dk0.009_sigmadist0.27.npy', covariance.cov)


# The shell averages run in worker processes started with "spawn", which re-import this script:
# everything must run inside main().
if __name__ == "__main__":
    main()
