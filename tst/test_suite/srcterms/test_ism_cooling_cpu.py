"""
Single-zone test of the ISM cooling source term (CPU).
A uniform, static medium at T0 = 1e9 K cools without heating. Above 10^8.15 K
ISMCoolFn() is the power law Lambda(T) = C T^a with C = 10^-26.065, a = 0.45, so the
energy equation 1.5 n k_B dT/dt = -n_d^2 C T^a has the analytic solution
    T(t)^(1-a) = T0^(1-a) - (1-a) n_d^2 C t/(1.5 n k_B),
where n_d = n_H = X_H rho/m_H for cool_density_norm = nH (the default, consistent with
the n_H^2-normalised Schure et al. 2009 cooling curve) and n_d = n = rho/(mu m_u) for
the legacy cool_density_norm = n.
"""

# Modules
import logging
import numpy as np
import test_suite.testutils as testutils
import athena_read

# cgs constants, as in src/units/units.hpp
_amu = 1.660538921e-24
_mh = 1.6735575e-24
_kb = 1.3806488e-16
_kpc = 3.0856775809623245e+21
_myr = 3.15576e+13
# parameters of inputs/ism_cooling.athinput
_mu = 0.6
_xh = 0.7
_gamma = 5.0/3.0
_input = "inputs/ism_cooling.athinput"


def analytic_temperature(t_myr, rho_cgs, t0, nd):
    """Temperature [K] at times t_myr [Myr] for the power-law branch of ISMCoolFn()"""
    c, a = 10.0**(-26.065), 0.45
    n = rho_cgs/(_mu*_amu)
    x = t0**(1.0 - a) - (1.0 - a)*nd**2*c*(t_myr*_myr)/(1.5*n*_kb)
    return x**(1.0/(1.0 - a))


def run_and_compare(norm, tlim):
    """Run the single-zone test to tlim [Myr]; return T_end/T0 and max rel. error"""
    name = "ism_cooling_" + norm
    testutils.run(_input, [f"job/basename={name}", f"time/tlim={tlim}",
                           f"hydro_srcterms/cool_density_norm={norm}"])
    data = athena_read.hst(f"{name}.hydro.hst")
    t, mass, etot = data["time"], data["mass"], data["tot-E"]
    # temperature from volume-integrated internal energy and mass (no kinetic energy)
    temp_unit = _mu*_amu*(_kpc/_myr)**2/_kb
    temp = temp_unit*(_gamma - 1.0)*etot/mass
    rho_cgs = (mass[0]/100.0)*_amu      # box volume 100 kpc^3, density unit m_u/cm^3
    nd = _xh*rho_cgs/_mh if norm == "nH" else rho_cgs/(_mu*_amu)
    tref = analytic_temperature(t, rho_cgs, temp[0], nd)
    # the analytic solution is valid only on the power-law branch T > 10^8.15 K
    assert np.min(tref) > 10.0**8.15, "test left the power-law regime of ISMCoolFn"
    err = np.max(np.abs(temp/tref - 1.0))
    logging.info(f"ISM cooling ({norm}): T {temp[0]:.4e} -> {temp[-1]:.4e} K, "
                 f"max rel. error vs analytic = {err:.3e}")
    return temp[-1]/temp[0], err


def test_run():
    """n_H^2 Lambda (default) and legacy n^2 Lambda both match their analytic solution"""
    try:
        # legacy n^2 Lambda cools ~5.7x faster: stop it earlier, still above 10^8.15 K
        drop_nh, err_nh = run_and_compare("nH", 100.0)
        drop_n, err_n = run_and_compare("n", 15.0)
        assert err_nh < 1.0e-3, f"nH normalisation: rel. error {err_nh:.3e} too large"
        assert err_n < 1.0e-3, f"n normalisation: rel. error {err_n:.3e} too large"
        # cooling must be appreciable for the test to be meaningful
        assert drop_nh < 0.8 and drop_n < 0.8
    finally:
        testutils.cleanup()
