"""
Single-zone test of the ISM cooling source term (CPU).
A uniform, static medium at T0 = 1e9 K cools without heating. Above 10^8.15 K
ISMCoolFn() is the power law Lambda(T) = C T^a with C = 10^-26.065, a = 0.45, so the
energy equation 1.5 n k_B dT/dt = -n_d^2 C T^a has the analytic solution
    T(t)^(1-a) = T0^(1-a) - (1-a) n_d^2 C t/(1.5 n k_B),
where n_d = n_H = X_H rho/m_H for cool_density_norm = nH (the default, consistent with
the n_H^2-normalised Schure et al. 2009 cooling curve) and n_d = n = rho/(mu m_u) for
the legacy cool_density_norm = n.

The same problem at 10x the density checks the operator-split, sub-cycled cooling
(cooling_subcycle = true) for first-order convergence in cool_cfl, with and without the
tabulated Lambda(T). A last test starts at T0 = 1e6 K with heating hrate: the gas runs
away through the 10^5 K peak within one hydro step and must settle on the equilibrium
n_H Lambda(T_eq) = hrate (on the Koyama & Inutsuka branch of ISMCoolFn()).
"""

# Modules
import logging
import math
import os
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


def run_temperature(name, args):
    """Run inputs/ism_cooling.athinput; return times [Myr], T [K] and rho [g/cm^3]"""
    hst = f"{name}.hydro.hst"
    if os.path.exists(hst):
        os.remove(hst)           # athena appends to an existing history file
    testutils.run(_input, [f"job/basename={name}"] + args)
    data = athena_read.hst(hst)
    t, mass, etot = data["time"], data["mass"], data["tot-E"]
    # temperature from volume-integrated internal energy and mass (no kinetic energy)
    temp_unit = _mu*_amu*(_kpc/_myr)**2/_kb
    temp = temp_unit*(_gamma - 1.0)*etot/mass
    rho_cgs = (mass[0]/100.0)*_amu      # box volume 100 kpc^3, density unit m_u/cm^3
    return t, temp, rho_cgs


def run_and_compare(name, norm, tlim, args=None):
    """Run the power-law test to tlim [Myr]; return T_end/T0 and max rel. error"""
    args = [] if args is None else args
    t, temp, rho_cgs = run_temperature(
        name, [f"time/tlim={tlim}", f"hydro_srcterms/cool_density_norm={norm}"] + args)
    nd = _xh*rho_cgs/_mh if norm == "nH" else rho_cgs/(_mu*_amu)
    tref = analytic_temperature(t, rho_cgs, temp[0], nd)
    # the analytic solution is valid only on the power-law branch T > 10^8.15 K
    assert np.min(tref) > 10.0**8.15, "test left the power-law regime of ISMCoolFn"
    err = np.max(np.abs(temp/tref - 1.0))
    logging.info(f"ISM cooling ({name}): T {temp[0]:.4e} -> {temp[-1]:.4e} K, "
                 f"max rel. error vs analytic = {err:.3e}")
    return temp[-1]/temp[0], err


def test_run():
    """n_H^2 Lambda (default) and legacy n^2 Lambda both match their analytic solution"""
    try:
        # legacy n^2 Lambda cools ~5.7x faster: stop it earlier, still above 10^8.15 K
        drop_nh, err_nh = run_and_compare("ism_cooling_nH", "nH", 100.0)
        drop_n, err_n = run_and_compare("ism_cooling_n", "n", 15.0)
        assert err_nh < 1.0e-3, f"nH normalisation: rel. error {err_nh:.3e} too large"
        assert err_n < 1.0e-3, f"n normalisation: rel. error {err_n:.3e} too large"
        # cooling must be appreciable for the test to be meaningful
        assert drop_nh < 0.8 and drop_n < 0.8
    finally:
        testutils.cleanup()


# 10x density (n_H = 10 cm^-3) at T0 = 1e9 K: t_cool ~ 16 Myr >> hydro dt ~ 0.8 Myr
_dense = ["problem/dl=14.397713888763641", "problem/dr=14.397713888763641",
          "problem/pl=208.68118436786013", "problem/pr=208.68118436786013",
          "output1/dt=0.1", "hydro_srcterms/cooling_subcycle=true"]


def test_subcycle_convergence():
    """Sub-cycled cooling converges at first order in cool_cfl (~5-18 sub-steps/cycle)"""
    try:
        errs = {}
        for cfl in [0.01, 0.005]:
            _, errs[cfl] = run_and_compare(
                f"ism_cooling_sub{cfl}", "nH", 10.0,
                _dense + [f"hydro_srcterms/cool_cfl={cfl}",
                          "hydro_srcterms/cool_table=false"])
        # tabulated Lambda(T) (default with sub-cycling) gives the same accuracy
        _, err_tab = run_and_compare(
            "ism_cooling_subtab", "nH", 10.0,
            _dense + ["hydro_srcterms/cool_cfl=0.005", "hydro_srcterms/cool_table=true"])
        ratio = errs[0.005]/errs[0.01]
        logging.info(f"ISM cooling sub-cycled: err(cfl=0.01) = {errs[0.01]:.3e}, "
                     f"err(cfl=0.005) = {errs[0.005]:.3e}, ratio = {ratio:.3f}, "
                     f"err(table) = {err_tab:.3e}")
        assert errs[0.005] < 1.5e-3, f"sub-cycled error {errs[0.005]:.3e} too large"
        assert 0.4 < ratio < 0.6, f"sub-cycled cooling not first order: ratio {ratio}"
        assert err_tab < 1.5e-3, f"tabulated Lambda error {err_tab:.3e} too large"
    finally:
        testutils.cleanup()


def equilibrium_temperature(nh, hrate):
    """T_eq [K] of n_H Lambda(T) = hrate on the Koyama & Inutsuka branch (T < 10^4.2)"""
    def lam(t):
        return (2.0e-19*math.exp(-1.184e5/(t + 1.0e3))
                + 2.8e-28*math.sqrt(t)*math.exp(-92.0/t))
    lo, hi = 1.0e3, 10.0**4.2
    for _ in range(200):
        mid = 0.5*(lo + hi)
        if nh*lam(mid) < hrate:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


def test_subcycle_equilibrium():
    """Runaway cooling from 1e6 K settles on the heating/cooling equilibrium"""
    try:
        hrate = 2.0e-26
        p0 = 20.868118436786013*1.0e-3           # n_H = 1 cm^-3, T0 = 1e6 K
        t, temp, rho_cgs = run_temperature(
            "ism_cooling_subeq",
            [f"problem/pl={p0!r}", f"problem/pr={p0!r}", "time/tlim=20.0",
             "output1/dt=0.05", f"hydro_srcterms/hrate={hrate}",
             "hydro_srcterms/cooling_subcycle=true"])
        teq = equilibrium_temperature(_xh*rho_cgs/_mh, hrate)
        late = temp[t > 5.0]
        logging.info(f"ISM cooling sub-cycled equilibrium: T_eq = {teq:.2f} K, "
                     f"T_end = {temp[-1]:.2f} K, T(t>5 Myr) in "
                     f"[{late.min():.2f}, {late.max():.2f}] K, {len(t) - 1} cycles")
        assert abs(temp[-1]/teq - 1.0) < 3.0e-3, "did not settle on T_eq"
        # the equilibrium cut may overshoot slightly, but must not oscillate or run away
        assert late.min() > 0.97*teq and late.max() < 1.1*teq
    finally:
        testutils.cleanup()
