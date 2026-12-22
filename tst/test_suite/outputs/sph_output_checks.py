"""
Checks of the spherical-geometry output types and derived variables, shared by
test_sph_outputs_cpu.py and test_sph_outputs_mpicpu.py in the same way as
output_checks.py: each of those files defines a module-scoped fixture 'launch' (the
command prefix that starts AthenaK) and imports the fixtures and tests below.

One short run of a large-amplitude oblique MHD wave in 3D (inputs/outputs_sph.athinput),
on a mesh centered on the origin, writes
  - bin dumps of mhd_w_bcc and of the derived variables mhd_angmom, mhd_cart_to_sph
  - the density on two spheres as points (sph) and averaged over phi (azavg)
  - mhd_cart_to_sph averaged over phi with nearest-cell sampling (azavg, ninterp = 1)
  - surface integrals of the density over two spheres (sphshell) and the density on the
    geodesic grid of the outer one (geosph)
and a second run with the <mhd> block replaced by <hydro> writes hydro_w, hydro_angmom.
The tests check that
  - the derived variables agree with the same quantities recomputed in numpy from the
    primitives in the same dump
  - azavg agrees with the phi-average of the sph points, which use the same angular grid
    and interpolation stencil
  - nearest-cell azavg agrees with the phi-average of the cells containing the points
  - sphshell agrees with the quadrature over the geosph points, whose solid angles sum
    to 4 pi
Every check compares data from the same run, so nothing depends on stored reference
files, the compiler, or the Kokkos backend.
"""

# Modules
import os
import re

import numpy as np
import pytest

from test_suite.outputs.output_checks import (
    TST_DIR, assert_close, check_run, read_bin, run_athena,
)
import bin_convert

INPUT_FILE = os.path.join(TST_DIR, "inputs", "outputs_sph.athinput")
BASENAME = "SphTest"
LAST = "00003"  # file number of the final dump (cycle 10)
GAMMA = 1.66666666667

# angular grid and radii of the sph and azavg outputs
NR, NTHETA = 2, 8
NPHI = 2 * NTHETA
RADII = np.array([0.1, 0.25])
# sphshell centers and the geosph radius (= the outer shell center)
SHELL_RADII = np.array([0.15, 0.25])
GEO_RADIUS = 0.25

# fields written by mhd_cart_to_sph, in file order
CART_TO_SPH = ["rho", "vr", "vtheta", "vphi", "Br", "Btheta", "Bphi", "rho_vr",
               "max_rphi", "max_tphi", "rey_rphi", "press", "Bmag2", "Ekin"]
ANGMOM = ["angmom_x", "angmom_y", "angmom_z", "angmom2"]

# The bin files store float, so quantities recomputed from them differ by a few 1e-7 of
# the maximum (measured, up to ~2e-6 for differences of nearly equal numbers); allow
# 10 times that. A wrong component, sign or factor in a kernel gives errors of order the
# maximum itself.
RTOL = 2e-5


# ---------------------------------------------------------------------------------------
# helpers


def read_point_vtk(fname):
    """Read a binary legacy-VTK file written by the sph, azavg or geosph outputs: returns
    (points[n, 3], {name: values[n]}) as float64. The sph and azavg files hold
    STRUCTURED_GRID point data, geosph a POLYDATA point cloud with int metadata."""
    with open(fname, "rb") as f:
        raw = f.read()
    pos = 0

    def next_line():
        nonlocal pos
        end = raw.index(b"\n", pos)
        text = raw[pos:end].decode()
        pos = end + 1
        return text

    def read_array(count, dtype):
        nonlocal pos
        values = np.frombuffer(raw, dtype=dtype, count=count, offset=pos)
        pos += 4 * count
        return values

    points, data, npoints = None, {}, 0
    while pos < len(raw):
        tokens = next_line().split()
        if not tokens:
            continue
        if tokens[0] == "POINTS":
            points = read_array(3 * int(tokens[1]), ">f4").reshape(-1, 3).astype(float)
        elif tokens[0] == "VERTICES":
            read_array(int(tokens[2]), ">i4")
        elif tokens[0] == "FIELD":
            for _ in range(int(tokens[2])):
                field = next_line().split()
                while not field:
                    field = next_line().split()
                read_array(int(field[1]) * int(field[2]),
                           ">f4" if field[3] == "float" else ">i4")
        elif tokens[0] == "POINT_DATA":
            npoints = int(tokens[1])
        elif tokens[0] == "SCALARS":
            assert next_line().startswith("LOOKUP_TABLE")
            dtype = ">f4" if tokens[2] == "float" else ">i4"
            data[tokens[1]] = read_array(npoints, dtype).astype(float)
    return points, data


def cell_centers(rundir, var):
    """Cell-center coordinates (X, Y, Z), each indexed [k, j, i] over the whole uniform
    mesh, from the bin file of 'var'."""
    fd = bin_convert.read_binary(
        os.path.join(rundir, "bin", f"{BASENAME}.{var}.{LAST}.bin"))
    axes = []
    for d in ("1", "2", "3"):
        n = fd[f"Nx{d}"]
        dx = (fd[f"x{d}max"] - fd[f"x{d}min"]) / n
        axes.append(fd[f"x{d}min"] + (np.arange(n) + 0.5) * dx)
    Z, Y, X = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    return X, Y, Z


def angmom_density(X, Y, Z, w):
    """L = r x (rho v) and |L|^2 from primitives w (dens, velx, vely, velz)."""
    rho = w["dens"]
    mx, my, mz = rho * w["velx"], rho * w["vely"], rho * w["velz"]
    lx, ly, lz = Y * mz - Z * my, Z * mx - X * mz, X * my - Y * mx
    return {"angmom_x": lx, "angmom_y": ly, "angmom_z": lz,
            "angmom2": lx**2 + ly**2 + lz**2}


def check_angmom(rundir, wvar, avar):
    """The angmom bin dump of a run agrees with L = r x (rho v) from its primitives."""
    w, _, _ = read_bin(os.path.join(rundir, "bin", f"{BASENAME}.{wvar}.{LAST}.bin"))
    out, _, cycle = read_bin(
        os.path.join(rundir, "bin", f"{BASENAME}.{avar}.{LAST}.bin"))
    assert cycle == 10
    assert list(out) == ANGMOM
    w = {k: v.astype(np.float64) for k, v in w.items()}
    expect = angmom_density(*cell_centers(rundir, wvar), w)
    scale = max(np.max(np.abs(expect[k])) for k in ANGMOM[:3])
    for k in ANGMOM[:3]:
        assert_close(out[k], expect[k], scale, RTOL, f"{avar} {k}")
    assert_close(out["angmom2"], expect["angmom2"], scale**2, RTOL, f"{avar} angmom2")


# ---------------------------------------------------------------------------------------
# the runs shared by the tests


@pytest.fixture(scope="module")
def wave(launch, tmp_path_factory):
    """Run the MHD wave once; return its run directory."""
    rundir = tmp_path_factory.mktemp("wave")
    check_run(run_athena(launch, rundir, ["-i", INPUT_FILE]))
    return str(rundir)


@pytest.fixture(scope="module")
def hydro_wave(launch, tmp_path_factory):
    """Run the hydro variant of the wave once (the <mhd> block replaced by <hydro>, the
    field removed, and only hydro_w and hydro_angmom written); return its run
    directory."""
    with open(INPUT_FILE) as f:
        text = f.read()
    text = text[:text.index("# output blocks")]
    text, n = re.subn(r"<mhd>\neos +=.*\nreconstruct += plm\nrsolver += hlld\n",
                      "<hydro>\neos         = ideal\nreconstruct = plm\n"
                      "rsolver     = hllc\n", text)
    assert n == 1, "could not find the <mhd> block of the input file"
    text, n = re.subn(r"b[xyz]0 .*\n", "", text)
    assert n == 3, "could not find the field parameters of the input file"
    text += ("\n<output1>\nfile_type = bin\nvariable  = hydro_w\ndcycle    = 5\n"
             "\n<output2>\nfile_type = bin\nvariable  = hydro_angmom\ndcycle    = 5\n")
    workdir = tmp_path_factory.mktemp("hydro_wave")
    input_file = os.path.join(workdir, "outputs_sph_hydro.athinput")
    with open(input_file, "w") as g:
        g.write(text)
    rundir = os.path.join(workdir, "run")
    os.mkdir(rundir)
    check_run(run_athena(launch, rundir, ["-i", input_file]))
    return rundir


@pytest.fixture(scope="module")
def wbcc(wave):
    """Primitives and cell-centered field of the final MHD dump, as float64."""
    data, _, cycle = read_bin(
        os.path.join(wave, "bin", f"{BASENAME}.mhd_w_bcc.{LAST}.bin"))
    assert cycle == 10
    return {k: v.astype(np.float64) for k, v in data.items()}


# ---------------------------------------------------------------------------------------
# files written


def test_all_file_types_written(wave):
    """Every output block wrote its files: dumps at cycles 0, 5, 10 plus the final one."""
    expected = []
    for n in range(4):
        num = f"{n:05d}"
        for var in ["mhd_w_bcc", "mhd_angmom", "mhd_cart_to_sph"]:
            expected.append(os.path.join("bin", f"{BASENAME}.{var}.{num}.bin"))
        expected += [
            os.path.join("sph", f"{BASENAME}.r=0.10-0.25.mhd_w_d.{num}.vtk"),
            os.path.join("azavg", f"{BASENAME}.mhd_w_d.{num}.vtk"),
            os.path.join("azavg", f"{BASENAME}.mhd_cart_to_sph.{num}.vtk"),
            os.path.join("sphshell", f"{BASENAME}.mhd_w_d.{num}.dat"),
            os.path.join("geosph", f"{BASENAME}.r=0.25.mhd_w_d.{num}.vtk"),
        ]
    missing = [f for f in expected if not os.path.isfile(os.path.join(wave, f))]
    assert not missing, f"missing output files: {missing}"


# ---------------------------------------------------------------------------------------
# derived variables against numpy


def test_mhd_angmom_matches_numpy(wave):
    """mhd_angmom agrees with L = r x (rho v) computed from mhd_w_bcc."""
    check_angmom(wave, "mhd_w_bcc", "mhd_angmom")


def test_hydro_angmom_matches_numpy(hydro_wave):
    """hydro_angmom agrees with L = r x (rho v) computed from hydro_w."""
    check_angmom(hydro_wave, "hydro_w", "hydro_angmom")


def cart_to_sph(X, Y, Z, w):
    """The 14 mhd_cart_to_sph channels from primitives and cell-centered field."""
    rho, vx, vy, vz = w["dens"], w["velx"], w["vely"], w["velz"]
    bx, by, bz = w["bcc1"], w["bcc2"], w["bcc3"]
    r = np.sqrt(X**2 + Y**2 + Z**2)
    R = np.sqrt(X**2 + Y**2)
    vr = (X*vx + Y*vy + Z*vz) / r
    vt = (X*Z*vx + Y*Z*vy - R*R*vz) / (r*R)
    vp = (-Y*vx + X*vy) / R
    br = (X*bx + Y*by + Z*bz) / r
    bt = (X*Z*bx + Y*Z*by - R*R*bz) / (r*R)
    bp = (-Y*bx + X*by) / R
    return {
        "rho": rho, "vr": vr, "vtheta": vt, "vphi": vp,
        "Br": br, "Btheta": bt, "Bphi": bp, "rho_vr": rho*vr,
        "max_rphi": -br*bp, "max_tphi": -bt*bp, "rey_rphi": rho*vr*vp,
        "press": (GAMMA - 1.0) * w["eint"], "Bmag2": bx**2 + by**2 + bz**2,
        "Ekin": 0.5 * rho * (vx**2 + vy**2 + vz**2),
    }


@pytest.mark.parametrize("channel", CART_TO_SPH)
def test_cart_to_sph_matches_numpy(wave, wbcc, channel):
    """Each mhd_cart_to_sph channel agrees with the same quantity computed in numpy from
    the primitives and cell-centered field in the same dump."""
    out, _, cycle = read_bin(
        os.path.join(wave, "bin", f"{BASENAME}.mhd_cart_to_sph.{LAST}.bin"))
    assert cycle == 10
    assert list(out) == CART_TO_SPH
    expect = cart_to_sph(*cell_centers(wave, "mhd_w_bcc"), wbcc)[channel]
    scale = np.max(np.abs(expect))
    assert scale > 0, f"{channel} is trivially zero"
    assert_close(out[channel], expect, scale, RTOL, channel)


# ---------------------------------------------------------------------------------------
# azavg against sph and against the bin dump


def test_azavg_matches_sph(wave):
    """azavg on the default stencil equals the phi-average of the sph points, which use
    the same radii, angular grid and interpolation stencil."""
    spts, sph = read_point_vtk(
        os.path.join(wave, "sph", f"{BASENAME}.r=0.10-0.25.mhd_w_d.{LAST}.vtk"))
    apts, az = read_point_vtk(
        os.path.join(wave, "azavg", f"{BASENAME}.mhd_w_d.{LAST}.vtk"))
    # sph: point index i*nradii + ir with angle i = ip*ntheta + it; coords (r, theta, phi)
    sdens = sph["dens"].reshape(NPHI, NTHETA, NR)
    spts = spts.reshape(NPHI, NTHETA, NR, 3)
    # azavg: index it*nr + ir; coords (r sin theta, 0, r cos theta)
    adens = az["dens"].reshape(NTHETA, NR)
    apts = apts.reshape(NTHETA, NR, 3)
    assert_close(spts[0, 0, :, 0], RADII, 1.0, 1e-6, "sph radii")
    assert_close(np.hypot(apts[0, :, 0], apts[0, :, 2]), RADII, 1.0, 1e-6, "azavg radii")
    assert_close(np.arctan2(apts[:, 0, 0], apts[:, 0, 2]), spts[0, :, 0, 1], np.pi, 1e-6,
                 "azavg theta grid")
    assert_close(adens, sdens.mean(axis=0), np.max(np.abs(sdens)), 1e-5, "azavg dens")


def test_azavg_nearest_matches_bin(wave):
    """azavg with ninterp = 1 on the grid uniform in theta equals the phi-average of the
    bin values in the cells containing its points."""
    _, az = read_point_vtk(
        os.path.join(wave, "azavg", f"{BASENAME}.mhd_cart_to_sph.{LAST}.vtk"))
    out, _, _ = read_bin(
        os.path.join(wave, "bin", f"{BASENAME}.mhd_cart_to_sph.{LAST}.bin"))
    fd = bin_convert.read_binary(
        os.path.join(wave, "bin", f"{BASENAME}.mhd_cart_to_sph.{LAST}.bin"))
    theta = np.arange(NTHETA) * np.pi / (NTHETA - 1)  # node centered, uniform in theta
    phi = np.arange(NPHI) * 2.0 * np.pi / NPHI
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    for channel in CART_TO_SPH:
        expect = np.zeros((NTHETA, NR))
        for ir, rad in enumerate(RADII):
            xyz = (rad * np.sin(th) * np.cos(ph), rad * np.sin(th) * np.sin(ph),
                   rad * np.cos(th))
            idx = []
            for d, x in zip(("1", "2", "3"), xyz):
                dx = (fd[f"x{d}max"] - fd[f"x{d}min"]) / fd[f"Nx{d}"]
                idx.append(np.floor((x - fd[f"x{d}min"]) / dx).astype(int))
            expect[:, ir] = out[channel][idx[2], idx[1], idx[0]].mean(axis=1)
        scale = np.max(np.abs(expect))
        assert scale > 0, f"{channel} is trivially zero"
        assert_close(az[channel].reshape(NTHETA, NR), expect, scale, 1e-5, channel)


# ---------------------------------------------------------------------------------------
# sphshell against geosph


def test_sphshell_matches_geosph(wave):
    """The surface integral over the outer shell equals r^2 * sum(value * dOmega) over
    the geosph points at the same radius, and the solid angles sum to 4 pi."""
    _, geo = read_point_vtk(
        os.path.join(wave, "geosph", f"{BASENAME}.r=0.25.mhd_w_d.{LAST}.vtk"))
    shell = np.loadtxt(os.path.join(wave, "sphshell", f"{BASENAME}.mhd_w_d.{LAST}.dat"),
                       comments="#")
    assert shell.shape == (NR, 2), f"unexpected sphshell layout {shell.shape}"
    assert_close(shell[:, 0], SHELL_RADII, 1.0, 1e-12, "sphshell radii")
    assert_close(geo["solid_angle"].sum(), 4.0 * np.pi, 4.0 * np.pi, 1e-5, "solid angles")
    integral = GEO_RADIUS**2 * np.sum(geo["dens"] * geo["solid_angle"])
    assert_close(shell[1, 1], integral, abs(integral), 1e-5, "sphshell integral")
