"""
Tests of the spherical-geometry output types (sph, azavg, sphshell, geosph) and of the
angular momentum and Cartesian-to-spherical derived variables with MPI.

Runs every check in sph_output_checks.py (the same ones as test_sph_outputs_cpu.py) on
3 MPI ranks. The mesh has 16 MeshBlocks, so the ranks hold 6, 5 and 5 of them, and the
spheres cross MeshBlocks owned by different ranks. Adds a check that the files written
by 3 ranks hold the same data as those written by 1 rank, which tests the MPI reductions
of the azavg, sphshell and geosph outputs.
"""

# Modules
import os

import numpy as np
import pytest

from test_suite.outputs.sph_output_checks import (  # noqa: F401 (fixtures and tests)
    wave, hydro_wave, wbcc,
    test_all_file_types_written, test_mhd_angmom_matches_numpy,
    test_hydro_angmom_matches_numpy, test_cart_to_sph_matches_numpy,
    test_azavg_matches_sph, test_azavg_nearest_matches_bin, test_sphshell_matches_geosph,
)
from test_suite.outputs.sph_output_checks import (
    BASENAME, INPUT_FILE, LAST, check_run, read_point_vtk, run_athena,
)
from test_suite.outputs.output_checks import assert_close

NRANKS = 3


def mpirun(nranks):
    """Command prefix that starts AthenaK on nranks MPI ranks."""
    return ["mpirun", "-np", str(nranks)]


@pytest.fixture(scope="module")
def launch():
    """Start AthenaK on NRANKS MPI ranks."""
    return mpirun(NRANKS)


@pytest.fixture(scope="module")
def one_rank(tmp_path_factory):
    """The same run on a single MPI rank."""
    rundir = tmp_path_factory.mktemp("one_rank")
    check_run(run_athena(mpirun(1), rundir, ["-i", INPUT_FILE]))
    return str(rundir)


def test_ranks_match_one_rank(wave, one_rank):  # noqa: F811 (fixture)
    """The sph, azavg, geosph and sphshell files are the same whether written by 3 ranks
    or 1 (to roundoff, since the order of the MPI sums differs)."""
    for fname in [
        os.path.join("sph", f"{BASENAME}.r=0.10-0.25.mhd_w_d.{LAST}.vtk"),
        os.path.join("azavg", f"{BASENAME}.mhd_w_d.{LAST}.vtk"),
        os.path.join("azavg", f"{BASENAME}.mhd_cart_to_sph.{LAST}.vtk"),
        os.path.join("geosph", f"{BASENAME}.r=0.25.mhd_w_d.{LAST}.vtk"),
    ]:
        npts, new = read_point_vtk(os.path.join(wave, fname))
        opts, old = read_point_vtk(os.path.join(one_rank, fname))
        assert np.array_equal(npts, opts), f"{fname}: points differ"
        assert list(new) == list(old), f"{fname}: fields differ"
        for k in old:
            scale = np.max(np.abs(old[k])) or 1.0
            assert_close(new[k], old[k], scale, 1e-5, f"{fname} {k}")
    fname = os.path.join("sphshell", f"{BASENAME}.mhd_w_d.{LAST}.dat")
    new = np.loadtxt(os.path.join(wave, fname), comments="#")
    old = np.loadtxt(os.path.join(one_rank, fname), comments="#")
    assert_close(new, old, np.max(np.abs(old)), 1e-5, fname)
