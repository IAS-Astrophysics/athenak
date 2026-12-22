"""
Tests of the spherical-geometry output types (sph, azavg, sphshell, geosph) and of the
angular momentum and Cartesian-to-spherical derived variables, run serially.
The checks themselves are in sph_output_checks.py (shared with
test_sph_outputs_mpicpu.py).
"""

# Modules
import pytest

from test_suite.outputs.sph_output_checks import (  # noqa: F401 (fixtures and tests)
    wave, hydro_wave, wbcc,
    test_all_file_types_written, test_mhd_angmom_matches_numpy,
    test_hydro_angmom_matches_numpy, test_cart_to_sph_matches_numpy,
    test_azavg_matches_sph, test_azavg_nearest_matches_bin, test_sphshell_matches_geosph,
)


@pytest.fixture(scope="module")
def launch():
    """Start AthenaK directly (no MPI)."""
    return []
