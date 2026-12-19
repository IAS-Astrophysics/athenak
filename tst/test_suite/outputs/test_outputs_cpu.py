"""
Tests of the output types and output variables, run serially.
The checks themselves are in output_checks.py (shared with test_outputs_mpicpu.py).
"""

# Modules
import pytest

from test_suite.outputs.output_checks import (  # noqa: F401 (fixtures and tests)
    wave, wbcc,
    test_all_file_types_written, test_vtk_matches_bin, test_tab_matches_bin,
    test_cbin_matches_bin, test_history_matches_bin, test_pdf_matches_bin,
    test_conserved_matches_primitive, test_derived_matches_numpy,
    test_restart_reproduces_run, test_event_log_records_floors,
    test_event_log_quiet_run, test_invalid_variable,
)


@pytest.fixture(scope="module")
def launch():
    """Start AthenaK directly (no MPI)."""
    return []
