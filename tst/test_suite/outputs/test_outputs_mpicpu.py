"""
Tests of the output types and output variables with MPI.

Runs every check in output_checks.py (the same ones as test_outputs_cpu.py) on 3 MPI
ranks. The mesh has 16 MeshBlocks, so the ranks hold 6, 5 and 5 of them, which tests
the file offsets of the collective writes with unequal ranks. Adds checks that
  - the files written by 3 ranks hold the same data as those written by 1 rank
  - bin and rst files written with single_file_per_rank = true hold the same data
    (read both directly and with bin_convert.read_all_ranks_binary), and a run
    restarted from per-rank rst files reproduces the original run
  - a run restarted on a different number of ranks reproduces the original run
"""

# Modules
import glob
import os

import numpy as np
import pytest

from test_suite.outputs.output_checks import (  # noqa: F401 (fixtures and tests)
    wave, wbcc,
    test_all_file_types_written, test_vtk_matches_bin, test_tab_matches_bin,
    test_cbin_matches_bin, test_history_matches_bin, test_pdf_matches_bin,
    test_conserved_matches_primitive, test_derived_matches_numpy,
    test_restart_reproduces_run, test_event_log_records_floors,
    test_event_log_quiet_run, test_invalid_variable,
)
from test_suite.outputs.output_checks import (
    BASENAME, INPUT_FILE, LAST, W_BCC, assemble, check_run, read_bin, read_vtk,
    run_athena,
)
import athena_read
import bin_convert

NRANKS = 3


def mpirun(nranks):
    """Command prefix that starts AthenaK on nranks MPI ranks."""
    return ["mpirun", "-np", str(nranks)]


@pytest.fixture(scope="module")
def launch():
    """Start AthenaK on NRANKS MPI ranks."""
    return mpirun(NRANKS)


def assert_same_bins(dir1, dir2, variables=("mhd_w_bcc", "mhd_u", "mhd_jz", "mhd_w2")):
    """The final bin dumps of the listed variables are identical in two runs."""
    for var in variables:
        fname = os.path.join("bin", f"{BASENAME}.{var}.{LAST}.bin")
        new, ntime, ncycle = read_bin(os.path.join(dir1, fname))
        old, otime, ocycle = read_bin(os.path.join(dir2, fname))
        assert (ncycle, ntime) == (ocycle, otime), f"{fname}: time or cycle differ"
        for k in old:
            assert np.array_equal(new[k], old[k]), f"{fname}: {k} differs"


# ---------------------------------------------------------------------------------------
# 3 ranks against 1 rank


@pytest.fixture(scope="module")
def one_rank(tmp_path_factory):
    """The same run on a single MPI rank."""
    rundir = tmp_path_factory.mktemp("one_rank")
    check_run(run_athena(mpirun(1), rundir, ["-i", INPUT_FILE]))
    return str(rundir)


def test_ranks_match_one_rank_bin_cbin(wave, one_rank):  # noqa: F811 (fixture)
    """bin and cbin dumps are identical whether written by 3 ranks or 1."""
    assert_same_bins(wave, one_rank)
    fname = os.path.join("cbin_mhd_w_bcc_2", f"{BASENAME}.mhd_w_bcc.{LAST}.cbin")
    new, _, _ = read_bin(os.path.join(wave, fname), coarsened=True)
    old, _, _ = read_bin(os.path.join(one_rank, fname), coarsened=True)
    for k in W_BCC:
        assert np.array_equal(new[k], old[k]), f"cbin {k} differs"


def test_ranks_match_one_rank_vtk_tab(wave, one_rank):  # noqa: F811 (fixture)
    """vtk data and the tab slice are identical whether written by 3 ranks or 1."""
    vtk = os.path.join("vtk", f"{BASENAME}.mhd_w_bcc.{LAST}.vtk")
    new = read_vtk(os.path.join(wave, vtk))[0]
    old = read_vtk(os.path.join(one_rank, vtk))[0]
    for k in W_BCC:
        assert np.array_equal(new[k], old[k]), f"vtk {k} differs"
    tab = os.path.join("tab", f"{BASENAME}.mhd_w_bcc.{LAST}.tab")
    new = athena_read.tab(os.path.join(wave, tab))
    old = athena_read.tab(os.path.join(one_rank, tab))
    assert list(new) == list(old)
    for k in old:
        assert np.array_equal(new[k], old[k]), f"tab {k} differs"


def test_ranks_match_one_rank_hst_pdf(wave, one_rank):  # noqa: F811 (fixture)
    """History and PDF sums agree whether reduced over 3 ranks or 1 (to roundoff, since
    the order of the sums differs)."""
    new = athena_read.hst(os.path.join(wave, f"{BASENAME}.mhd.hst"))
    old = athena_read.hst(os.path.join(one_rank, f"{BASENAME}.mhd.hst"))
    assert list(new) == list(old)
    for k in old:
        scale = np.max(np.abs(old[k])) or 1.0
        assert np.max(np.abs(new[k] - old[k])) <= 1e-13 * scale, f"history {k} differs"
    pdf = os.path.join("pdf_mhd_w_d", f"{BASENAME}.{LAST}.pdf")
    new = np.loadtxt(os.path.join(wave, pdf), comments="#")
    old = np.loadtxt(os.path.join(one_rank, pdf), comments="#")
    assert np.max(np.abs(new - old)) <= 1e-13 * np.max(old), "pdf differs"


# ---------------------------------------------------------------------------------------
# single_file_per_rank


# a bin output written one file per rank, appended to the input
PER_RANK_BIN = """
<output16>
file_type            = bin
variable             = mhd_w_bcc
dcycle               = 5
single_file_per_rank = true
"""

# only one rst block is allowed, so the input's own one is made per-rank
RST_BLOCK = "file_type = rst\n"


def test_single_file_per_rank(launch, wave, tmp_path):  # noqa: F811 (fixture)
    """Per-rank bin files hold the same data as the single bin file, and restarting
    from per-rank rst files reproduces the original run."""
    input_file = os.path.join(tmp_path, "per_rank.athinput")
    with open(INPUT_FILE) as f:
        text = f.read()
    assert text.count(RST_BLOCK) == 1
    text = text.replace(RST_BLOCK, RST_BLOCK + "single_file_per_rank = true\n")
    with open(input_file, "w") as g:
        g.write(text + PER_RANK_BIN)
    rundir = os.path.join(tmp_path, "run")
    os.mkdir(rundir)
    check_run(run_athena(launch, rundir, ["-i", input_file]))

    files = sorted(glob.glob(os.path.join(
        rundir, "bin", "rank_*", f"{BASENAME}.mhd_w_bcc.{LAST}.bin")))
    assert len(files) == NRANKS, f"expected one bin file per rank, found {files}"
    per_rank, ptime, pcycle = read_bin(files)
    single, stime, scycle = read_bin(
        os.path.join(wave, "bin", f"{BASENAME}.mhd_w_bcc.{LAST}.bin"))
    assert (pcycle, ptime) == (scycle, stime)
    for k in W_BCC:
        assert np.array_equal(per_rank[k], single[k]), f"per-rank bin {k} differs"
    # the reader in vis/python must find every rank's file, although the ranks hold
    # different numbers of MeshBlocks and so write files of different sizes
    combined = assemble(bin_convert.read_all_ranks_binary(files[0]))
    for k in W_BCC:
        assert np.array_equal(combined[k], single[k]), f"read_all_ranks_binary {k}"

    rst_files = sorted(glob.glob(os.path.join(
        rundir, "rst", "rank_*", f"{BASENAME}.00001.rst")))
    assert len(rst_files) == NRANKS, f"expected one rst file per rank, found {rst_files}"
    restart = os.path.join(tmp_path, "restart")
    os.mkdir(restart)
    check_run(run_athena(launch, restart, ["-r", rst_files[0]]))
    assert_same_bins(restart, wave)


# ---------------------------------------------------------------------------------------
# restart on a different number of ranks


@pytest.mark.parametrize("nranks", [1, 2, 4])
def test_restart_on_other_rank_count(wave, tmp_path, nranks):  # noqa: F811 (fixture)
    """A rst file written by 3 ranks restarts on another number of ranks and reproduces
    the original run."""
    rst = os.path.join(wave, "rst", f"{BASENAME}.00001.rst")
    check_run(run_athena(mpirun(nranks), tmp_path, ["-r", rst]))
    assert_same_bins(tmp_path, wave)
