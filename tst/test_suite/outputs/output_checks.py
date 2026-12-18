"""
Checks of the output types and output variables, shared by test_outputs_cpu.py and
test_outputs_mpicpu.py. Each of those files defines a module-scoped fixture 'launch'
(the command prefix that starts AthenaK, e.g. [] or ["mpirun", "-np", "3"]) and imports
the fixtures and tests below; this file has no tests of its own (its name does not
start with test_).

One short run of a large-amplitude oblique MHD wave in 3D (inputs/outputs_mhd.athinput)
writes every file type read back here: hst, log, rst, bin, vtk, tab, cbin and pdf.
The tests check that
  - the same data agree across file types (bin, vtk, tab, cbin)
  - the history and the PDF agree with sums over the bin data
  - conserved and primitive variables agree with each other
  - derived variables (mhd_jz, mhd_j2, mhd_bmag, mhd_divb, mhd_wz, mhd_w2) agree with
    the same quantities recomputed in numpy from the primitives in the same dump
  - a run restarted from a rst file reproduces the original run exactly
  - the event log records floor events
  - invalid variables fail with the expected error messages
Every check compares data from the same run, so nothing depends on stored reference
files, the compiler, or the Kokkos backend.
"""

# Modules
import os
import re
import subprocess
import sys

import numpy as np
import pytest

TST_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(TST_DIR, "..", "vis", "python"))
import athena_read  # noqa: E402
import bin_convert  # noqa: E402

INPUT_FILE = os.path.join(TST_DIR, "inputs", "outputs_mhd.athinput")
BASENAME = "OutTest"
LAST = "00003"  # file number of the final dump (cycle 10)

# fields written by mhd_w_bcc, in file order
W_BCC = ["dens", "velx", "vely", "velz", "eint", "bcc1", "bcc2", "bcc3"]


# ---------------------------------------------------------------------------------------
# helpers


def run_athena(launch, rundir, args):
    """Run ./athena (the test-suite build) in rundir, started with the command prefix
    'launch'; return the CompletedProcess."""
    athena = os.path.abspath("athena")
    return subprocess.run(
        launch + [athena] + args + ["-d", str(rundir)], capture_output=True, text=True
    )


def check_run(proc):
    """Fail with the run's output if it did not exit cleanly."""
    assert proc.returncode == 0, "athena failed:\n" + proc.stdout + proc.stderr


def assemble(fd):
    """Arrange the MeshBlocks of a bin_convert file-data dict (uniform mesh) into one
    array per variable, indexed [k, j, i] over the whole mesh."""
    n1, n2, n3 = fd["nx1_out_mb"], fd["nx2_out_mb"], fd["nx3_out_mb"]
    lx = np.array([loc[:3] for loc in fd["mb_logical"]])
    assert len({tuple(x) for x in lx}) == len(lx), "a MeshBlock appears twice"
    assert len(lx) == np.prod(lx.max(axis=0) + 1), "a MeshBlock is missing"
    shape = ((lx[:, 2].max() + 1) * n3, (lx[:, 1].max() + 1) * n2,
             (lx[:, 0].max() + 1) * n1)
    data = {}
    for var in fd["var_names"]:
        blocks = fd["mb_data"][var]
        full = np.zeros(shape, dtype=blocks[0].dtype)
        for (i, j, k), blk in zip(lx, blocks):
            full[k*n3:(k+1)*n3, j*n2:(j+1)*n2, i*n1:(i+1)*n1] = blk
        data[var] = full
    return data


def read_bin(fname, coarsened=False):
    """Read a bin (or cbin) file of a uniform mesh into one array per variable,
    indexed [k, j, i] over the whole mesh. Also returns the file's time and cycle.
    'fname' may also be a list of files that each hold some of the MeshBlocks (as
    written with single_file_per_rank = true)."""
    reader = bin_convert.read_coarsened_binary if coarsened else bin_convert.read_binary
    fds = [reader(f) for f in ([fname] if isinstance(fname, str) else fname)]
    fd = dict(fds[0])
    for other in fds[1:]:
        assert (other["time"], other["cycle"]) == (fd["time"], fd["cycle"])
    fd["mb_logical"] = [loc for f in fds for loc in f["mb_logical"]]
    fd["mb_data"] = {var: [b for f in fds for b in f["mb_data"][var]]
                     for var in fd["var_names"]}
    return assemble(fd), fd["time"], fd["cycle"]


def read_vtk(fname):
    """Read a legacy-VTK file written by AthenaK (big-endian float cell data)."""
    with open(fname, "rb") as f:
        raw = f.read()
    header_end = raw.index(b"CELL_DATA")
    header = raw[:header_end].decode()
    time = float(re.search(r"time=\s*(\S+)", header).group(1))
    cycle = int(re.search(r"cycle=\s*(\d+)", header).group(1))
    dims = [int(x) for x in re.search(r"DIMENSIONS (\d+) (\d+) (\d+)", header).groups()]
    spacing = [float(x) for x in re.search(r"SPACING (\S+) (\S+) (\S+)", header).groups()]
    origin = [float(x) for x in re.search(r"ORIGIN (\S+) (\S+) (\S+)", header).groups()]
    ncell = [max(d - 1, 1) for d in dims]
    count = ncell[0] * ncell[1] * ncell[2]
    pos = raw.index(b"\n", header_end) + 1
    data = {}
    while pos < len(raw):
        line_end = raw.index(b"\n", pos)
        line = raw[pos:line_end].decode().split()
        pos = line_end + 1
        if not line:
            continue
        assert line[0] == "SCALARS" and line[2] == "float", f"unexpected line {line}"
        pos = raw.index(b"\n", pos) + 1  # skip LOOKUP_TABLE line
        values = np.frombuffer(raw, dtype=">f4", count=count, offset=pos)
        data[line[1]] = values.reshape(ncell[2], ncell[1], ncell[0]).astype(np.float32)
        pos += 4 * count
    return data, time, cycle, origin, spacing


def cell_volume(rundir):
    """dx1*dx2*dx3 of the uniform mesh in the run."""
    fd = bin_convert.read_binary(
        os.path.join(rundir, "bin", f"{BASENAME}.mhd_w_bcc.{LAST}.bin"))
    return ((fd["x1max"] - fd["x1min"]) / fd["Nx1"]
            * (fd["x2max"] - fd["x2min"]) / fd["Nx2"]
            * (fd["x3max"] - fd["x3min"]) / fd["Nx3"])


def cell_widths(rundir):
    """(dx1, dx2, dx3) of the uniform mesh in the run."""
    fd = bin_convert.read_binary(
        os.path.join(rundir, "bin", f"{BASENAME}.mhd_w_bcc.{LAST}.bin"))
    return ((fd["x1max"] - fd["x1min"]) / fd["Nx1"],
            (fd["x2max"] - fd["x2min"]) / fd["Nx2"],
            (fd["x3max"] - fd["x3min"]) / fd["Nx3"])


def ddx(f, axis, dx):
    """Centered difference on a periodic mesh (axis 2 = x1, 1 = x2, 0 = x3)."""
    return (np.roll(f, -1, axis=axis) - np.roll(f, 1, axis=axis)) / (2.0 * dx)


def assert_close(actual, expected, scale, rtol, what):
    """|actual - expected| <= rtol*scale everywhere, with a useful failure message."""
    err = np.max(np.abs(np.asarray(actual, dtype=np.float64)
                        - np.asarray(expected, dtype=np.float64)))
    assert err <= rtol * scale, f"{what}: max error {err:.3e} > {rtol*scale:.3e}"


# ---------------------------------------------------------------------------------------
# the run shared by most tests


@pytest.fixture(scope="module")
def wave(launch, tmp_path_factory):
    """Run the wave once; return its run directory."""
    rundir = tmp_path_factory.mktemp("wave")
    check_run(run_athena(launch, rundir, ["-i", INPUT_FILE]))
    return str(rundir)


@pytest.fixture(scope="module")
def wbcc(wave):
    """Primitives and cell-centered field of the final dump, from the bin file."""
    data, time, cycle = read_bin(
        os.path.join(wave, "bin", f"{BASENAME}.mhd_w_bcc.{LAST}.bin"))
    assert list(data) == W_BCC
    assert cycle == 10
    return data, time


# ---------------------------------------------------------------------------------------
# files written


def test_all_file_types_written(wave):
    """Every output block wrote its files: dumps at cycles 0, 5, 10 plus the final one."""
    expected = [f"{BASENAME}.mhd.hst", f"{BASENAME}.log",
                os.path.join("pdf_mhd_w_d", f"{BASENAME}.bins.pdf")]
    for n in range(4):
        num = f"{n:05d}"
        expected += [
            os.path.join("rst", f"{BASENAME}.{num}.rst"),
            os.path.join("vtk", f"{BASENAME}.mhd_w_bcc.{num}.vtk"),
            os.path.join("tab", f"{BASENAME}.mhd_w_bcc.{num}.tab"),
            os.path.join("cbin_mhd_w_bcc_2", f"{BASENAME}.mhd_w_bcc.{num}.cbin"),
            os.path.join("pdf_mhd_w_d", f"{BASENAME}.{num}.pdf"),
        ]
        for var in ["mhd_w_bcc", "mhd_u", "mhd_jz", "mhd_j2", "mhd_bmag", "mhd_divb",
                    "mhd_wz", "mhd_w2"]:
            expected.append(os.path.join("bin", f"{BASENAME}.{var}.{num}.bin"))
    missing = [f for f in expected if not os.path.isfile(os.path.join(wave, f))]
    assert not missing, f"missing output files: {missing}"


# ---------------------------------------------------------------------------------------
# the same data in different file types


def test_vtk_matches_bin(wave, wbcc):
    """vtk and bin hold the same float values, labels, time and grid."""
    bdata, btime = wbcc
    vdata, vtime, vcycle, origin, spacing = read_vtk(
        os.path.join(wave, "vtk", f"{BASENAME}.mhd_w_bcc.{LAST}.vtk"))
    assert list(vdata) == W_BCC
    assert vcycle == 10
    assert vtime == pytest.approx(btime, rel=1e-12)
    assert origin == pytest.approx([0.0, 0.0, 0.0])
    assert spacing == pytest.approx(list(cell_widths(wave)), rel=1e-12)
    for var in W_BCC:
        assert vdata[var].shape == bdata[var].shape, var
        assert np.array_equal(vdata[var], bdata[var]), f"{var} differs between vtk, bin"


def test_tab_matches_bin(wave, wbcc):
    """The 1D tab slice at x2 = 0.7, x3 = 0.4 matches that row of the bin data."""
    bdata, btime = wbcc
    tab = athena_read.tab(os.path.join(wave, "tab", f"{BASENAME}.mhd_w_bcc.{LAST}.tab"))
    assert tab["cycle"] == 10
    assert tab["time"] == pytest.approx(btime, rel=1e-5)
    dx1, dx2, dx3 = cell_widths(wave)
    j, k = int(0.7 / dx2), int(0.4 / dx3)
    nx1 = bdata["dens"].shape[2]
    assert np.allclose(tab["x1v"], (np.arange(nx1) + 0.5) * dx1, rtol=1e-8)
    for var in W_BCC:
        row = bdata[var][k, j, :]
        assert_close(tab[var], row, np.max(np.abs(row)), 1e-6, f"tab {var}")


def test_cbin_matches_bin(wave, wbcc):
    """The 2x coarsened dump is the 2x2x2 average of the full-resolution dump."""
    bdata, btime = wbcc
    cdata, ctime, ccycle = read_bin(
        os.path.join(wave, "cbin_mhd_w_bcc_2", f"{BASENAME}.mhd_w_bcc.{LAST}.cbin"),
        coarsened=True)
    assert ccycle == 10
    assert ctime == pytest.approx(btime, rel=1e-5)  # cbin header has 6 digits
    assert list(cdata) == W_BCC
    for var in W_BCC:
        f = bdata[var].astype(np.float64)
        n3, n2, n1 = f.shape
        avg = f.reshape(n3 // 2, 2, n2 // 2, 2, n1 // 2, 2).mean(axis=(1, 3, 5))
        assert cdata[var].shape == avg.shape, var
        assert_close(cdata[var], avg, np.max(np.abs(f)), 1e-6, f"cbin {var}")


# ---------------------------------------------------------------------------------------
# history and PDF against sums over the bin data


def test_history_matches_bin(wave, wbcc):
    """Last history row (cycle 10) = volume integrals of the bin data at cycle 10."""
    wdata, btime = wbcc
    udata, _, _ = read_bin(os.path.join(wave, "bin", f"{BASENAME}.mhd_u.{LAST}.bin"))
    hst = athena_read.hst(os.path.join(wave, f"{BASENAME}.mhd.hst"))
    assert len(hst["time"]) >= 11  # cycles 0..10, one row per cycle
    assert hst["time"][-1] == pytest.approx(btime, rel=1e-12)
    dv = cell_volume(wave)
    u = {k: v.astype(np.float64) for k, v in udata.items()}
    b = {k: wdata[k].astype(np.float64) for k in ["bcc1", "bcc2", "bcc3"]}
    expect = {
        "mass": u["dens"],
        "1-mom": u["mom1"], "2-mom": u["mom2"], "3-mom": u["mom3"],
        "tot-E": u["ener"],
        "1-KE": 0.5 * u["mom1"]**2 / u["dens"],
        "2-KE": 0.5 * u["mom2"]**2 / u["dens"],
        "3-KE": 0.5 * u["mom3"]**2 / u["dens"],
    }
    for label, f in expect.items():
        assert label in hst, f"history has no '{label}' column"
        # scale by the integral of |f| so quantities that integrate to ~0 are fair
        scale = np.sum(np.abs(f)) * dv
        assert_close(hst[label][-1], np.sum(f) * dv, scale, 1e-6, f"history {label}")

    # The history's magnetic energy averages the squares of the two face fields,
    # (bf_l^2 + bf_r^2)/4, which bin does not hold. Since bcc = (bf_l + bf_r)/2 it is
    # never below bcc^2/2, and exceeds it only by (bf_r - bf_l)^2/8, which is small.
    for n in ["1", "2", "3"]:
        label = n + "-ME"
        assert label in hst, f"history has no '{label}' column"
        cc = np.sum(0.5 * b["bcc" + n]**2) * dv
        excess = hst[label][-1] - cc
        assert -1e-6 * cc <= excess <= 1e-3 * cc, f"history {label}: {excess:.3e}"


def test_pdf_matches_bin(wave, wbcc):
    """The volume-weighted density PDF = histogram of the bin density times cell volume,
    including the under- and overflow bins, and sums to the volume of the mesh."""
    wdata, _ = wbcc
    pdfdir = os.path.join(wave, "pdf_mhd_w_d")
    edges = np.loadtxt(os.path.join(pdfdir, f"{BASENAME}.bins.pdf"), comments="#")
    assert edges == pytest.approx(np.linspace(0.97, 1.03, 13))
    pdf = np.atleast_1d(np.loadtxt(os.path.join(pdfdir, f"{BASENAME}.{LAST}.pdf"),
                                   comments="#"))
    assert pdf.size == edges.size + 1  # nbin interior bins plus under/overflow
    dv = cell_volume(wave)
    dens = wdata["dens"].astype(np.float64).ravel()
    assert pdf.sum() == pytest.approx(dens.size * dv, rel=1e-12)
    assert pdf[0] > 0 and pdf[-1] > 0, "range should leave some cells outside it"
    expect = np.concatenate((
        [np.sum(dens < edges[0])],
        np.histogram(dens, bins=edges)[0],
        [np.sum(dens >= edges[-1])],
    )) * dv
    # density is stored as float in bin, so a cell within rounding of a bin edge may
    # land in the neighboring bin: allow one cell of difference per bin
    assert np.max(np.abs(pdf - expect)) <= 1.01 * dv, f"pdf {pdf} != {expect}"


# ---------------------------------------------------------------------------------------
# variables against each other


def test_conserved_matches_primitive(wave, wbcc):
    """mhd_u agrees with mhd_w_bcc: m = d v, E = e + d v^2/2 + B^2/2."""
    wdata, _ = wbcc
    udata, _, _ = read_bin(os.path.join(wave, "bin", f"{BASENAME}.mhd_u.{LAST}.bin"))
    assert list(udata) == ["dens", "mom1", "mom2", "mom3", "ener"]
    w = {k: v.astype(np.float64) for k, v in wdata.items()}
    d = w["dens"]
    assert np.array_equal(udata["dens"], wdata["dens"])
    for n, v in zip(["mom1", "mom2", "mom3"], ["velx", "vely", "velz"]):
        assert_close(udata[n], d * w[v], np.max(np.abs(udata[n])), 1e-6, n)
    ener = (w["eint"] + 0.5 * d * (w["velx"]**2 + w["vely"]**2 + w["velz"]**2)
            + 0.5 * (w["bcc1"]**2 + w["bcc2"]**2 + w["bcc3"]**2))
    assert_close(udata["ener"], ener, np.max(ener), 1e-6, "ener")


@pytest.mark.parametrize("var", ["mhd_jz", "mhd_j2", "mhd_bmag", "mhd_divb",
                                 "mhd_wz", "mhd_w2"])
def test_derived_matches_numpy(wave, wbcc, var):
    """Each derived variable agrees with the same quantity computed in numpy from the
    primitives and cell-centered field in the same dump (periodic mesh, so the
    neighbors of edge cells come from np.roll)."""
    wdata, _ = wbcc
    out, _, cycle = read_bin(os.path.join(wave, "bin", f"{BASENAME}.{var}.{LAST}.bin"))
    assert cycle == 10
    assert len(out) == 1
    value = next(iter(out.values()))
    w = {k: v.astype(np.float64) for k, v in wdata.items()}
    dx1, dx2, dx3 = cell_widths(wave)

    def curl(fx, fy, fz):
        return (ddx(fz, 1, dx2) - ddx(fy, 0, dx3),
                ddx(fx, 0, dx3) - ddx(fz, 2, dx1),
                ddx(fy, 2, dx1) - ddx(fx, 1, dx2))

    if var == "mhd_jz":
        expect = ddx(w["bcc2"], 2, dx1) - ddx(w["bcc1"], 1, dx2)
    elif var == "mhd_j2":
        j = curl(w["bcc1"], w["bcc2"], w["bcc3"])
        expect = j[0]**2 + j[1]**2 + j[2]**2
    elif var == "mhd_bmag":
        expect = np.sqrt(w["bcc1"]**2 + w["bcc2"]**2 + w["bcc3"]**2)
    elif var == "mhd_wz":
        expect = ddx(w["vely"], 2, dx1) - ddx(w["velx"], 1, dx2)
    elif var == "mhd_w2":
        o = curl(w["velx"], w["vely"], w["velz"])
        expect = o[0]**2 + o[1]**2 + o[2]**2
    elif var == "mhd_divb":
        # computed from the face fields, which are divergence-free to roundoff
        assert_close(value, 0.0, 1.0, 1e-10, var)
        return
    # The inputs are stored as float, which gives errors up to ~2e-6 of the maximum
    # (measured); allow 10 times that. A wrong component, sign or factor of 2 in a
    # kernel gives errors of order the maximum itself.
    scale = np.max(np.abs(expect))
    assert scale > 0, f"{var} is trivially zero"
    assert_close(value, expect, scale, 2e-5, var)


# ---------------------------------------------------------------------------------------
# restart


def test_restart_reproduces_run(launch, wave, tmp_path):
    """Restarting from the cycle-5 rst file and running to cycle 10 gives bit-identical
    dumps and history rows."""
    rst = os.path.join(wave, "rst", f"{BASENAME}.00001.rst")
    check_run(run_athena(launch, tmp_path, ["-r", rst]))
    for var in ["mhd_w_bcc", "mhd_u", "mhd_jz", "mhd_w2"]:
        fname = os.path.join("bin", f"{BASENAME}.{var}.{LAST}.bin")
        new, ntime, ncycle = read_bin(os.path.join(tmp_path, fname))
        old, otime, ocycle = read_bin(os.path.join(wave, fname))
        assert (ncycle, ntime) == (ocycle, otime), f"{fname}: time or cycle differ"
        for k in old:
            assert np.array_equal(new[k], old[k]), f"{fname}: {k} differs after restart"
    vtk = os.path.join("vtk", f"{BASENAME}.mhd_w_bcc.{LAST}.vtk")
    with open(os.path.join(tmp_path, vtk), "rb") as f1, \
         open(os.path.join(wave, vtk), "rb") as f2:
        assert f1.read() == f2.read(), "vtk file differs after restart"
    old = athena_read.hst(os.path.join(wave, f"{BASENAME}.mhd.hst"))
    new = athena_read.hst(os.path.join(tmp_path, f"{BASENAME}.mhd.hst"))
    nrow = len(new["time"])
    assert nrow >= 5
    for label in old:
        assert np.array_equal(new[label], old[label][-nrow:]), f"history {label}"


# ---------------------------------------------------------------------------------------
# event log


def test_event_log_records_floors(launch, tmp_path):
    """With a density floor above the wave's minimum density, the log gets one row per
    cycle with a positive density-floor count."""
    check_run(run_athena(launch, tmp_path,
                         ["-i", INPUT_FILE, "time/nlim=3", "mhd/dfloor=0.99"]))
    with open(os.path.join(tmp_path, f"{BASENAME}.log")) as f:
        lines = f.read().splitlines()
    assert lines[0].startswith("# Athena event counter data")
    header = lines[1].lstrip("# ").split()
    assert header[:2] == ["cycle", "eos_dfloor"]
    rows = [[int(x) for x in line.split()] for line in lines[2:]]
    assert rows, "no event rows written"
    assert all(len(r) == len(header) for r in rows)
    assert [r[0] for r in rows] == sorted(r[0] for r in rows)
    assert all(r[1] > 0 for r in rows), "density floor was never applied"


def test_event_log_quiet_run(wave):
    """With no events, the log holds only its header."""
    with open(os.path.join(wave, f"{BASENAME}.log")) as f:
        lines = f.read().splitlines()
    assert len(lines) == 2 and lines[0].startswith("# Athena event counter data")


# ---------------------------------------------------------------------------------------
# invalid output variables


# a 2D PDF block, appended to the input to test its second variable
PDF2_BLOCK = """
<output16>
file_type  = pdf
variable   = mhd_w_d
variable_2 = {}
dcycle     = 5
bin_min    = 0.9
bin_max    = 1.1
nbin       = 4
bin2_min   = 0.1
bin2_max   = 1.0
nbin2      = 4
"""


@pytest.mark.parametrize("variable, variable_2, message", [
    ("mhd_bogus", None,
     "Variable 'mhd_bogus' in block 'output4' in input file is not a valid choice"),
    ("mhd_w_bcc", "bogus_2",
     "Variable 'bogus_2' in block 'output16' in input file is not a valid choice"),
    ("hydro_w", None, "no Hydro object has been constructed"),
    ("mhd_t", None, "no DynGRMHD object has been constructed"),
], ids=["bad_name", "bad_variable_2", "missing_module", "missing_requirement"])
def test_invalid_variable(launch, tmp_path, variable, variable_2, message):
    """Bad variable names fail before the run starts, with the right message."""
    input_file = INPUT_FILE
    if variable_2 is not None:
        input_file = os.path.join(tmp_path, "pdf2.athinput")
        with open(INPUT_FILE) as f, open(input_file, "w") as g:
            g.write(f.read() + PDF2_BLOCK.format(variable_2))
    args = ["-i", input_file, "time/nlim=0", "output4/variable=" + variable]
    proc = run_athena(launch, tmp_path, args)
    assert proc.returncode != 0, "run should have failed"
    assert message in proc.stdout, proc.stdout
