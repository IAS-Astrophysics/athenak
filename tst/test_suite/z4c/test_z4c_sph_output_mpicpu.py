"""
MPI consistency test for the SphericalSurface (file_type = sph) output.
Writes the cycle 0 data of a boosted puncture on a statically refined mesh with 1 and
with 4 MPI ranks and checks that the sph/*.vtk files are identical byte for byte. At
cycle 0 the field data do not depend on the domain decomposition, so this isolates the
output path: the gather of the points owned by each rank and the ordering of the writes.
Each rank owns several MeshBlocks on different refinement levels.
A second case centers the surfaces on a compact object tracker with an offset.
"""

# Modules
import glob
import os
import re
import shutil
import struct
import pytest
import test_suite.testutils as testutils

input_file = "inputs/z4c_sph_output.athinput"
_nranks = 4

# position of the compact object tracker and offset of the surfaces from it, used in
# the center_tracker case. All are exact in binary, so their sums are exact as well.
_co_pos = (0.25, -0.5, 0.125)
_offset = (0.5, 0.25, -0.375)


def arguments(tracked):
    """Assemble arguments for run command"""
    args = []
    if tracked:
        args += [
            "z4c/co_0_x=" + repr(_co_pos[0]),
            "z4c/co_0_y=" + repr(_co_pos[1]),
            "z4c/co_0_z=" + repr(_co_pos[2]),
        ]
        for out in ["output1", "output2"]:
            args += [
                out + "/center_tracker=0",
                out + "/xc=" + repr(_offset[0]),
                out + "/yc=" + repr(_offset[1]),
                out + "/zc=" + repr(_offset[2]),
            ]
    return args


def read_files(dirname):
    """Return {file name: content} for all sph files in dirname"""
    files = sorted(glob.glob(os.path.join(dirname, "*.vtk")))
    data = {}
    for f in files:
        with open(f, "rb") as fh:
            data[os.path.basename(f)] = fh.read()
    return data


def header_center(content):
    """Return the (xc, yc, zc) written in the header of an sph file"""
    header = content.split(b"\n")[1].decode()
    center = []
    for c in ["xc", "yc", "zc"]:
        match = re.search(r"\b" + c + r"=(\S+)", header)
        assert match, f"No {c}= in sph header '{header}'"
        center.append(float(match.group(1)))
    return center


def lapse_values(content):
    """Return the lapse on all points of a z4c_alpha sph file"""
    npoints = int(re.search(rb"POINTS (\d+) float", content).group(1))
    pos = content.index(b"LOOKUP_TABLE default\n", content.index(b"SCALARS z4c_alpha"))
    pos += len(b"LOOKUP_TABLE default\n")
    end = pos + 4 * npoints
    return struct.unpack(">" + str(npoints) + "f", content[pos:end])


def remove_outputs():
    """Remove the sph files and the compact object tracker file"""
    shutil.rmtree("sph", ignore_errors=True)
    for f in glob.glob("z4c_sph.co_*.txt"):
        os.remove(f)


def run_and_compare(tracked):
    """Write the sph files with 1 and N ranks and compare them"""
    shutil.rmtree("sph", ignore_errors=True)
    testutils.run(input_file, arguments(tracked))
    serial = read_files("sph")
    shutil.rmtree("sph", ignore_errors=True)
    testutils.mpi_run(input_file, arguments(tracked), threads=_nranks)
    parallel = read_files("sph")

    # one file for each of the two output blocks, possibly more if the final output
    # is written in addition to the initial one
    assert len(serial) >= 2, f"Expected sph files, found {sorted(serial)}"
    assert sorted(serial) == sorted(parallel), (
        f"1 rank wrote {sorted(serial)}, {_nranks} ranks wrote {sorted(parallel)}"
    )
    for name in serial:
        if serial[name] != parallel[name]:
            pytest.fail(f"{name} differs between 1 and {_nranks} MPI ranks")

    # a point that no rank owns is written as zero, which would be identical on 1 and
    # N ranks, so also check that every point carries data
    alpha_files = [name for name in serial if "z4c_alpha" in name]
    assert alpha_files, f"No z4c_alpha sph file in {sorted(serial)}"
    for name in alpha_files:
        lapse = lapse_values(serial[name])
        if min(lapse) <= 0.0:
            pytest.fail(f"{name} has points without data (lapse <= 0)")

    expected = [0.0, 0.0, 0.0]
    if tracked:
        expected = [p + o for p, o in zip(_co_pos, _offset)]
    for name in serial:
        center = header_center(serial[name])
        if center != pytest.approx(expected, abs=1e-14):
            pytest.fail(f"{name} is centered on {center}, expected {expected}")


def test_fixed_center():
    """Surfaces with a fixed center at the origin."""
    try:
        run_and_compare(tracked=False)
    finally:
        remove_outputs()
        testutils.cleanup()


def test_tracked_center():
    """Surfaces centered on compact object tracker 0 with an offset."""
    try:
        run_and_compare(tracked=True)
    finally:
        remove_outputs()
        testutils.cleanup()
