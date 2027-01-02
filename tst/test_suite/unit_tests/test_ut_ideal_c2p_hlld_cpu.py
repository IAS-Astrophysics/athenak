"""
Unit tests for ideal-gas C2P entropy-floor guard and HLLD wave-fan branches.
"""

# Modules
import test_suite.testutils as testutils


def test_ideal_c2p_hlld():
    input_file = "inputs/ut_ideal_c2p_hlld.athinput"
    testutils.run(input_file)
