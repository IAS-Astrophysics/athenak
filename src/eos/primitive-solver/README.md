# Transition EOS: settings per table

Below the hand-off density the transition EOS replaces the NSE table by the EIR
(electrons, ions, radiation, with E_B carried by RHINE). For a smooth hand-off the EIR
should contain the same physics as the table it joins. Terms the table lacks are switches.
All keys go in the `<mhd>` block (`<hydro>` for pure hydro runs).

## Defaults

| key | default | meaning |
|---|---|---|
| `eir_coulomb_thermal` | `false` | `false`: static Wigner-Seitz lattice energy, -0.9 Gamma T per ion, as in all tables we know. `true`: full OCP fit with its thermal part |
| `eir_excitation` | `true` | heavy-nucleus excitation energy E* = (X_h/k_a) T (T + d/sqrt(A)) exp(-d/(sqrt(A) T)) per baryon |
| `eir_exc_k_a`, `eir_exc_d` | `5.7`, `11.9` | excitation constants, calibrated to winvn partition functions in NSE |
| `eir_nucleon_C` | `0` | free-neutron mean field, energy density C n_n^2/2 and U_n = C n_n [MeV fm^3] |
| `nuclear_mass_{vol,surf,coul,sym,ssym,cdif}` | see `nuclear_mass.hpp` | heavy-nucleus mass formula of m(X) |

The mass-formula defaults are a joint fit to WinNet heavy-nucleus averages (winvn masses,
AME + FRDM) and the DD2 hand-off with the DD2 settings below. DD2, SFHo and SFHx use the
same FRDM masses, so the defaults hold for all three. Do not change them per table unless
the table uses a different mass model.

## Per-table overrides

DD2 (CompOSE HS(DD2), or Hempel's DD2 table from stellarcollapse.org)

    eir_excitation = false
    eir_nucleon_C  = -569

SFHo (CompOSE or stellarcollapse.org)

    eir_excitation = false
    eir_nucleon_C  = -683

BLh (use the repaired export `BLh_mufix_compofix`, not the raw CompOSE #293 table)

    eir_excitation = false
    eir_nucleon_C  = -680

SRO tables (sroeos with its NSE stage) need no overrides. The NSE stage has the winvn
excitation, Fermi-Dirac nucleons without a mean field, and its own dU field.

## Residual hand-off mismatch

H = E_B(table) - m(X) at the hand-off edge (1e11 g/cc), median over T = 0.1-0.6 MeV, in
MeV per baryon, with the settings above. Negative H cools matter crossing the hand-off.

| table | Ye 0.1 | Ye 0.2 | Ye 0.3 | Ye 0.35 |
|---|---|---|---|---|
| DD2, SFHo | -0.008 | -0.017 | -0.028 | -0.035 |
| BLh | -0.022 | -0.043 | -0.031 | -0.008 |
| SRO | -0.012 | -0.024 | -0.036 | -0.040 |

What is left is shell structure that the smooth mass formula cannot follow (the dip near
Ye 0.35), plus one property per table that no setting removes.

- BLh below 0.05 fm^-3 is HS(TM1), whose nuclei have Geng et al. RMF masses. Its
  neutron-rich nuclei are about 0.05 MeV per nucleon more bound than FRDM.
- The SRO NSE species list stops early on the neutron-rich side (Kr up to A = 108,
  Se up to 103), so at Ye 0.1-0.3 it cannot form the N = 82 nuclei of the other tables.

## Table conversion notes

- Hempel's stellarcollapse.org tables omit the electron rest mass Ye m_e in the energy.
  Add it when converting, or E_B at the hand-off is off by 0.03-0.25 MeV per baryon.
- CompOSE BLh (#293) stores the average nucleus under quadruple index 1, has no cs2,
  and its neutron chemical potential is offset by -1.566 MeV. The repaired export fixes
  the chemical potentials and the composition.
- The neutrino rates receive dU = U_n - U_p. The EIR adds its C n_n only when the table
  has a `dU` field, so tables without one give dU = 0 on both sides of the hand-off.
