# Transition EOS: settings per table

Below the hand-off density the transition EOS replaces the NSE table by the EIR
(electrons, ions, radiation, with E_B carried by RHINE). For a smooth hand-off the EIR
should contain the same physics as the table it joins. Terms the table lacks are switches.
All keys go in the `<mhd>` block.

## Composition scalars

`nscalars = 6`: s0..s5 = Ye, Xn, Xp, Xa, Xh and Y_h = Xh/Ah, the heavy nuclei per
baryon. Y_h is advected instead of Ah, so mixing keeps the number-weighted Ah = Xh/Y_h
of the heavy nuclei. Ah is derived where needed and clamped to [1, 300]. The atmosphere
defaults are free nucleons with Ye = 0.5 and Y_h = 0. Old parfiles with
`s5_atmosphere = 1` (Ah) fail the atmosphere check: delete that line.

## Defaults

| key | default | meaning |
|---|---|---|
| `eir_coulomb_thermal` | `false` | `false`: static Wigner-Seitz lattice energy, -0.9 Gamma T per ion, as in all tables we know. `true`: full OCP fit with its thermal part |
| `eir_excitation` | `true` | heavy-nucleus excitation energy E* = (X_h/k_a) T (T + d/sqrt(A)) exp(-d/(sqrt(A) T)) per baryon |
| `eir_exc_k_a`, `eir_exc_d` | `5.7`, `11.9` | excitation constants, calibrated to winvn partition functions in NSE |
| `eir_nucleon_C`, `eir_nucleon_C_np` | `0`, `0` | nucleon mean field, energy density C (n_n^2 + n_p^2)/2 + C_np n_n n_p, so U_n = C n_n + C_np n_p and U_p = C n_p + C_np n_n [MeV fm^3] |
| `nuclear_mass_{vol,surf,coul,sym,ssym,cdif}` | see `nuclear_mass.hpp` | heavy-nucleus mass formula of m(X) |

The mass-formula defaults are an unbiased joint fit to WinNet heavy-nucleus averages
(winvn masses, AME + FRDM) and the DD2 hand-off, made with excitation off and a
neutron-only mean field C = -569. The n-p mean field below moves the hand-off energy by
less than 1e-4 MeV per baryon, so the fit still holds. DD2, SFHo and SFHx use the
same FRDM masses, so the defaults hold for all three. Do not change them per table unless
the table uses a different mass model.

## Per-table overrides

DD2 (CompOSE HS(DD2), or Hempel's DD2 table from stellarcollapse.org)

    eir_excitation   = false
    eir_nucleon_C    = -579
    eir_nucleon_C_np = -1593

SFHo (CompOSE or stellarcollapse.org)

    eir_excitation   = false
    eir_nucleon_C    = -699
    eir_nucleon_C_np = -1300

BLh (use the repaired export `BLh_mufix_compofix`, not the raw CompOSE #293 table)

    eir_excitation = false
    eir_nucleon_C  = -680

The BLh value was fitted to a neutron-only mean field. It now also acts on free protons
(U_p = C n_p); C_np has not been fitted for BLh.

SRO tables (sroeos with its NSE stage) need no overrides. The NSE stage has the winvn
excitation, Fermi-Dirac nucleons without a mean field, and its own dU field.

The mean-field coefficients are fits of U_n and U_p to the tables' own chemical
potentials at n_b < 3e-4 fm^-3.

## Residual hand-off mismatch

H = E_B(table) - m(X) at the hand-off edge (1e11 g/cc), median over T = 0.1-0.6 MeV, in
MeV per baryon, with the settings above. Negative H cools matter crossing the hand-off.

| table | Ye 0.1 | Ye 0.2 | Ye 0.3 | Ye 0.35 |
|---|---|---|---|---|
| DD2, SFHo | -0.008 | -0.017 | -0.028 | -0.035 |
| BLh | -0.022 | -0.043 | -0.031 | -0.008 |
| SRO | -0.008 | -0.017 | -0.027 | -0.041 |

What is left is shell structure that the smooth mass formula cannot follow (the dip near
Ye 0.35), plus one property per table that no setting removes.

- BLh below 0.05 fm^-3 is HS(TM1), whose nuclei have Geng et al. RMF masses. Its
  neutron-rich nuclei are about 0.05 MeV per nucleon more bound than FRDM.
- SRO tables built before 2026-12-21 have an NSE species list that stops early on the
  neutron-rich side (Kr up to A = 108). Their hand-off is 0.003-0.009 MeV per baryon
  more negative at Ye 0.1-0.3. The SRO row above is for the rebuilt tables (7851 nuclides).

## Table conversion notes

- Hempel's stellarcollapse.org tables omit the electron rest mass Ye m_e in the energy.
  Add it when converting, or E_B at the hand-off is off by 0.03-0.25 MeV per baryon.
- CompOSE BLh (#293) stores the average nucleus under quadruple index 1, has no cs2,
  and its neutron chemical potential is offset by -1.566 MeV. The repaired export fixes
  the chemical potentials and the composition.
- Hempel's stellarcollapse.org tables have no dU and freeze the composition below
  T = 0.102 MeV, where about 10% of the stored mu_p - mu_n do not follow the table's own
  free energy (up to 50 MeV off). Convert them with the dU from the CompOSE micro file
  and with the chemical potentials below 0.102 MeV rebuilt from the free energy.
- The CompOSE HS(DD2) micro file leaves the Coulomb term out of U_p wherever the free
  proton fraction is below about 1e-12. The DD2 chemical potentials contain it.
- SRO tables built before the NSE Coulomb fix (2026-12-21) miss the same term in mu_p and
  dU in the NSE region (n_b below about 1e-3 fm^-3). In the rebuilt tables the EIR dU
  matches the table dU to 0.016 MeV up to the hand-off.

## Neutrino rates

The rates receive dU = U_n - U_p, the non-relativistic potentials that include the
Coulomb shift of mu_p from the extra electron a proton brings (L = -0.3 (e^2/a_e)
sum_i Y_i Z_i^(5/3) / Ye, about -0.15 MeV at 1e11 g/cc). The EIR returns
(C - C_np)(n_n - n_p) - L, and only when the table has a `dU` field, so tables without
one give dU = 0 on both sides of the hand-off. Free protons carry no Coulomb energy of
their own, in the EIR as in the tables.

Keep `<bns_nurates>/use_dm_eff = false`. Its effective-mass difference pairs with a
vector-only dU (Hempel 2015). The dU above already contains it, and m*_n - m*_p =
m_n - m_p in DD2 and SFHo anyway. For Skyrme tables (SRO) the Landau mass is kinetic
and must not enter there.
