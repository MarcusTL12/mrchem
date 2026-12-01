:orphan:

----------------
User output file
----------------


Lagrangian (DMRG-CASSCF) calculations
-------------------------------------

The Lagrangian orbital optimization prints a parameter block, then one line per cycle in the same convergence table as
the SCF (``Total energy``, ``Update`` and the orbital residual), and a final block with the Lagrangian energy, the
natural occupations and the bond dimension reached. The orbital residual of cycle 0 is a placeholder (the norm of a
vector of ones); it is measured before the Löwdin step and the localization. The print level adds details:

* ``print_level = 1``: the energy of every cycle (electronic, nuclear, total, update), the site order, the basic DMRG
  lines (sweep energies, bond dimensions) and the memory use.
* ``print_level = 2``: the DMRG sweep timings, the table of the working orbitals (node count, Lagrange multiplier,
  occupation, residual; the multiplier is ``-`` in the last cycle) and the timings of the phases of a cycle (integrals,
  DMRG, orbital update).
* ``print_level = 3``: the table of the pair loop of the two-electron orbital update (pairs, workers, imbalance, times).

The JSON output has a ``lag_calculation`` record instead of ``scf_calculation`` (see ``schema_output.json``); the
``properties`` record holds ``lagrangian_energy`` and ``natural_occupations`` instead of ``scf_energy`` and
``orbital_energies``.
