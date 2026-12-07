:orphan:

----------------
User output file
----------------


Lagrangian MCSCF calculations
-----------------------------

The Lagrangian MCSCF orbital optimization alternates a CI solver for the active space (energy and 1-/2-RDMs) with an
orbital update. The CI solver is set in the ``CISolver`` input section; at present it is ChemTensor (two-site
DMRG). The output prints a parameter block (generic settings, then ``CI solver`` and its own settings), then one line
per cycle in the same convergence table as the SCF (``Total energy``, ``Update`` and the orbital residual), and a final
block with the Lagrangian energy, the natural occupations and the results of the CI solver (for ChemTensor: the bond
dimension reached). The orbital residual of cycle 0 is a placeholder (the norm of a vector of ones); it is measured
before the Löwdin step and the localization. The print level adds details:

* ``print_level = 1``: the energy of every cycle (electronic, nuclear, total, update), the CI solver's summary (for
  ChemTensor: the site order, sweep energies and bond dimensions) and the memory use.
* ``print_level = 2``: the CI solver's timings (ChemTensor: sweep timings), the table of the working orbitals (node
  count, Lagrange multiplier, occupation, residual; the multiplier is ``-`` in the last cycle) and the timings of the
  phases of a cycle (integrals, CI solver, orbital update).
* ``print_level = 3``: the table of the pair loop of the two-electron orbital update (pairs, workers, imbalance, times).

From print level 1 every cycle is a ``#``-framed section made of flat blocks (``=`` header and footer, never nested),
each printed only at the level of its content: ``One-electron integrals`` (level 2), ``Computing two electron
integrals`` (level 3), ``Site order (Fiedler)`` (ChemTensor with the Fiedler order, by default with ``localize = true``), ``CI solver: <name>``,
``Lagrangian energy``, the orbital table, ``Orbital update: two-electron`` (level 3), ``Applying Helmholtz
operators``, ``Orbital update`` (level 2), ``Cycle timings`` and ``Memory usage``. The ``CI solver`` block holds the
solver's own output unchanged (for ChemTensor its log lines, printed by the C library), then after a ``-`` line the
checks of the solver (level 3, for ChemTensor the MPO and RDM energies), and its wall time. With ``print_mpi = true``
the ChemTensor lines go to the terminal of the master instead of its per-rank file.

The JSON output has a ``mcscf_calculation`` record instead of ``scf_calculation`` (see ``schema_output.json``); the
``properties`` record holds ``mcscf_energy`` and ``natural_occupations`` instead of ``scf_energy`` and
``orbital_energies``. The ``mcscf_solver`` record has the generic data of the run (active orbitals, electrons, multiplicity,
complex switch) and a ``ci_solver`` record (``name`` and solver-specific ``details``; the solver is still set in the
``CISolver`` input section); every cycle has ``restarted`` and its own ``ci_solver`` record (for ChemTensor: the
site order and its cost). ``restarted`` is true when the CI problem changed (for ChemTensor only a new site order, not
other random starts); the KAIN history is then cleared, the cycle cannot count as converged, and the ``Lagrangian
energy`` block prints the line ``CI solver restarted``.
