--------------------------
MCSCF (DMRG-CASSCF) input
--------------------------

MRChem can optimize multiwavelet orbitals for a multiconfigurational wave
function (MCSCF). A CI solver computes the energy and the one- and two-body
reduced density matrices in the space of the active orbitals, and MRChem
updates the orbitals from them (Lagrangian orbital optimization). The only CI
solver for now is the density matrix renormalization group (DMRG) of the
ChemTensor library, available when MRChem is configured with
``./setup --chemtensor``. All electrons are active.

Worked input
------------

LiH with six active orbitals, starting from the GTO orbitals of an ORCA
Hartree-Fock calculation in ``initial_guess/`` (see below)::

    world_prec = 1.0e-4
    world_unit = bohr

    WaveFunction {
      method = dmrg
    }

    Molecule {
    $coords
    Li 0.0 0.0 0.0
    H  0.0 0.0 3.015
    $end
    }

    MCSCF {
      n_orbitals = 6
      localize = true
    }

    CISolver {
      max_bond_dim = 1000
      max_sweeps = 6
    }

    Properties {
      dipole_moment = true
      quadrupole_moment = true
    }

Method selection
----------------

``WaveFunction { method = mcscf }`` (alias ``casscf``) selects the MCSCF; the CI
solver then comes from ``CISolver { method }`` (default ``dmrg``). This is the
analogue of ``method = dft`` with a ``DFT { }`` section.
``WaveFunction { method = dmrg }`` (aliases ``dmrg-casscf``, ``chemtensor``) is
a shorthand for ``mcscf`` with the DMRG solver. The ``SCF`` and ``Response``
input sections are not used with these methods.

``MCSCF { n_orbitals }`` is required: the number of active spatial orbitals, at
least half the number of electrons, and at least 2 with the DMRG solver.
``MCSCF { run = false }`` stops after the initial guess.

Convergence is checked as in the SCF: on the largest orbital residual (the norm
of the orbital update of a cycle, ``MCSCF { orbital_thrs }``, default ``10 *
world_prec``) and on the change of the total energy between cycles (``MCSCF {
energy_thrs }``, default off). A negative threshold switches its criterion off;
the calculation converges when every active criterion is met, within ``MCSCF {
max_iter }`` cycles (default 100). A cycle is one CI solution followed by an
orbital update, and convergence is checked from the second cycle on, so a
calculation needs ``max_iter`` of at least 2 to converge. The orbital residual
enters the dipole and quadrupole moments to first order (see below for how to
get a more accurate solution). A calculation that does not converge
(for instance when the residual stalls above ``orbital_thrs``) ends with
``success = false``, without properties and written orbitals, as in the SCF.

The orbital update is accelerated with KAIN (``MCSCF { kain }``, default 5 as in
the SCF; 0 switches it off). The orbital residual cannot drop below a floor set
by the precision, about 1 to 5 times ``world_prec``; past that floor KAIN updates
are erratic and can throw the orbitals far off. The default ``orbital_thrs``
lies only a little above the floor. When a more accurate solution is needed (for
instance for the moments), tighten ``world_prec`` together with ``orbital_thrs``
rather than ``orbital_thrs`` alone.

With ``MCSCF { localize = true }`` the orbitals are localized (Foster-Boys) before
the first cycle, after the orbital updates of the first two cycles, and every
``MCSCF { rotation }`` cycles if that is positive (as ``SCF { rotation }``). With
a positive ``rotation`` the CI solver starts from scratch after each
localization. The KAIN history is cleared after each localization.

CI solver
---------

The ``CISolver`` section sets the DMRG parameters: the maximum bond dimension
``max_bond_dim``, the number of sweeps ``max_sweeps``, the Lanczos iterations
``max_lanczos_iter``, the truncation tolerance ``split_tol``, the seed of the
random start MPS ``mps_seed``, and the order of the orbitals in the DMRG chain
``site_order`` (by default the Fiedler order with ``localize = true`` and the input order otherwise). See
:doc:`user_ref`.

Initial guess
-------------

The guess orbitals are GTO molecular orbitals, read from the files
``Files { guess_basis, guess_gto_p }`` (default ``initial_guess/mrchem.bas`` and
``initial_guess/mrchem.mop``) and projected with ``MCSCF { guess_prec }``
(default ``world_prec``). The first ``n_orbitals`` MOs are used, so the files must
contain the virtual orbitals as well. They are made from a restricted ORCA
calculation (Hartree-Fock or CASSCF) with the same geometry and unit::

    orca_2json name.gbw
    python tools/initial_guess/from_orca.py name.json all
    mv mrchem.bas mrchem.mop initial_guess/

Written orbitals and properties
-------------------------------

After the last cycle the orbitals are rotated to natural orbitals, with the
natural occupations as orbital occupations. If the calculation converged,
``MCSCF { write_orbitals = true }`` writes them to
``<path_orbitals>/phi_p_scf_idx_<i>``; they can be read as an ``mw`` initial
guess. The natural occupations are printed and written to
``properties.natural_occupations`` of the output JSON.

``Properties { dipole_moment, quadrupole_moment }`` are computed from the natural
orbitals of a converged calculation, each weighted by its occupation (with
``run = false``: from the guess determinant).

Not available with MCSCF
------------------------

The input is rejected when an MCSCF method is combined with any of:

+-------------------------------------------+------------------------------------------+
| Setting                                   | Reason                                   |
+===========================================+==========================================+
| ``DFT { functionals }``                   | no exchange-correlation functional       |
+-------------------------------------------+------------------------------------------+
| ``WaveFunction { restricted = false }``,  | closed-shell singlet only                |
| ``Molecule { multiplicity }`` not 1      |                                          |
+-------------------------------------------+------------------------------------------+
| ``WaveFunction { relativity }``,          | not in the MCSCF Fock operator           |
| ``WaveFunction { environment }``,         |                                          |
| ``ExternalFields``, ``Pseudopotential``   |                                          |
+-------------------------------------------+------------------------------------------+
| ``GeometryOptimizer { run = true }``      | no nuclear gradients                     |
+-------------------------------------------+------------------------------------------+
| ``Properties`` other than dipole and      | no response or other properties for      |
| quadrupole moments                        | MCSCF                                    |
+-------------------------------------------+------------------------------------------+

Renamed keywords
----------------

Inputs of earlier development versions of the MCSCF code are rejected; the
new names are:

+--------------------------------------------+-------------------------------------------+
| Old                                        | New                                       |
+============================================+===========================================+
| ``Lagrangian { }``                         | ``MCSCF { }``, with                       |
|                                            | ``WaveFunction { method = mcscf }`` or    |
|                                            | ``dmrg``                                  |
+--------------------------------------------+-------------------------------------------+
| ``ExternalSolver { }``                     | ``CISolver { }``                          |
+--------------------------------------------+-------------------------------------------+
| ``ExternalSolver { method = chemtensor }`` | ``CISolver { method = dmrg }``            |
+--------------------------------------------+-------------------------------------------+
| ``ExternalSolver { num_sweeps }``          | ``CISolver { max_sweeps }``               |
+--------------------------------------------+-------------------------------------------+
| ``ExternalSolver { max_vdim }``            | ``CISolver { max_bond_dim }``             |
+--------------------------------------------+-------------------------------------------+
| ``ExternalSolver { maxiter_lanczos }``     | ``CISolver { max_lanczos_iter }``         |
+--------------------------------------------+-------------------------------------------+
| ``ExternalSolver { tol_split }``           | ``CISolver { split_tol }``                |
+--------------------------------------------+-------------------------------------------+
| ``SCF { guess_prec }``                     | ``MCSCF { guess_prec }``                  |
+--------------------------------------------+-------------------------------------------+
| ``Lagrangian { write_checkpoint,           | removed                                   |
| path_checkpoint }``,                       |                                           |
| ``ExternalSolver { site_order_source }``   |                                           |
+--------------------------------------------+-------------------------------------------+

In the output JSON the record ``lag_calculation.lag_solver`` is now
``mcscf_calculation.mcscf_solver`` and ``properties.lagrangian_energy`` is
``properties.mcscf_energy`` (see :doc:`user_out`).
