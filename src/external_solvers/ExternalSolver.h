/*
 * MRChem, a numerical real-space code for molecular electronic structure
 * calculations within the self-consistent field (SCF) approximations of quantum
 * chemistry (Hartree-Fock and Density Functional Theory).
 * Copyright (C) 2023 Stig Rune Jensen, Luca Frediani, Peter Wind and contributors.
 *
 * This file is part of MRChem.
 *
 * MRChem is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * MRChem is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with MRChem.  If not, see <https://www.gnu.org/licenses/>.
 *
 * For information on the complete list of contributors to MRChem, see:
 * <https://mrchem.readthedocs.io/>
 */

#pragma once

#include <vector>

#include "mrchem.h"
#include "chemistry/chemistry_utils.h"
#include "qmfunctions/Orbital.h"
#include "qmoperators/two_electron/FockBuilder.h"

// using PoissonOperator = mrcpp::PoissonOperator;

namespace mrchem {

class FockBuilder;

class ExternalSolver {
public:
    ExternalSolver(FockBuilder &F, Nuclei &nucs, double prec);
    virtual ~ExternalSolver() = default;

    double get_energy() { return this->energy; }
    double get_nuclear_energy() const { return this->E_nn; }
    // void set_precision(double p){this->prec=p;}
    bool is_real() const { return this->real; }
    void set_real(bool real) { this->real = real; }

    void set_integrals(OrbitalVector &Phi);
    std::shared_ptr<ComplexMatrix> get_one_body_integrals() { return this->one_body_integrals; }
    std::shared_ptr<ComplexTensorR4> get_two_body_integrals() { return this->two_body_integrals; }
    std::shared_ptr<ComplexMatrix> get_one_rdm() { return this->one_rdm; }
    std::shared_ptr<ComplexTensorR4> get_two_rdm() { return this->two_rdm; }
    std::shared_ptr<ComplexMatrix> get_basis_change() { return this->basis_change; }
    /** @brief U_dE2(m,j,k,l) = sum_a basis_change(m,a) * two_rdm(a,j,k,l); available after calculate_helmholtz_coefficients() */
    std::shared_ptr<ComplexTensorR4> get_U_dE2() { return this->U_dE2; }
    std::shared_ptr<ComplexMatrix> get_lagrange_multipliers() { return this->lag_coeff; }
    std::shared_ptr<DoubleVector> get_helmholtz_coefficients() { return this->helm_coeff; }

    /** @brief Real parts of the diagonals of the Lagrange multipliers and the 1-RDM in the working orbital basis (before
     * the 1-RDM is diagonalized), saved by prepare_orbital_update() on the master for the output; empty on the other workers */
    const DoubleVector &get_lagrange_multiplier_diagonal() const { return this->lag_diag; }
    const DoubleVector &get_occupation_diagonal() const { return this->rdm_diag; }

    virtual void optimize() = 0;

    void calculate_lagrange_multipliers();
    void diagonalize_1rdm();
    void calculate_helmholtz_coefficients();
    /** @brief Dense post-processing for the orbital update on the master, results on all workers
     *
     * The master computes the Lagrange multipliers, diagonalizes the 1-RDM and computes the Helmholtz
     * coefficients and U_dE2; one_rdm, lag_coeff, basis_change and helm_coeff are then broadcast;
     * U_dE2 is valid on the master only (empty on the other workers).
     * MPI: collective over the worker communicator. Only the master needs the RDMs and integrals. */
    void prepare_orbital_update();

protected:
    FockBuilder F{};
    Nuclei nucs{};
    double prec{};
    double energy{};
    double E_nn{};
    bool real{true};  ///< real integrals and RDMs (stored as complex with zero imaginary part)
    double imag_threshold{1.0e-10};  ///< integrals with larger imaginary parts switch to the complex mode

    std::shared_ptr<ComplexMatrix> one_body_integrals{};
    std::shared_ptr<ComplexTensorR4> two_body_integrals{};
    std::shared_ptr<ComplexMatrix> one_rdm{};
    std::shared_ptr<ComplexTensorR4> two_rdm{};
    std::shared_ptr<ComplexMatrix> lag_coeff{};
    std::shared_ptr<DoubleVector> helm_coeff{};
    std::shared_ptr<ComplexMatrix> basis_change{};
    DoubleVector lag_diag{};                  ///< real part of diag(lag_coeff) in the working basis, for the output
    DoubleVector rdm_diag{};                  ///< real part of diag(one_rdm) in the working basis, for the output
    std::shared_ptr<ComplexTensorR4> U_dE2{}; ///< basis_change * two_rdm, computed once per orbital update

    void set_one_body_integrals(OrbitalVector &Phi, MomentumOperator &P, NuclearOperator &V);
    void set_two_body_integrals(OrbitalVector &Phi);

    virtual void calculate_rdms() = 0;
};

} // namespace mrchem