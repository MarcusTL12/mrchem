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

#include "MRCPP/MWOperators"
#include "MRCPP/Printer"
#include "MRCPP/Timer"

#include "ExternalSolver.h"
#include "qmfunctions/orbital_utils.h"
#include "qmoperators/one_electron/MomentumOperator.h"
#include "qmoperators/one_electron/NuclearOperator.h"
#include "qmoperators/qmoperator_utils.h"
#include "qmoperators/two_electron/two_electron_utils.h"
#include "utils/mpi_bcast.h"

namespace mrchem {

class FockBuilder;
// class PoissonOperator;

ExternalSolver::ExternalSolver(FockBuilder &F, Nuclei &nucs, double prec, int Ne, int multiplicity){
    this->F = F;
    this->nucs = nucs;
    this->prec = prec;
    this->Ne = Ne;
    this->multiplicity = multiplicity;
}

// Only the master runs optimize(); the other workers wait in sleepy_barrier() (low CPU use).
// Output: one block, the solver's own lines (also raw lines of an external library) between header and footer.
void ExternalSolver::solve() {
    mrcpp::Timer t_solve;
    mrcpp::print::header(1, "CI solver: " + name());
    if (mrcpp::mpi::wrk_rank == 0) optimize();
    mpi_utils::sleepy_barrier();
    mpi_utils::bcast(this->energy);
    mpi_utils::bcast(this->energy_electronic);
    mpi_utils::bcast(this->restarted);
    bcast_results();
    mrcpp::print::footer(1, t_solve, 2);
}


/** @brief Calculates and stores the one- and two-electron integrals for given orbitals
 *
 * @param Phi: Vector of orbitals
 *
 * Calculates the one- and two-electron integrals for the orbitals in Phi, and stores them
 * in the class members one_body_integrals and two_body_integrals.
 *
 */

void ExternalSolver::set_integrals(OrbitalVector &Phi) {
    this->F.setup(this->prec);
    // operators
    MomentumOperator P = this->F.momentum();
    NuclearOperator V = *(this->F.getNuclearOperator());
    
    // set the one- and two-body integrals (the two-body integrals print their own block)
    mrcpp::Timer t_1e;
    mrcpp::print::header(2, "One-electron integrals");
    ExternalSolver::set_one_body_integrals(Phi, P, V);
    mrcpp::print::footer(2, t_1e, 2);
    ExternalSolver::set_two_body_integrals(Phi);

    // set nuclear repulsion energy
    this->E_nn = chemistry::compute_nuclear_repulsion(this->nucs);

    // switch to the complex mode if the integrals are not real
    if (this->real) {
        // the two-body integrals exist on the master only: it decides, all workers follow (collective)
        double max_imag = 0.0;
        if (mrcpp::mpi::wrk_rank == 0) {
            max_imag = std::max(this->one_body_integrals->imag().cwiseAbs().maxCoeff(),
                                Eigen::Tensor<double, 0>(this->two_body_integrals->imag().abs().maximum())());
        }
        mpi_utils::bcast(max_imag);
        if (max_imag > this->imag_threshold) {
            println(0, "Complex integrals (max imaginary part " << max_imag << "): switching to complex mode");
            this->real = false;
        }
    }
}

// Private

// TODO: change 'NuclearOperator' to 'RankZeroOperator'
void ExternalSolver::set_one_body_integrals(OrbitalVector &Phi, MomentumOperator &P, NuclearOperator &V) {
    ComplexMatrix h = qmoperator::calc_kinetic_matrix(P, Phi, Phi) + V(Phi, Phi);
    // enforce hermiticity (broken at the level of the MW precision)
    this->one_body_integrals = std::make_shared<ComplexMatrix>(0.5 * (h + h.adjoint()));
}

void ExternalSolver::set_two_body_integrals(OrbitalVector &Phi) {
    ComplexTensorR4 g = calc_2elintegrals(this->prec, Phi); // collective; the tensor is valid on the master only
    if (mrcpp::mpi::wrk_rank != 0) {
        this->two_body_integrals = std::make_shared<ComplexTensorR4>();
        return;
    }
    // enforce v_ijkl = conj(v_klij) (physicist's notation, broken at the level of the MW precision)
    Eigen::array<int, 4> swap_pairs = {2, 3, 0, 1};
    this->two_body_integrals = std::make_shared<ComplexTensorR4>(0.5 * (g + g.shuffle(swap_pairs).conjugate()));
}

void ExternalSolver::prepare_orbital_update() {
    if (mrcpp::mpi::wrk_rank == 0) {
        calculate_lagrange_multipliers();
        // output only: the diagonals in the working basis (diagonalize_1rdm overwrites both matrices with the natural basis)
        this->lag_diag = this->lag_coeff->real().diagonal();
        this->rdm_diag = this->one_rdm->real().diagonal();
        diagonalize_1rdm();
        calculate_helmholtz_coefficients();
    } else {
        // the other workers only receive the results
        if (!this->one_rdm) this->one_rdm = std::make_shared<ComplexMatrix>();
        if (!this->lag_coeff) this->lag_coeff = std::make_shared<ComplexMatrix>();
        if (!this->basis_change) this->basis_change = std::make_shared<ComplexMatrix>();
        if (!this->helm_coeff) this->helm_coeff = std::make_shared<DoubleVector>();
        // U_dE2 (L^4) stays on the master; the pair update scatters the slices each worker needs
        if (!this->U_dE2) this->U_dE2 = std::make_shared<ComplexTensorR4>();
    }
    mpi_utils::bcast(*this->one_rdm);
    mpi_utils::bcast(*this->lag_coeff);
    mpi_utils::bcast(*this->basis_change);
    mpi_utils::bcast(*this->helm_coeff);
}

void ExternalSolver::calculate_lagrange_multipliers(){
    const int L = this->one_body_integrals->rows();
    ComplexMatrix lag_coeff = ComplexMatrix::Zero(L, L);

    // one-body contributions: sum_j one_rdm(n, j) * h(m, j)
    lag_coeff += (*this->one_rdm) * (*this->one_body_integrals).transpose();

    // two-body contributions: 2 * sum_jkl two_rdm(n, j, k, l) * g(m, j, k, l)
    for (int n = 0; n < L; n++)
        for (int m = 0; m < L; m++)
            for (int j = 0; j < L; j++)
                for (int k = 0; k < L; k++)
                    for (int l = 0; l < L; l++)
                        lag_coeff(n, m) += 2.0 * (*this->two_rdm)(n, j, k, l) * (*this->two_body_integrals)(m, j, k, l);
    
    this->lag_coeff = std::make_shared<ComplexMatrix>(lag_coeff);
}

void ExternalSolver::diagonalize_1rdm(){
    const int L = this->one_rdm->rows();
    // NOTE: I need to calculate lag_coeff before starting with the basis change!
    if(!this->lag_coeff)
        MSG_ABORT("Lagrange multipliers matrix must be defined before the change of basis.");
        
    if (!this->basis_change)
        this->basis_change = std::make_shared<ComplexMatrix>(ComplexMatrix::Identity(L, L));

    // diagonalize the one-body RDM: in the real mode with the real solver. Otherwise Hermitian solver
    ComplexMatrix eigvecs;
    DoubleVector eigvals;
    if (this->real) {
        Eigen::SelfAdjointEigenSolver<DoubleMatrix> solver(this->one_rdm->real());
        if (solver.info() != Eigen::Success)
            MSG_ABORT("Diagonalization of one-body RDM failed");
        eigvecs = solver.eigenvectors().cast<ComplexDouble>();
        eigvals = solver.eigenvalues();
    } else {
        Eigen::SelfAdjointEigenSolver<ComplexMatrix> solver(*this->one_rdm);
        if (solver.info() != Eigen::Success)
            MSG_ABORT("Diagonalization of one-body RDM failed");
        eigvecs = solver.eigenvectors();
        eigvals = solver.eigenvalues();
    }
    // reverse order (largest eigenvalue first)
    ComplexMatrix mat(L, L);
    for (int i = 0; i < L; i++)
        mat.col(i) = eigvecs.col(L - 1 - i);
    // U = mat^* .T so that U @ one_rdm @ U^† = diag(eig_val)
    *(this->basis_change) = mat.adjoint();

    // one-body rdm in new basis
    *this->one_rdm = ComplexMatrix::Zero(L, L);
    for (int i = 0; i < L; i++)
        (*this->one_rdm)(i, i) = eigvals(L - 1 - i);
    // one-body integral in new basis: with phi'_m = sum_i U(m,i) phi_i, h'(m,n) = <phi'_m|h|phi'_n> = (U^* h U^T)(m,n)
    *this->one_body_integrals = (*this->basis_change).conjugate() * (*this->one_body_integrals) * (*this->basis_change).transpose();
    // lagrange multipliers in the new basis
    *this->lag_coeff = (*this->basis_change) * (*this->lag_coeff) * (*this->basis_change).adjoint();
}

void ExternalSolver::calculate_helmholtz_coefficients() {
    const int L = this->one_body_integrals->rows();

    DoubleVector result(L);
    auto &U = *this->basis_change;
    auto &two_rdm = *this->two_rdm;
    auto &two_body_int = *this->two_body_integrals;

    // lag_coeff'(m,m)/one_rdm'(m,m) is unstable for small occupations: as in python, use
    // h'(m,m) + correction(m)/one_rdm'(m,m), with the two-body part of lag_coeff'(m,m)
    // correction(m) = 2 * sum_{a,b,jkl} U(m,a) * two_rdm(a,j,k,l) * g(b,j,k,l) * conj(U(m,b))
    // (one_body_integrals is already in the new basis, two_rdm and g are in the old one)
    this->U_dE2 = std::make_shared<ComplexTensorR4>(L, L, L, L); // sum_a U(m,a) * two_rdm(a,j,k,l)
    auto &U_dE2 = *this->U_dE2;
    ComplexTensorR4 U_g(L, L, L, L);    // sum_b conj(U(m,b)) * g(b,j,k,l)
    // as GEMMs on the column-major (L x L^3) views of the tensors (first index fastest)
    const int L3 = L * L * L;
    Eigen::Map<const ComplexMatrix> two_rdm_mat(two_rdm.data(), L, L3);
    Eigen::Map<const ComplexMatrix> g_mat(two_body_int.data(), L, L3);
    Eigen::Map<ComplexMatrix>(U_dE2.data(), L, L3).noalias() = U * two_rdm_mat;
    Eigen::Map<ComplexMatrix>(U_g.data(), L, L3).noalias() = U.conjugate() * g_mat;

    for (int m = 0; m < L; m++) {
        if (std::abs((*this->one_rdm)(m, m)) < 1e-10)
            MSG_ABORT("Division by zero in helmholtz_coefficients: occupation number too small");
        ComplexDouble correction = 0.0;
        for (int j = 0; j < L; j++)
            for (int k = 0; k < L; k++)
                for (int l = 0; l < L; l++)
                    correction += 2.0 * U_dE2(m, j, k, l) * U_g(m, j, k, l);
        result[m] = ((*this->one_body_integrals)(m, m) + correction / (*this->one_rdm)(m, m)).real();
    }

    this->helm_coeff = std::make_shared<DoubleVector>(result);
}

// std::vector<ComplexDouble> LagrangianSolver::calculate_helmholtz_coefficients() {
//     const int L = this->one_body_integrals->rows();

//     // 2 * np.einsum("mn, mi, ijkl, njkl -> m", U, U, two_rdm, two_body_int)
//     std::vector<ComplexDouble> correction(L, 0.0);
//     for (int m = 0; m < L; m++)
//         for (int n = 0; n < L; n++)
//             for (int i = 0; i < L; i++)
//                 for (int j = 0; j < L; j++)
//                     for (int k = 0; k < L; k++)
//                         for (int l = 0; l < L; l++)
//                             correction[m] += 2.0 
//                                 * (*this->change_basis)(m, n) 
//                                 * (*this->change_basis)(m, i)
//                                 * (*this->two_rdm)(i, j, k, l)
//                                 * (*this->two_body_integrals)(n, j, k, l);

//     std::vector<ComplexDouble> result(L);
//     for (int m = 0; m < L; m++) {
//         if (std::abs((*this->one_rdm)(m, m)) < 1e-10)
//             MSG_ABORT("Division by zero in helmholtz_coefficients: occupation number too small");
//         result[m] = (*this->one_body_integrals)(m, m) + correction[m] / (*this->one_rdm)(m, m);
//     }
//     this->helm_coeff = std::make_shared<ComplexMatrix>(result);
// }



} // namespace mrchem