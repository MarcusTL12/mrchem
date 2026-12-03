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

#include "catch2/catch_all.hpp"

#include <cmath>
#include <random>

#include <MRCPP/MWFunctions>

#include "qmfunctions/Orbital.h"
#include "qmfunctions/density_utils.h"
#include "qmfunctions/orbital_utils.h"
#include "qmoperators/two_electron/two_electron_utils.h"
#include "scf_solver/lagrangian_utils.h"

using namespace mrchem;

namespace lagrangian_update_tests {

namespace {
/** Serial oracle: the two-body update as a plain loop over all (j,l,k,m), products first, no triangle, no folding. */
void oracle_two_body(double prec, double threshold, bool real_orbitals, OrbitalVector &orbitals, const ComplexMatrix &one_rdm, const ComplexTensorR4 &U_dE2, OrbitalVector &new_Phi) {
    const int L = orbitals.size();
    auto coeff = [real_orbitals](ComplexDouble c) { return real_orbitals ? ComplexDouble(c.real(), 0.0) : c; };
    Density rho;
    density::compute(prec, rho, orbitals, DensityType::Total);
    if (not real_orbitals) make_density_complex(rho);
    for (int j = 0; j < L; j++) {
        for (int l = 0; l < L; l++) {
            double max_coef = 0.0;
            for (int k = 0; k < L; k++)
                for (int m = 0; m < L; m++) max_coef = std::max(max_coef, std::abs(U_dE2(m, j, k, l)));
            if (max_coef < 1.0e-16) continue;
            Orbital g_jl = orbitals[j].paramCopy(true);
            if (ij_r12(prec / max_coef, rho, orbitals[j], orbitals[l], g_jl)) continue;
            for (int k = 0; k < L; k++) {
                Orbital state;
                mrcpp::multiply(state, g_jl, orbitals[k], prec);
                for (int m = 0; m < L; m++) {
                    if (std::abs(one_rdm(m, m)) <= threshold) continue;
                    new_Phi[m].add(coeff(2.0 * U_dE2(m, j, k, l) / one_rdm(m, m)), state);
                }
                state.free();
            }
            g_jl.free();
        }
    }
}

/** L Gaussians with different widths and centres; complex mode: times exp(i (k_x x + k_y y)) with orbital-dependent wave vector. */
OrbitalVector make_orbitals(int L, bool complex) {
    OrbitalVector Phi;
    for (int i = 0; i < L; i++) {
        const double a = 1.0 + 0.4 * i;
        const double x0 = 0.3 * i - 0.3;
        const double kx = 0.5 + 0.2 * i, ky = 0.3 - 0.1 * i;
        Orbital phi(SPIN::Paired);
        if (complex) {
            std::function<ComplexDouble(const mrcpp::Coord<3> &)> f = [=](const mrcpp::Coord<3> &r) -> ComplexDouble {
                const double g = std::exp(-a * ((r[0] - x0) * (r[0] - x0) + r[1] * r[1] + r[2] * r[2]));
                return g * std::exp(ComplexDouble(0.0, kx * r[0] + ky * r[1]));
            };
            mrcpp::project_cplx(phi, f, 1.0e-4);
        } else {
            std::function<double(const mrcpp::Coord<3> &)> f = [=](const mrcpp::Coord<3> &r) -> double { return std::exp(-a * ((r[0] - x0) * (r[0] - x0) + r[1] * r[1] + r[2] * r[2])); };
            mrcpp::project(phi, f, 1.0e-4);
        }
        Phi.push_back(phi);
    }
    return Phi;
}

/** Orbital-wise copy of Phi: the update accumulates into it. */
OrbitalVector copy_of(const OrbitalVector &Phi) {
    OrbitalVector N;
    for (int m = 0; m < Phi.size(); m++) {
        Orbital p;
        mrcpp::deep_copy(p, Phi[m]);
        N.push_back(p);
    }
    return N;
}

/** Compare the distributed update with the oracle and the block sizes with each other.
 *
 * MPI: collective, all workers run the same sequence. Compared at the worker level (orbitals are replicated here).
 * skip_pair: U_dE2 is zero for the pair (0,1), whose potential must not be made.
 */
void check_update(int L, bool complex, bool skip_pair) {
    const double prec = 1.0e-4;
    if (mrcpp::mpi::is_bank) return;

    OrbitalVector Phi = make_orbitals(L, complex);
    std::mt19937 gen(7);
    std::normal_distribution<double> d(0.0, 1.0);
    ComplexTensorR4 U_dE2(L, L, L, L);
    for (int a = 0; a < L; a++)
        for (int b = 0; b < L; b++)
            for (int c = 0; c < L; c++)
                for (int e = 0; e < L; e++) {
                    const double re = d(gen), im = d(gen);
                    U_dE2(a, b, c, e) = ComplexDouble(re, complex ? im : 0.0);
                    if (skip_pair and ((b == 0 and e == 1) or (b == 1 and e == 0))) U_dE2(a, b, c, e) = 0.0;
                }
    ComplexMatrix one_rdm = ComplexMatrix::Identity(L, L) * 1.5;

    OrbitalVector ref = copy_of(Phi);
    OrbitalVector test = copy_of(Phi);
    oracle_two_body(prec, 1.0e-10, not complex, Phi, one_rdm, U_dE2, ref);
    lagrangian::update_two_body(prec, 1.0e-10, not complex, Phi, one_rdm, U_dE2, test);
    // the block size only changes the grouping of the work: every target gets the same terms in the same order
    OrbitalVector test_b1 = copy_of(Phi);
    OrbitalVector test_bL = copy_of(Phi);
    lagrangian::update_two_body(prec, 1.0e-10, not complex, Phi, one_rdm, U_dE2, test_b1, 1);
    lagrangian::update_two_body(prec, 1.0e-10, not complex, Phi, one_rdm, U_dE2, test_bL, L);

    for (int m = 0; m < L; m++) {
        // distributed path: only the owner of m receives the sum
        if (mrcpp::mpi::wrk_size > 1 and not mrcpp::mpi::my_func(m)) continue;
        Orbital diff;
        mrcpp::add(diff, 1.0, ref[m], -1.0, test[m], -1.0);
        INFO("orbital " << m);
        // the oracle multiplies first and sums all pairs; the update combines the orbitals first: relative difference of the order of the precision (measured: <= 2e-5)
        CHECK(diff.norm() < prec * ref[m].norm());
        CHECK(ref[m].norm() > 1.0e-3);
        Orbital d1, dL;
        mrcpp::add(d1, 1.0, test[m], -1.0, test_b1[m], -1.0);
        mrcpp::add(dL, 1.0, test[m], -1.0, test_bL[m], -1.0);
        CHECK(d1.norm() == 0.0);
        CHECK(dL.norm() == 0.0);
    }
}
} // namespace

TEST_CASE("Lagrangian two-body update vs serial oracle", "[lagrangian_update]") {
    check_update(3, false, false);
}

TEST_CASE("Lagrangian two-body update, complex orbitals", "[lagrangian_update]") {
    check_update(3, true, false);
}

TEST_CASE("Lagrangian two-body update, skipped pair", "[lagrangian_update]") {
    check_update(3, false, true);
    check_update(3, true, true);
}

// fewer pairs than workers at np >= 3: some ranks have no pair at all
TEST_CASE("Lagrangian two-body update, empty ranks", "[lagrangian_update]") {
    check_update(1, false, false);
    check_update(2, true, false);
}

} // namespace lagrangian_update_tests
