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

#include "lagrangian_utils.h"

#include <iomanip>
#include <limits>
#include <memory>

#include <MRCPP/Parallel>
#include <MRCPP/Printer>
#include <MRCPP/Timer>

#include "qmfunctions/Orbital.h"
#include "qmfunctions/density_utils.h"
#include "qmoperators/two_electron/two_electron_utils.h"
#include "utils/mpi_bcast.h"
#include "utils/print_utils.h"

namespace mrchem {
namespace lagrangian {

namespace {

/** @brief Block size B (number of target orbitals m per block) used when `block_size` <= 0
 *
 * Same style as `calc_2elintegrals`: L / sqrt(14 W) clamped to 2...16 (W = number of workers), at most L.
 */
int default_block_size(int L, int W) {
    const int B = static_cast<int>(L / std::sqrt(14.0 * W));
    return std::min(L, std::min(16, std::max(2, B)));
}

/** @brief Contribution of one pair potential g = g_jl to the targets m0 <= m < m1 (loop order alpha: orbitals combined first)
 *
 * target[m] += g * (sum_k c1(m,k) phi_k)               (j == l, or real orbitals with the (l,j) term folded into c1)
 * target[m] += conj(g) * (sum_k c2(m,k) phi_k)         (complex orbitals, l != j: the (l,j) term, g_lj = conj(g_jl))
 *
 * @param u1, u2: U_dE2(m,j,k,l) and U_dE2(m,l,k,j), stored as u[m + L*k]
 * @param denom: 1-RDM diagonal per target, 0 means "skip this target"
 */
void add_pair_contribution(double prec,
                           bool real_orbitals,
                           int j,
                           int l,
                           Orbital &g,
                           std::vector<Orbital> &Phi_loc,
                           const ComplexDouble *u1,
                           const ComplexDouble *u2,
                           const std::vector<ComplexDouble> &denom,
                           int m0,
                           int m1,
                           mrcpp::CompFunctionVector &target) {
    const int L = Phi_loc.size();
    auto coeff_ = [real_orbitals](ComplexDouble c) { return real_orbitals ? ComplexDouble(c.real(), 0.0) : c; };
    std::vector<ComplexDouble> c1(L), c2(L);
    std::vector<mrcpp::CompFunction<3>> inp(Phi_loc.begin(), Phi_loc.end()); // shallow copies for linear_combination
    for (int m = m0; m < m1; m++) {
        if (denom[m] == ComplexDouble(0.0, 0.0)) continue;
        const bool second = (l != j and not real_orbitals); // complex: separate (l,j) term
        for (int k = 0; k < L; k++) {
            ComplexDouble u = u1[m + L * k];
            if (l != j and real_orbitals) u += u2[m + L * k]; // real orbitals: g_lj = g_jl, one shared product
            c1[k] = coeff_(2.0 * u / denom[m]);
            if (second) c2[k] = coeff_(2.0 * u2[m + L * k] / denom[m]);
        }
        Orbital chi, term;
        mrcpp::linear_combination(chi, c1, inp, prec);
        mrcpp::multiply(term, g, chi, prec);
        target[m].add(1.0, term);
        term.free();
        chi.free();
        if (second) {
            mrcpp::linear_combination(chi, c2, inp, prec);
            mrcpp::multiply(term, g, chi, prec, false, false, true); // conjugate is applied on g (first argument)
            target[m].add(1.0, term);
            term.free();
            chi.free();
        }
    }
}

/** @brief u1(m,k) = U_dE2(m,j,k,l) and u2(m,k) = U_dE2(m,l,k,j) of one pair, stored as u[m + L*k], u2 = u1 + L*L */
void pair_slice(const ComplexTensorR4 &U_dE2, int j, int l, ComplexDouble *u1) {
    const int L = U_dE2.dimension(0);
    ComplexDouble *u2 = u1 + L * L;
    for (int k = 0; k < L; k++)
        for (int m = 0; m < L; m++) {
            u1[m + L * k] = U_dE2(m, j, k, l);
            u2[m + L * k] = U_dE2(m, l, k, j);
        }
}

} // namespace

void update_two_body(double prec, double threshold, bool real_orbitals, OrbitalVector &orbitals, const ComplexMatrix &one_rdm, const ComplexTensorR4 &U_dE2, OrbitalVector &new_Phi, int block_size) {
    // Pair-distributed update. MPI: collective over the worker communicator. The orbitals are distributed (orbital i lives
    // on rank i % wrk_size); the pairs (j<=l) are distributed round-robin and their potentials are kept; the targets m are
    // handled in blocks of B: the partial sums of a block go through the bank and are added up by the owner of m in a fixed
    // rank order (reproducible for a given number of ranks). One worker (also np=2: 1 worker + 1 bank): one block, no bank,
    // the potentials are freed after use and new_Phi is the accumulator.
    const int L = orbitals.size();
    const int me = mrcpp::mpi::wrk_rank;
    const int P = mrcpp::mpi::wrk_size;
    std::vector<ComplexDouble> denom(L, ComplexDouble(0.0, 0.0)); // 0: the target is skipped
    for (int m = 0; m < L; m++)
        if (std::abs(one_rdm(m, m)) > threshold) denom[m] = one_rdm(m, m);

    // Computing total density to use for screening potential computations (collective)
    Density rho;
    density::compute(prec, rho, orbitals, DensityType::Total);
    if (not real_orbitals) make_density_complex(rho); // complex orbitals: the precision steering needs a complex tree

    // 0. pair list (j <= l) with max |U_dE2|; decided by the master so that all workers agree
    DoubleVector max_u = DoubleVector::Zero(L * L);
    if (me == 0) {
        for (int j = 0; j < L; j++)
            for (int l = j; l < L; l++) {
                double mc = 0.0;
                for (int k = 0; k < L; k++)
                    for (int m = 0; m < L; m++) mc = std::max(mc, std::max(std::abs(U_dE2(m, j, k, l)), std::abs(U_dE2(m, l, k, j))));
                max_u(j * L + l) = mc;
            }
    }
    mpi_utils::bcast(max_u);
    struct MyPair {
        int j, l;
    };
    std::vector<std::vector<MyPair>> all_pairs(P); // round-robin over the pair list, the same on every rank (replicated data)
    int ip = 0;
    for (int j = 0; j < L; j++)
        for (int l = j; l < L; l++)
            if (max_u(j * L + l) >= 1.0e-16) {
                all_pairs[ip % P].push_back({j, l});
                ip++;
            }
    const std::vector<MyPair> &my_pairs = all_pairs[me];

    // 0b. U_dE2 lives on the master only. P > 1: each worker receives the slices of its own pairs (2*L*L numbers per pair).
    //     P == 1: the slice of a pair is read from U_dE2 when it is needed.
    const int slice = 2 * L * L;
    std::vector<ComplexDouble> my_U;
    if (P > 1) {
        // MPI counts are int: the same check on all ranks (L > about 180 orbitals)
        if (2LL * slice * ip > std::numeric_limits<int>::max()) MSG_ABORT("Two-body update: U_dE2 is too large for one MPI_Scatterv (" << L << " orbitals)");
        IntVector counts(P);
        for (int r = 0; r < P; r++) counts(r) = slice * static_cast<int>(all_pairs[r].size());
        std::vector<ComplexDouble> send;
        if (me == 0) {
            send.resize(static_cast<size_t>(slice) * ip);
            size_t pos = 0;
            for (int r = 0; r < P; r++)
                for (auto &pr : all_pairs[r]) {
                    pair_slice(U_dE2, pr.j, pr.l, send.data() + pos);
                    pos += slice;
                }
        }
        mpi_utils::scatterv(send, counts, my_U);
    }
    std::vector<ComplexDouble> one_slice(P == 1 ? slice : 0);

    // 1. all orbitals on every worker
    std::vector<Orbital> Phi_loc = fetch_all_orbitals(orbitals);

    // 2. blocks of B targets (the same boundaries on all workers); one block for one worker
    const int B = (P == 1) ? L : (block_size > 0) ? std::min(block_size, L) : default_block_size(L, P);
    std::unique_ptr<mrcpp::BankAccount> AccBank; // collective
    if (P > 1) AccBank = std::make_unique<mrcpp::BankAccount>();
    int num_skipped = 0;
    mrcpp::Timer t_pot(false), t_prod(false), t_red(false); // potentials / products / reduction (diagnostics)
    std::vector<Orbital> g(my_pairs.size());                // pair potentials: made in the first block, kept for the later blocks
    std::vector<char> skip(my_pairs.size(), 0);
    for (int m0 = 0; m0 < L; m0 += B) {
        const int m1 = std::min(L, m0 + B);
        mrcpp::CompFunctionVector Acc_loc(P > 1 ? L : 0);
        mrcpp::CompFunctionVector &Acc = (P == 1) ? static_cast<mrcpp::CompFunctionVector &>(new_Phi) : Acc_loc;
        for (size_t p = 0; p < my_pairs.size(); p++) {
            const auto &pr = my_pairs[p];
            if (m0 == 0) {
                t_pot.resume();
                g[p] = Phi_loc[pr.j].paramCopy(true);
                if (ij_r12(prec / max_u(pr.j * L + pr.l), rho, Phi_loc[pr.j], Phi_loc[pr.l], g[p])) {
                    skip[p] = 1;
                    num_skipped++;
                }
                t_pot.stop();
            }
            if (not skip[p]) {
                t_prod.resume();
                const ComplexDouble *u1 = (P == 1) ? one_slice.data() : my_U.data() + p * slice;
                if (P == 1) pair_slice(U_dE2, pr.j, pr.l, one_slice.data());
                add_pair_contribution(prec, real_orbitals, pr.j, pr.l, g[p], Phi_loc, u1, u1 + L * L, denom, m0, m1, Acc);
                t_prod.stop();
            }
            if (m1 == L) g[p].free(); // last block
        }
        if (P == 1) continue;
        t_red.resume();

        // which worker has a partial sum for which target of this block (from the actual results; one collective)
        IntVector has_part = IntVector::Zero(L * P);
        for (int m = m0; m < m1; m++) has_part(m + L * me) = (Acc[m].getNNodes() > 0) ? 1 : 0;
        mrcpp::mpi::allreduce_vector(has_part, mrcpp::mpi::comm_wrk);

        // send the partial sums of foreign targets to the bank, owners add them up in rank order
        for (int m = m0; m < m1; m++) {
            if (has_part(m + L * me) and not mrcpp::mpi::my_func(m)) {
                AccBank->put_func(m + L * me, Acc[m]);
                Acc[m].free();
            }
        }
        for (int m = m0; m < m1; m++) {
            if (not mrcpp::mpi::my_func(m)) continue;
            for (int r = 0; r < P; r++) {
                if (not has_part(m + L * r)) continue;
                if (r == me) {
                    new_Phi[m].add(1.0, Acc[m]);
                } else {
                    Orbital f;
                    AccBank->get_func(m + L * r, f, 1);
                    new_Phi[m].add(1.0, f);
                    f.free();
                }
            }
            Acc[m].free();
            if (not mrcpp::mpi::my_func(new_Phi[m])) MSG_ABORT("Two-body update: the sum for orbital " << m << " is not on its owner"); // add() takes over the rank of its argument
        }
        AccBank->clear(); // collective: frees the bank memory of this block and acts as the block barrier
        t_red.stop();
    }
    {
        DoubleVector t = DoubleVector::Zero(3 * P); // seconds per worker: potentials, products, reduction
        t.segment(3 * me, 3) << t_pot.elapsed(), t_prod.elapsed(), t_red.elapsed();
        mrcpp::mpi::allreduce_vector(t, mrcpp::mpi::comm_wrk); // collective
        const char *name[3] = {"Potentials", "Products", "Reduction"};
        if (mrcpp::Printer::getPrintLevel() >= 3) {
            mrcpp::print::header(3, "Orbital update: two-electron");
            print_utils::text(3, "Pairs / workers", std::to_string(ip) + " / " + std::to_string(P));
            print_utils::text(3, "Block size / blocks", std::to_string(B) + " / " + std::to_string((L + B - 1) / B));
            mrcpp::print::separator(3, '-');
            println(3, " Time per worker (sec)           min          mean           max");
            for (int i = 0; i < 3; i++) {
                DoubleVector ti(P);
                for (int r = 0; r < P; r++) ti(r) = t(3 * r + i);
                std::stringstream o_row;
                o_row << " " << std::left << std::setw(25) << name[i] << std::right << std::scientific << std::setprecision(3) << std::setw(14) << ti.minCoeff() << std::setw(14) << ti.mean()
                      << std::setw(14) << ti.maxCoeff();
                println(3, o_row.str());
            }
            mrcpp::print::separator(3, '=', 2);
        }
    }
    IntVector skipped = IntVector::Constant(1, num_skipped);
    mrcpp::mpi::allreduce_vector(skipped, mrcpp::mpi::comm_wrk); // collective
    if (me == 0 and skipped(0) > 0) println(2, " Skipped " << skipped(0) << " orbital pairs");
}

} // namespace lagrangian
} // namespace mrchem
