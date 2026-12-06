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

// This include must come first due to name clashes

extern "C" {
#include "aligned_memory.h"
#include "dmrg.h"
#include "gradient.h"
#include "hamiltonian.h"
#include "logging.h"
#include "mps.h"
#include "qnumber.h"
#include "rng.h"
}

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>

#include <MRCPP/Parallel>
#include <MRCPP/Printer>

#include "ChemTensorSolver.h"
#include "fiedler_utils.h"
#include "utils/mpi_bcast.h"
#include "utils/print_utils.h"

namespace mrchem {

ChemTensorSolver::ChemTensorSolver(OrbitalVector &Phi, FockBuilder &F, Nuclei &nucs, int Ne, int spin, json dict_chemtensor)
        : CISolver(F, nucs, dict_chemtensor["prec"], Ne, spin + 1) {
    this->qnum_sector = encode_quantum_number_pair(Ne, spin);

    this->max_vdim = dict_chemtensor["max_bond_dim"];
    this->num_sweeps = dict_chemtensor["max_sweeps"];
    this->maxiter_lanczos = dict_chemtensor["max_lanczos_iter"];
    this->tol_split = dict_chemtensor["split_tol"];
    this->start_from_previous_mps = dict_chemtensor["start_from_previous_mps"];
    this->site_order = dict_chemtensor["site_order"];
    if (this->site_order != "none" and this->site_order != "fiedler") MSG_ABORT("Unknown site_order: " << this->site_order);
    this->reorder_every_iter = dict_chemtensor["reorder_every_iter"];
    this->reorder_thrs = dict_chemtensor["reorder_thrs"];
    this->dmrg_threads = dict_chemtensor["dmrg_threads"];

    // ChemTensor logs to stdout from C: only the grand master prints, as much as the print level asks for
    // (level 0: nothing, 1: summary of the DMRG, 2 and above: with timings)
    const int plevel = mrcpp::Printer::getPrintLevel();
    ct_verbosity = !mrcpp::mpi::grand_master() or plevel < 1 ? CT_VERBOSITY_NONE : (plevel == 1 ? CT_VERBOSITY_BASIC : CT_VERBOSITY_TIMING);

    // seed of the random initial MPS: if negative, draw a random one
    int seed = dict_chemtensor["mps_seed"];
    if (seed < 0) {
        std::random_device rd;
        seed = std::uniform_int_distribution<int>(0, std::numeric_limits<int>::max())(rd);
    }
    // every worker must use the master's seed (collective: all workers construct the solver)
    mpi_utils::bcast(seed);
    this->mps_seed = seed;
}

void ChemTensorSolver::printParameters() const {
    dmrg_twosite_options defaults;
    dmrg_twosite_default_options(&defaults); // delta_en_tol is not an input keyword
    std::stringstream o_order;
    o_order << this->site_order;
    if (this->site_order == "none")
        o_order << " (input order)";
    else
        o_order << (this->reorder_every_iter ? " (checked every cycle)" : " (first cycle only)");
    std::stringstream o_split, o_tol;
    o_split << std::setprecision(5) << std::scientific << this->tol_split;
    o_tol << std::setprecision(5) << std::scientific << defaults.delta_en_tol;

    print_utils::text(0, "Max bond dimension ", std::to_string(this->max_vdim));
    print_utils::text(0, "Max sweeps         ", std::to_string(this->num_sweeps));
    print_utils::text(0, "Lanczos iterations ", std::to_string(this->maxiter_lanczos));
    print_utils::text(0, "Split tolerance    ", o_split.str());
    print_utils::text(0, "Initial MPS seed   ", std::to_string(this->mps_seed));
    print_utils::text(0, "Site order         ", o_order.str());
    print_utils::text(0, "Start MPS          ", this->start_from_previous_mps ? "Previous cycle" : "Random every cycle");
    print_utils::text(0, "DMRG energy tol.   ", o_tol.str());
}

ChemTensorSolver::~ChemTensorSolver() {
    if (this->tkin_tensor) {
        delete[] this->tkin_tensor->dim;
        delete this->tkin_tensor;
    }
    if (this->velec_tensor) {
        delete[] this->velec_tensor->dim;
        delete this->velec_tensor;
    }
    if (this->assembly) {
        delete_mpo_assembly(this->assembly);
        delete this->assembly;
    }
    if (this->psi) {
        delete_mps(this->psi);
        delete this->psi;
    }
}

void ChemTensorSolver::set_dense_tensors() {
    // free the tensors of the previous iteration (the data is owned by the row-major members)
    if (this->tkin_tensor) {
        delete[] this->tkin_tensor->dim;
        delete this->tkin_tensor;
    }
    if (this->velec_tensor) {
        delete[] this->velec_tensor->dim;
        delete this->velec_tensor;
    }

    // NOTE: the row-major copies must be members, since the dense tensors only point to their data,
    // which is read later in optimize(). In the real mode only the real parts are passed (real DMRG).
    // The integrals are written in chain order: R(s,t,..) = g(perm[s], perm[t], ..), row-major
    const int N = this->one_body_integrals->rows();
    const IntVector &p = this->perm;
    void *tkin_data, *velec_data;
    if (this->real) {
        auto h_rm = std::make_shared<RowMajorMatrixReal>(N, N);
        auto g_rm = std::make_shared<RowMajorTensorReal>(N, N, N, N);
        for (int s = 0; s < N; s++)
            for (int t = 0; t < N; t++) (*h_rm)(s, t) = (*this->one_body_integrals)(p(s), p(t)).real();
        fiedler::fill_rowmajor(*this->two_body_integrals, *g_rm, p);
        this->one_body_integrals_rowmajor_real = h_rm;
        this->two_body_integrals_rowmajor_real = g_rm;
        tkin_data = static_cast<void *>(this->one_body_integrals_rowmajor_real->data());
        velec_data = static_cast<void *>(this->two_body_integrals_rowmajor_real->data());
    } else {
        auto h_rm = std::make_shared<RowMajorMatrix>(N, N);
        auto g_rm = std::make_shared<RowMajorTensor>(N, N, N, N);
        for (int s = 0; s < N; s++)
            for (int t = 0; t < N; t++) (*h_rm)(s, t) = (*this->one_body_integrals)(p(s), p(t));
        fiedler::fill_rowmajor(*this->two_body_integrals, *g_rm, p);
        this->one_body_integrals_rowmajor = h_rm;
        this->two_body_integrals_rowmajor = g_rm;
        tkin_data = static_cast<void *>(this->one_body_integrals_rowmajor->data());
        velec_data = static_cast<void *>(this->two_body_integrals_rowmajor->data());
    }
    const auto dtype = this->real ? CT_DOUBLE_REAL : CT_DOUBLE_COMPLEX;
    const ct_long L = this->one_body_integrals->rows();

    this->tkin_tensor = new dense_tensor;
    this->tkin_tensor->data = tkin_data;
    this->tkin_tensor->dim = new ct_long[2]{L, L};
    this->tkin_tensor->dtype = dtype;
    this->tkin_tensor->ndim = 2;

    this->velec_tensor = new dense_tensor;
    this->velec_tensor->data = velec_data;
    this->velec_tensor->dim = new ct_long[4]{L, L, L, L};
    this->velec_tensor->dtype = dtype;
    this->velec_tensor->ndim = 4;
}

void ChemTensorSolver::set_integrals(OrbitalVector &Phi) {
    CISolver::set_integrals(Phi); // collective
    // the DMRG runs on the master only (solve()): only it needs the site order and the dense tensors
    if (mrcpp::mpi::wrk_rank == 0) {
        update_site_order();
        set_dense_tensors();
    }
}

void ChemTensorSolver::bcast_results() {
    mpi_utils::bcast(this->perm);
    mpi_utils::bcast(this->perm_cost);
}

int ChemTensorSolver::max_bond_dimension() const {
    int max_bond = 0;
    for (int d : this->bond_dimensions) max_bond = std::max(max_bond, d);
    return max_bond;
}

void ChemTensorSolver::printResults() const {
    print_utils::text(0, "Bond dimension reached", std::to_string(max_bond_dimension()), true);
}

nlohmann::json ChemTensorSolver::cycle_json() const {
    return {{"site_order", std::vector<int>(this->perm.data(), this->perm.data() + this->perm.size())}, {"site_order_cost", this->perm_cost}};
}

nlohmann::json ChemTensorSolver::run_json() const {
    // the bond dimensions exist on the master only (0 elsewhere; only the grand master writes the JSON)
    return {{"name", "chemtensor"}, {"details", {{"mps_seed", this->mps_seed}, {"bond_dimension_reached", max_bond_dimension()}}}};
}

/**
 * @brief Decide the order of the orbitals in the DMRG chain
 *
 * Uses the exchange matrix K of the current integrals. At the first call (or at every call, if reorder_every_iter)
 * the Fiedler order replaces the current one if its cost is lower by the factor (1 - reorder_thrs).
 * With site_order = none the order is never changed (identity).
 */
void ChemTensorSolver::update_site_order() {
    const int L = this->one_body_integrals->rows();
    bool first = false;
    if (this->perm.size() != L) {
        this->perm = IntVector::LinSpaced(L, 0, L - 1);
        first = true;
    }
    this->perm_changed = false;
    this->perm_cost = 0.0;
    if (this->site_order == "none") return;

    mrcpp::print::header(1, "Site order (Fiedler)");
    DoubleMatrix K = fiedler::exchange_matrix(*this->two_body_integrals);
    IntVector cand = fiedler::order(K, 10.0 * this->prec, this->perm);
    const double c_old = fiedler::cost(K, this->perm);
    const double c_new = fiedler::cost(K, cand);
    if ((first or this->reorder_every_iter) and c_new < (1.0 - this->reorder_thrs) * c_old) {
        this->perm = cand;
        this->perm_changed = true;
    }
    this->perm_cost = fiedler::cost(K, this->perm);

    std::stringstream o_perm;
    for (int s = 0; s < L; s++) o_perm << this->perm(s) << (s + 1 < L ? " " : "");
    print_utils::text(1, "Site order", o_perm.str());
    print_utils::scalar(1, "Site order cost", this->perm_cost, "", 6);
    if (mrcpp::Printer::getPrintLevel() >= 2) {
        print_utils::scalar(2, "Fiedler candidate cost", c_new, "", 6);
        const DoubleVector cuts = fiedler::bond_cuts(K, this->perm);
        if (cuts.size() > 0) {
            print_utils::scalar(2, "Total cut (sum K |ds|)", cuts.sum(), "", 6);
            print_utils::scalar(2, "Largest cut over bonds", cuts.maxCoeff(), "", 6);
        }
        double kmin = std::numeric_limits<double>::max();
        for (int i = 0; i < L; i++)
            for (int j = i + 1; j < L; j++)
                if (K(i, j) > 0.0) kmin = std::min(kmin, K(i, j));
        if (kmin < std::numeric_limits<double>::max()) print_utils::scalar(2, "Smallest nonzero K_ij", kmin, "", 6, true);
    }
    mrcpp::print::separator(1, '=', 2);
}

// The master borrows the threads of the workers on its node, when the input asks for it (dmrg_threads > 0);
// the thread count is restored before any collective.
void ChemTensorSolver::optimize() {
    if (!this->tkin_tensor || !this->velec_tensor) MSG_ABORT("Integrals not set.");
    this->restarted = this->perm_changed;
    const int nt = mrcpp_get_num_threads();
    const int nt_dmrg = (this->dmrg_threads > 0) ? this->dmrg_threads : nt;
    if (nt_dmrg != nt) {
        println(2, "DMRG threads: " << nt_dmrg << " (thread boost from " << nt << ")");
        mrcpp::set_max_threads(nt_dmrg);
    }

    // free the assembly of the previous iteration before building a new one
    if (this->assembly)
        delete_mpo_assembly(this->assembly);
    else
        this->assembly = new mpo_assembly{};

    mpo hamiltonian;
    // NOTE: optimized assembly (optimize = true) not implemented in chemtensor, and calculate_rdms
    // relies on the fixed coefficient layout of the non-optimized construction
    construct_spin_molecular_hamiltonian_mpo_assembly(this->tkin_tensor, this->velec_tensor, false, this->assembly);
    // this->assembly = std::make_shared<mpo_assembly>(assembly);

    mpo_from_assembly(this->assembly, &hamiltonian);
    if (!mpo_is_consistent(&hamiltonian)) MSG_ABORT("internal consistency check for Molecular Hamiltonian MPO failed");

    // run two-site DMRG (options)
    dmrg_twosite_options options;
    dmrg_twosite_default_options(&options);
    options.max_num_sweeps = this->num_sweeps;
    options.maxiter_lanczos = this->maxiter_lanczos;
    options.tol_split = this->tol_split;
    options.max_vdim = this->max_vdim;

    // EXPERIMENT (conv study): MCSCF_EXP_WARM ignores cold_start; MCSCF_EXP_PAIRED solves the other start (warm/cold) on a
    // scratch MPS after a localization and prints both; the main path is unchanged
    static const bool exp_warm = std::getenv("MCSCF_EXP_WARM") != nullptr;
    static const bool exp_paired = std::getenv("MCSCF_EXP_PAIRED") != nullptr;
    const bool can_warm = this->start_from_previous_mps && !this->perm_changed && this->psi && this->psi->a[0].dtype == hamiltonian.a[0].dtype;
    const bool warm = can_warm && (!this->cold_start || exp_warm);
    const bool paired = exp_paired && this->localized && can_warm;
    this->localized = false;
    double e_other = 0.0;
    int sw_other = 0;
    bool lim_other = false;
    if (paired) {
        mps scratch{};
        if (warm) {
            rng_state rng;
            seed_rng_state(this->mps_seed, &rng);
            construct_random_mps(hamiltonian.a[0].dtype, hamiltonian.nsites, hamiltonian.d, hamiltonian.qsite, this->qnum_sector, this->max_vdim, &rng, &scratch);
        } else {
            copy_mps(this->psi, &scratch);
        }
        dmrg_twosite_info inf{};
        if (dmrg_twosite(&hamiltonian, &options, &scratch, &inf) < 0) MSG_ABORT("'dmrg_twosite' failed internally (paired)");
        sw_other = inf.num_sweeps;
        e_other = inf.en_sweeps[sw_other - 1];
        const double ep = sw_other > 1 ? inf.en_sweeps[sw_other - 2] : 0.0;
        lim_other = sw_other >= options.max_num_sweeps and not(sw_other > 1 and std::abs(e_other - ep) / std::max(std::abs(e_other), 1.0) < options.delta_en_tol);
        delete_dmrg_twosite_info(&inf);
        delete_mps(&scratch);
    }

    // initial state vector as MPS
    // if requested, start from the MPS of the previous iteration (if any, and of the same data type
    // as the Hamiltonian: not the case after switching from real to complex), otherwise from a random one
    if (warm) {
        // nothing to do: dmrg_twosite uses this->psi as initial state
        println(2, "DMRG start: MPS of the previous cycle");
    } else {
        println(2, "DMRG start: random MPS");
        // free the MPS of the previous iteration before building a new one
        if (this->psi) {
            delete_mps(this->psi);
        } else {
            this->psi = new mps{};
        }

        rng_state rng;
        seed_rng_state(this->mps_seed, &rng);

        construct_random_mps(hamiltonian.a[0].dtype, hamiltonian.nsites, hamiltonian.d, hamiltonian.qsite, this->qnum_sector, this->max_vdim, &rng, this->psi);
        if (!mps_is_consistent(this->psi)) MSG_ABORT("internal MPS consistency check failed");
    }
    this->cold_start = false;

    dmrg_twosite_info info{};
    if (dmrg_twosite(&hamiltonian, &options, this->psi, &info) < 0) MSG_ABORT("'dmrg_twosite' failed internally");

    // the sweep energies are electronic energies (without E_nn); the DMRG stops early if the relative change is below delta_en_tol
    const int n_sweeps = info.num_sweeps;
    this->energy_electronic = info.en_sweeps[n_sweeps - 1];
    const double e_last = info.en_sweeps[n_sweeps - 1];
    const double e_prev = n_sweeps > 1 ? info.en_sweeps[n_sweeps - 2] : 0.0;
    const bool sweep_converged = n_sweeps > 1 and std::abs(e_last - e_prev) / std::max(std::abs(e_last), 1.0) < options.delta_en_tol;
    if (n_sweeps >= options.max_num_sweeps and not sweep_converged) println(0, " Warning: DMRG reached the sweep limit (" << n_sweeps << " sweeps); it may not be converged");
    if (paired) {
        const bool lim = n_sweeps >= options.max_num_sweeps and not sweep_converged;
        const double e_w = warm ? e_last : e_other, e_c = warm ? e_other : e_last;
        const int s_w = warm ? n_sweeps : sw_other, s_c = warm ? sw_other : n_sweeps;
        const bool l_w = warm ? lim : lim_other, l_c = warm ? lim_other : lim;
        println(0,
                std::setprecision(12) << "CONVEXP paired main=" << (warm ? "warm" : "cold") << " E_warm " << e_w << " sweeps " << s_w << " limit " << l_w << " E_cold " << e_c << " sweeps " << s_c
                                      << " limit " << l_c << " dE(warm-cold) " << std::setprecision(3) << e_w - e_c);
    }

    this->energy = e_last + (this->energy_correction ? this->E_nn : 0.0);
    delete_dmrg_twosite_info(&info);

    // calculate final bond dimensions
    this->bond_dimensions.assign(hamiltonian.nsites + 1, 0);
    for (int l = 0; l < hamiltonian.nsites + 1; l++) this->bond_dimensions[l] = mps_bond_dim(this->psi, l);

    // the MPO is rebuilt at every call (RDMs only need assembly and psi)
    delete_mpo(&hamiltonian);

    // calculate RDMs
    calculate_rdms();
    if (nt_dmrg != nt) mrcpp::set_max_threads(nt);
}

void ChemTensorSolver::calculate_rdms() {
    // number of orbitals
    const int N = this->psi->nsites;

    // energy average and gradients' coefficients (of the data type of the assembly: real in the real mode)
    std::complex<double> avr;
    std::vector<std::complex<double>> dcoeff(this->assembly->num_coeffs);
    if (this->assembly->dtype == CT_DOUBLE_REAL) {
        std::vector<double> dcoeff_real(this->assembly->num_coeffs);
        operator_average_coefficient_gradient(this->assembly, this->psi, this->psi, &avr, dcoeff_real.data());
        for (size_t i = 0; i < dcoeff_real.size(); i++) dcoeff[i] = dcoeff_real[i];
    } else {
        operator_average_coefficient_gradient(this->assembly, this->psi, this->psi, &avr, dcoeff.data());
    }

    // --- one-body RDM ---
    int c = 2;
    ComplexMatrix rdm1(N, N);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) rdm1(i, j) = dcoeff[c++];
    // symmetrize
    rdm1 = 0.5 * (rdm1 + rdm1.conjugate().transpose());
    this->one_rdm = std::make_shared<ComplexMatrix>(std::move(rdm1));

    // --- two-body RDM ---
    const int dim_g0 = (this->assembly->num_coeffs - c) / 2;

    // intermediate tensors
    ComplexTensorR4 dg0(N, N, N, N);
    ComplexTensorR4 dg1(N, N, N, N);
    dg0.setZero();
    dg1.setZero();
    int c0 = c;
    int c1 = c + dim_g0;
    for (int i = 0; i < N; i++)
        for (int j = i; j < N; j++)
            for (int k = 0; k < N; k++)
                for (int l = k; l < N; l++) {
                    dg0(i, j, k, l) = dcoeff[c0];
                    dg1(i, j, k, l) = dcoeff[c1];
                    c0++;
                    c1++;
                }

    // reconstruct two_body from dg0 and dg1
    ComplexTensorR4 rdm2(N, N, N, N);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int k = 0; k < N; k++)
                for (int l = 0; l < N; l++) rdm2(i, j, k, l) = 0.5 * (dg0(i, j, k, l) + dg0(j, i, l, k) - dg1(j, i, k, l) - dg1(i, j, l, k));

    // enforce hermiticity rdm2(i,j,k,l) = conj(rdm2(k,l,i,j)), with rdm2(i,j,k,l) = 1/2 <a+_i a+_j a_l a_k>
    ComplexTensorR4 rdm2_sym(N, N, N, N);
    Eigen::array<int, 4> swap_pairs = {2, 3, 0, 1};
    rdm2_sym = 0.5 * (rdm2 + rdm2.conjugate().shuffle(swap_pairs));

    // the RDMs are in chain order: bring them back to the order of the orbitals
    if (this->site_order != "none") {
        this->one_rdm = std::make_shared<ComplexMatrix>(fiedler::unpermute(*this->one_rdm, this->perm));
        rdm2_sym = fiedler::unpermute(rdm2_sym, this->perm);
    }

    // check: energy from the RDMs (in orbital order) against the one from the MPO (without E_nn)
    if (mrcpp::Printer::getPrintLevel() >= 3) {
        // in the real mode the MPO only has the real parts of the integrals, so use the same here
        const int L = this->one_body_integrals->rows();
        auto val = [this](ComplexDouble x) { return this->real ? ComplexDouble(x.real(), 0.0) : x; };
        ComplexDouble e_rdm = 0.0;
        for (int i = 0; i < L; i++)
            for (int j = 0; j < L; j++) e_rdm += val((*this->one_body_integrals)(i, j)) * val((*this->one_rdm)(i, j));
        for (int i = 0; i < L; i++)
            for (int j = 0; j < L; j++)
                for (int k = 0; k < L; k++)
                    for (int l = 0; l < L; l++) e_rdm += val((*this->two_body_integrals)(i, j, k, l)) * val(rdm2_sym(i, j, k, l));
        mrcpp::print::separator(3, '-');
        print_utils::scalar(3, "MPO energy (no E_nn)", avr.real(), "(au)", 12);
        print_utils::scalar(3, "RDM energy (no E_nn)", e_rdm.real(), "(au)", 12);
        print_utils::scalar(3, "RDM - MPO energy", e_rdm.real() - avr.real(), "(au)", 12);
    }

    // store two body RDM in variable of parent class
    this->two_rdm = std::make_shared<ComplexTensorR4>(std::move(rdm2_sym));
}
} // namespace mrchem
