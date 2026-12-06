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

#include <MRCPP/MWOperators>
#include <MRCPP/Printer>
#include <MRCPP/Timer>

#include "LagrangianSolver.h"

#include "HelmholtzVector.h"
#include "chemistry/Molecule.h"
#include "lagrangian_utils.h"
#include "qmfunctions/Orbital.h"
#include "qmfunctions/density_utils.h"
#include "qmfunctions/orbital_utils.h"
#include "qmoperators/one_electron/NuclearOperator.h"
#include "qmoperators/two_electron/FockBuilder.h"
#include "qmoperators/two_electron/two_electron_utils.h"
#include "utils/mpi_bcast.h"
#include "utils/print_utils.h"
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <utils/Printer.h>

using mrcpp::Printer;
using mrcpp::Timer;
using nlohmann::json;
using PoissonOperator = mrcpp::PoissonOperator;

extern mrcpp::MultiResolutionAnalysis<3> *mrchem::MRA;

namespace mrchem {

namespace {
/** @brief Convert all orbitals to complex if at least one of them is complex (or if forced)
 *
 * Complex coefficients in the orbital update can turn some orbitals complex and
 * leave others real, while MRCPP routines (e.g. rotate, in-place add) expect a uniform type.
 */
void make_uniform_type(OrbitalVector &Phi, bool force_complex = false) {
    bool any_complex = force_complex;
    for (auto &phi : Phi)
        if (phi.iscomplex()) any_complex = true;
    any_complex = mpi_utils::allreduce_or(any_complex); // collective: all workers must agree on the type
    if (!any_complex) return;

    for (auto &phi : Phi) {
        if (phi.iscomplex()) continue;
        Orbital phi_c;
        mrcpp::CopyToComplex(phi_c, phi);
        phi = phi_c;
    }
}
} // namespace

// TODO: read all the settings in input
LagrangianSolver::LagrangianSolver(double prec) {
    this->prec = prec;
    this->threshold = 1e-10;
    this->P_p = std::make_shared<PoissonOperator>(*MRA, this->prec);
    this->history = 0;
}

void LagrangianSolver::set_orbitals(OrbitalVector Phi_n) {
    this->orbitals = std::make_shared<OrbitalVector>(Phi_n);
}

/** @brief Switch to complex orbitals (and complex integrals and RDMs in the external solver) */
void LagrangianSolver::set_complex_orbitals(CISolver &S) {
    this->real_orbitals = false;
    make_uniform_type(*this->orbitals, true);
    S.set_real(false);
}

/** @brief Print the parameter block of the calculation (print level 0) */
void LagrangianSolver::printParameters(const CISolver &S) const {
    std::stringstream o_iter, o_kain, o_thrs_p, o_thrs_o, o_prec;
    if (this->maxIter > 0)
        o_iter << this->maxIter;
    else
        o_iter << "Off";
    if (this->history > 0)
        o_kain << this->history;
    else
        o_kain << "Off";
    if (this->propThrs < 0.0)
        o_thrs_p << "Off";
    else
        o_thrs_p << std::setprecision(5) << std::scientific << this->propThrs;
    if (this->orbThrs < 0.0)
        o_thrs_o << "Off";
    else
        o_thrs_o << std::setprecision(5) << std::scientific << this->orbThrs;
    o_prec << std::setprecision(5) << std::scientific << this->prec;

    mrcpp::print::separator(0, '~');
    print_utils::text(0, "Calculation        ", "Lagrangian MCSCF orbital optimization");
    print_utils::text(0, "Active orbitals    ", std::to_string(this->orbitals->size()));
    print_utils::text(0, "Electrons          ", std::to_string(S.get_n_electrons()));
    print_utils::text(0, "Multiplicity       ", std::to_string(S.get_multiplicity()));
    print_utils::text(0, "Orbitals           ", this->real_orbitals ? "Real" : "Complex");
    print_utils::text(0, "Max iterations     ", o_iter.str());
    print_utils::text(0, "Energy threshold   ", o_thrs_p.str());
    print_utils::text(0, "Orbital threshold  ", o_thrs_o.str());
    print_utils::text(0, "KAIN solver        ", o_kain.str());
    std::stringstream o_loc;
    o_loc << "Start and first two cycles";
    if (this->rotation == 1) o_loc << ", every cycle (CI cold start)";
    if (this->rotation > 1) o_loc << ", every " << this->rotation << " cycles (CI cold start)";
    print_utils::text(0, "Localization       ", this->localize ? o_loc.str() : "Off");
    print_utils::text(0, "Precision          ", o_prec.str());
    mrcpp::print::separator(0, '-');
    print_utils::text(0, "CI solver          ", S.name());
    S.printParameters();
    mrcpp::print::separator(0, '~', 2);
}

/** @brief Run Lagrangian orbital optimization
 *
 * @param mol: Molecule to optimize
 * @param F: Fock Builder
 * @param S: CI solver (energy, 1- and 2-RDMs)
 *
 * Optimize orbitals until convergence thresholds are met. This algorithm performs
 * a Lagrangian optimization of the orbitals, where the constraint is the orthonormal
 * condition of the orbitals. The CI solver computes the 1- and 2-RDMs.
 */
json LagrangianSolver::optimize(Molecule &mol, FockBuilder &F, CISolver &S) {
    Timer t_tot;
    json json_out;

    // initial orbitals
    set_orbitals(mol.getOrbitals());
    // real orbitals (cheaper) whenever possible: complex if requested or if any initial orbital is complex.
    // The calculation switches to complex later if the integrals turn out complex
    bool any_complex = false;
    for (auto &phi : *this->orbitals)
        if (phi.iscomplex()) any_complex = true;
    any_complex = mpi_utils::allreduce_or(any_complex);
    this->real_orbitals = true;
    S.set_real(true);
    if (this->force_complex or any_complex) set_complex_orbitals(S);
    printParameters(S);
    DoubleVector errors = DoubleVector::Ones(orbitals->size());

    // EXPERIMENT (conv study): switches and per-cycle residuals at print level 0
    println(0, "CONVEXP switches WARM=" << (std::getenv("MCSCF_EXP_WARM") != nullptr) << " PAIRED=" << (std::getenv("MCSCF_EXP_PAIRED") != nullptr));
    if (this->localize) {
        ComplexMatrix tmpfock(orbitals->size(), orbitals->size());
        ComplexMatrix U = orbital::localize(this->prec, *this->orbitals, tmpfock);
        println(0, std::setprecision(6) << "CONVEXP localization before 0 |U-I|_F " << (U - ComplexMatrix::Identity(U.rows(), U.cols())).norm());
    }

    std::shared_ptr<KAIN> kain;

    if (this->history) {
        auto scaling = std::vector<double>(orbitals->size(), 1.0);
        kain = std::make_shared<KAIN>(this->history, 0, false, scaling);
    }

    const auto plevel = Printer::getPrintLevel();
    if (plevel < 1) printConvergenceHeader("Total energy"); // live convergence rows at print level 0
    bool converged = false;
    json_out["cycles"] = {};
    int complex_cycle = -1; // cycle in which the real orbitals were replaced by complex ones
    for (int nIter = 0; nIter < this->maxIter; nIter++) {
        json json_cycle;
        std::stringstream o_header;
        o_header << "Lagrangian cycle " << nIter;
        mrcpp::print::header(1, o_header.str(), 0, '#');
        Timer t_scf;

        // set integrals, run the CI solver (energy and RDMs)
        Timer t_int;
        S.set_integrals(*this->orbitals);
        // the external solver switches to the complex mode if the integrals are complex
        if (this->real_orbitals and not S.is_real()) {
            set_complex_orbitals(S);
            complex_cycle = nIter;
            if (kain) kain->clear(); // the history holds real orbitals and updates
            println(1, " The integrals are complex: switched to complex orbitals in cycle " << nIter);
        }
        t_int.stop();
        Timer t_ci;
        S.solve(); // CI solver on the master; all workers continue with its energy
        t_ci.stop();

        // check if converged (before the update, so that orbitals and last energy match)
        this->property.push_back(S.get_energy());
        this->error.push_back(errors.norm()); // 2-norm of the orbital update that gave these orbitals (as the SCF residual)
        double err_p = getUpdate(this->property, this->property.size(), true);
        converged = (nIter > 0) and checkConvergence(errors.maxCoeff(), err_p); // as SCF: largest orbital residual
        // a restarted CI solver (the CI problem changed, e.g. a new site order in the DMRG): the energy can jump (it is not a
        // converged step), and the old KAIN updates came from the previous problem, so they are dropped to be safe
        if (S.was_restarted()) {
            converged = false;
            if (kain) kain->clear();
        }

        json_cycle["energy_total"] = S.get_energy();
        json_cycle["energy_terms"] = {{"E_el", S.get_electronic_energy()}, {"E_nuc", S.get_nuclear_energy()}, {"E_tot", S.get_energy()}};
        json_cycle["mo_residual"] = nIter > 0 ? json(this->error.back()) : json(nullptr); // norm of the update that gave these orbitals
        json_cycle["energy_update"] = err_p;
        json_cycle["restarted"] = S.was_restarted();
        json_cycle["ci_solver"] = S.cycle_json();
        auto pprec = Printer::getPrecision();
        if (plevel < 1) printConvergenceRow(nIter);
        if (plevel >= 1) {
            mrcpp::print::header(1, "Lagrangian energy");
            print_utils::scalar(1, "Electronic energy", S.get_electronic_energy(), "(au)", 2 * pprec);
            print_utils::scalar(1, "Nuclear energy", S.get_nuclear_energy(), "(au)", 2 * pprec);
            mrcpp::print::separator(1, '-');
            print_utils::scalar(1, "Total energy", S.get_energy(), "(au)", 2 * pprec);
            print_utils::scalar(1, "Energy update", err_p, "(au)", pprec, true);
            if (S.was_restarted()) print_utils::text(1, "CI solver restarted", "new CI problem, KAIN cleared, cannot count as converged");
            mrcpp::print::separator(1, '=', 2);
        }

        // update orbitals (not needed if converged or in the last iteration)
        Timer t_upd(false);
        const bool updated = not converged and nIter < this->maxIter - 1;
        if (updated) {
            t_upd.resume();
            // Lagrange multipliers, natural orbitals and Helmholtz coefficients on the master, broadcast to all workers
            S.prepare_orbital_update();
        }

        // table of the working orbitals (the update below changes them); the master holds all the data
        if (plevel >= 2 and mrcpp::mpi::wrk_rank == 0) {
            const auto rdm1 = S.get_one_rdm(); // set on the master after every solve()
            const DoubleVector occupations = updated ? S.get_occupation_diagonal() : (rdm1 ? DoubleVector(rdm1->real().diagonal()) : DoubleVector());
            // the last cycle has no update: its orbitals have no multipliers; cycle 0 has no residuals
            printOrbitals(updated ? S.get_lagrange_multiplier_diagonal() : DoubleVector(), occupations, nIter > 0 ? errors : DoubleVector(), *this->orbitals);
        }

        if (updated) {
            Timer t_1e(false), t_2e(false), t_terms(false);
            errors = orbital_update(F, S, kain, t_1e, t_2e, t_terms);
            make_uniform_type(*this->orbitals);
            println(0,
                    std::setprecision(6) << std::scientific << "CONVEXP cycle " << nIter << " res_max " << errors.maxCoeff() << " res_2 " << errors.norm() << " yard_max " << this->exp_yard.maxCoeff()
                                         << " yard_2 " << this->exp_yard.norm() << std::defaultfloat);

            // "Orbital update" block: after the Helmholtz block of orbital_update(), it holds the second Loewdin step
            mrcpp::print::header(2, "Orbital update");
            mrcpp::print::time(3, "Time 1e terms", t_1e);
            mrcpp::print::time(3, "Time 2e terms", t_2e);
            mrcpp::print::time(3, "Time updating orbitals", t_terms);

            // second Loewdin step, after the (KAIN) update, as SCF: Phi = S^(-1/2) Phi
            ComplexMatrix S_m12 = orbital::calc_lowdin_matrix(*this->orbitals);
            if (this->real_orbitals) S_m12 = S_m12.real().cast<ComplexDouble>();
            mrcpp::rotate(*this->orbitals, S_m12, this->prec);

            if (this->real_orbitals)
                for (auto &phi : *this->orbitals)
                    if (phi.iscomplex()) MSG_ABORT("Complex orbital in the real mode");
            t_upd.stop();
            mrcpp::print::separator(2, '=', 2); // the full update time is in "Cycle timings"
        }

        // phases: integrals = set_integrals, CI solver = solve() including the barrier, update = orbital_update and Loewdin
        if (plevel >= 2) {
            mrcpp::print::header(2, "Cycle timings");
            mrcpp::print::time(2, "Integrals", t_int);
            mrcpp::print::time(2, "CI solver", t_ci);
            if (updated) mrcpp::print::time(2, "Orbital update", t_upd);
            mrcpp::print::separator(2, '=', 2);
        }
        printMemory();
        t_scf.stop();
        json_cycle["wall_time"] = t_scf.elapsed();
        mrcpp::print::footer(1, t_scf, 2, '#');

        json_out["cycles"].push_back(json_cycle);
        if (converged) break;

        // after the first two cycles and every rotation cycles (as SCF, which counts from 1); not after the last cycle: the
        // final 1-RDM must belong to the final orbitals
        const bool rotate = nIter < 2 or (this->rotation > 0 and (nIter + 1) % this->rotation == 0);
        if (this->localize and rotate and nIter < this->maxIter - 1) {
            ComplexMatrix tmpfock(orbitals->size(), orbitals->size());
            ComplexMatrix U = orbital::localize(this->prec, *this->orbitals, tmpfock);
            println(0, std::setprecision(6) << "CONVEXP localization after " << nIter << " |U-I|_F " << (U - ComplexMatrix::Identity(U.rows(), U.cols())).norm());
            S.note_localization();
            if (kain) kain->clear();
            // the previous CI solution belongs to the old orbitals: with rotation > 0 the CI solver starts from scratch
            if (this->rotation > 0) S.discard_state();
        }
    }

    F.clear();

    printConvergence(converged, "Total energy");
    reset();

    json_out["active_orbitals"] = this->orbitals->size();
    json_out["electrons"] = S.get_n_electrons();
    json_out["multiplicity"] = S.get_multiplicity();
    json_out["complex_switch_cycle"] = complex_cycle >= 0 ? json(complex_cycle) : json(nullptr);
    json_out["ci_solver"] = S.run_json();
    json_out["wall_time"] = t_tot.elapsed();
    json_out["converged"] = converged;
    return json_out;
}

DoubleVector LagrangianSolver::orbital_update(FockBuilder &F, CISolver &S, std::shared_ptr<KAIN> kain, Timer &t_1e, Timer &t_2e, Timer &t_terms) {
    t_terms.resume();

    const int L = this->orbitals->size();

    // S.prepare_orbital_update() was called by the caller: Lagrange multipliers (old basis), diagonalization of the 1-RDM
    // (new basis for the one-body integrals, multipliers and orbitals), Helmholtz coefficients and U_dE2 (master only)
    std::shared_ptr<ComplexMatrix> basis_change = S.get_basis_change();
    std::shared_ptr<DoubleVector> ptr_helm_coeff = S.get_helmholtz_coefficients();
    // as in python: positive coefficients (mu imaginary) are not allowed. The check is done here,
    // since HelmholtzVector silently replaces them with -0.5 (needed by the standard SCF solver)
    for (int m = 0; m < L; m++) {
        double x_m = (*ptr_helm_coeff)(m);
        if (x_m > this->threshold) {
            std::stringstream msg;
            msg << "Positive Helmholtz coefficient for orbital " << m << ": " << x_m;
            MSG_ABORT(msg.str());
        }
    }
    HelmholtzVector H(this->prec, *ptr_helm_coeff);

    // new orbitals
    OrbitalVector new_Phi;

    t_1e.resume();
    orbital_update_one_body(F, S, new_Phi);
    t_1e.stop();

    t_2e.resume();
    orbital_update_two_body(F, S, new_Phi);
    t_2e.stop();

    t_terms.stop();

    // apply Helmholtz kernel and update orbitals
    OrbitalVector new_orbitals = H(new_Phi);
    // as SCF: orthonormalize (Loewdin) before the difference and KAIN; Loewdin commutes with the unitary back rotation to the
    // old basis, phi_n = sum_p conj(U(p,n)) chi_p, so both are one rotate (rotate: Psi_i = sum_j M(j,i) Phi_j)
    ComplexMatrix S_m12 = orbital::calc_lowdin_matrix(new_orbitals);
    if (this->real_orbitals) S_m12 = S_m12.real().cast<ComplexDouble>();
    mrcpp::rotate(new_orbitals, ComplexMatrix(S_m12 * basis_change->conjugate()), this->prec);
    OrbitalVector diff_orbitals = orbital::add(1.0, new_orbitals, -1.0, *this->orbitals);
    this->exp_yard = orbital::get_norms(diff_orbitals); // EXPERIMENT: pre-KAIN update norms

    if (kain) { kain->accelerate(this->prec, *this->orbitals, diff_orbitals); } // as SCF: at the orbital precision

    new_orbitals = orbital::add(1.0, *this->orbitals, 1.0, diff_orbitals);

    DoubleVector errors = orbital::get_norms(diff_orbitals);
    (*this->orbitals) = new_orbitals;

    return errors;
}

void LagrangianSolver::orbital_update_one_body(FockBuilder &F, CISolver &S, OrbitalVector &new_Phi) {
    const int L = this->orbitals->size();
    NuclearOperator &V = *(F.getNuclearOperator());
    ComplexMatrix &lag_coeff = *(S.get_lagrange_multipliers());
    ComplexMatrix &one_rdm = *(S.get_one_rdm());
    ComplexMatrix &basis_change = *(S.get_basis_change());

    OrbitalVector V_phi = V(*this->orbitals);
    mrcpp::rotate(V_phi, ComplexMatrix(basis_change.transpose()));

    ComplexMatrix rot_coef(L, L);
    for (size_t i = 0; i < L; i++) {
        ComplexDouble denom = one_rdm(i, i);
        for (size_t j = 0; j < L; j++) { rot_coef(i, j) = coeff(i != j ? -lag_coeff(i, j) / denom : 0.0); }
    }

    ComplexMatrix net_rot_matrix = rot_coef * basis_change;

    OrbitalVector rotated = orbital::rotate(*this->orbitals, net_rot_matrix.transpose());
    new_Phi = orbital::add(1.0, V_phi, 1.0, rotated);
}

void LagrangianSolver::orbital_update_two_body(FockBuilder &F, CISolver &S, OrbitalVector &new_Phi) {
    lagrangian::update_two_body(this->prec, this->threshold, this->real_orbitals, *this->orbitals, *S.get_one_rdm(), *S.get_U_dE2(), new_Phi);
}

/** @brief Table of the working orbitals (print level 2)
 *
 * @param multipliers: diagonal of the Lagrange multipliers (real part; in the complex mode it is complex away from convergence)
 * @param occupations: diagonal of the 1-RDM in the working basis
 * @param residuals: norms of the last orbital update (which produced these orbitals)
 * @param Phi: the working orbitals
 *
 * Quantities that are not available (empty vectors) are printed as "-". Called on the master only.
 */
void LagrangianSolver::printOrbitals(const DoubleVector &multipliers, const DoubleVector &occupations, const DoubleVector &residuals, OrbitalVector &Phi) const {
    // a vector of the wrong size (empty) means the quantity is not available and is printed as "-"
    const auto has = [&Phi](const DoubleVector &v) { return v.size() == static_cast<Eigen::Index>(Phi.size()); };
    const int pprec = Printer::getPrecision();
    const int w0 = Printer::getWidth() - 1;
    const int w1 = 5;
    const int w2 = 7;
    const int w3 = 22;
    const int w4 = 21;
    const int w5 = w0 - w1 - w2 - w3 - w4;

    std::stringstream o_head;
    o_head << std::setw(w1) << "n" << std::setw(w2) << "Nodes" << std::setw(w3) << "Lagrange multiplier" << std::setw(w4) << "Occupation" << std::setw(w5) << "Residual";
    mrcpp::print::separator(2, '=');
    println(2, o_head.str());
    mrcpp::print::separator(2, '-');
    for (size_t i = 0; i < Phi.size(); i++) {
        std::stringstream o_row;
        o_row << std::setw(w1) << i << std::setw(w2) << Phi[i].getNNodes();
        if (has(multipliers))
            o_row << std::setw(w3) << std::setprecision(2 * pprec) << std::fixed << multipliers(i);
        else
            o_row << std::setw(w3) << "-";
        if (has(occupations))
            o_row << std::setw(w4) << std::setprecision(2 * pprec) << std::fixed << occupations(i);
        else
            o_row << std::setw(w4) << "-";
        if (has(residuals))
            o_row << std::setw(w5) << std::setprecision(pprec) << std::scientific << residuals(i);
        else
            o_row << std::setw(w5) << "-";
        println(2, o_row.str());
        if (Phi[i].hasReal()) println(5, Phi[i].real());
    }
    mrcpp::print::separator(2, '=', 2);
}

} // namespace mrchem
