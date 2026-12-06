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

#include <nlohmann/json.hpp>

#include "KAIN.h"
#include "SCFSolver.h"
#include "ci_solvers/CISolver.h"
#include "properties/SCFEnergy.h"

using PoissonOperator = mrcpp::PoissonOperator;
using PoissonOperator_p = std::shared_ptr<mrcpp::PoissonOperator>;

/** @class LagrangianSolver
 *
 * @brief Ground state SCF and multi-configurational optimization with Lagrangian optimization
 *
 * This ground state solver performs a constraint optimization of the orbitals
 * where the constraint is the orthonormality of the orbitals.
 * The CI solver (CISolver) computes the energy and the 1- and 2-RDMs.
 */

namespace mrchem {

class Molecule;
class FockBuilder;

class LagrangianSolver : public SCFSolver {
public:
    LagrangianSolver(double prec);
    virtual ~LagrangianSolver() override = default;

    OrbitalVector get_orbitals() { return *this->orbitals; };
    void set_force_complex(bool force_complex) { this->force_complex = force_complex; }
    void setLocalize(bool localize) { this->localize = localize; }
    void setRotation(int iter) { this->rotation = iter; }

    nlohmann::json optimize(Molecule &mol, FockBuilder &F, CISolver &S);

protected:
    // std::string chkFile;  ///< Name of checkpoint file
    double prec{}; ///< MW precision (world_prec)
    double threshold{};
    bool force_complex{false}; ///< use complex orbitals even when real ones are possible
    bool real_orbitals{true};  ///< current mode: real or complex orbitals
    bool localize{false};      ///< Localize the orbitals at the start and at the rotation cycles
    DoubleVector exp_yard;     ///< EXPERIMENT: pre-KAIN update norms of the last update
    int rotation{0};           ///< Cycles between localizations (0: after the first two cycles only), as SCF
    PoissonOperator_p P_p{};
    std::shared_ptr<OrbitalVector> orbitals{};

    void set_orbitals(OrbitalVector Phi);
    void set_complex_orbitals(CISolver &S);
    ComplexDouble coeff(ComplexDouble c) const { return this->real_orbitals ? ComplexDouble(c.real(), 0.0) : c; }

    DoubleVector orbital_update(FockBuilder &F, CISolver &S, std::shared_ptr<KAIN> kain, mrcpp::Timer &t_1e, mrcpp::Timer &t_2e, mrcpp::Timer &t_terms);
    void orbital_update_one_body(FockBuilder &F, CISolver &S, OrbitalVector &new_Phi);
    void orbital_update_two_body(FockBuilder &F, CISolver &S, OrbitalVector &new_Phi);

    void printParameters(const CISolver &S) const;
    void printOrbitals(const DoubleVector &multipliers, const DoubleVector &occupations, const DoubleVector &residuals, OrbitalVector &Phi) const;
};

} // namespace mrchem
