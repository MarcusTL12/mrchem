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

#include <cstdio>
#include <fstream>

#include "catch2/catch_all.hpp"

#include "mrchem.h"
#include "qmfunctions/Orbital.h"
#include "qmfunctions/orbital_utils.h"

using namespace mrchem;

namespace orbital_tests {

std::function<double(const mrcpp::Coord<3> &r)> f = [](const mrcpp::Coord<3> &r) -> double {
    double R = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    return std::exp(-1.0 * R * R);
};

ComplexDouble i1 = {0.0, 1.0};
std::function<double(const mrcpp::Coord<3> &r)> g = [](const mrcpp::Coord<3> &r) -> double {
    double R = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    return std::exp(-2.0 * R * R);
};

/** Removes the files written by saveOrbital for the given prefix */
struct OrbitalFileGuard {
    std::string name;
    explicit OrbitalFileGuard(const std::string &n)
            : name(n) {}
    ~OrbitalFileGuard() {
        std::remove((name + ".meta").c_str());
        std::remove((name + "_real.tree").c_str());
        std::remove((name + "_complex.tree").c_str());
    }
};

void check_same_orbital(Orbital &phi_in, Orbital &phi_out) {
    REQUIRE(phi_out.isreal());
    REQUIRE(phi_out.real().getNNodes() == phi_in.real().getNNodes());
    REQUIRE(phi_out.norm() == Catch::Approx(phi_in.norm()).epsilon(1.0e-14));
    std::vector<mrcpp::Coord<3>> points = {{0.1, 0.2, -0.3}, {-0.5, 0.4, 0.7}, {1.1, -0.2, 0.05}};
    for (const auto &r : points) REQUIRE(phi_out.real().evalf(r) == Catch::Approx(phi_in.real().evalf(r)).epsilon(1.0e-14));
}

TEST_CASE("Orbital", "[orbital]") {
    const double prec = 1.0e-3;
    const double thrs = 1.0e-12;

    SECTION("copy orbital") {
        Orbital phi_1(SPIN::Paired);
        mrcpp::project(phi_1, f, prec);

        SECTION("copy constructor") {
            Orbital phi_2(phi_1);
            REQUIRE(phi_2.occ() == phi_1.occ());
            REQUIRE(phi_2.spin() == phi_1.spin());
            REQUIRE(phi_2.norm() == phi_1.norm());
            REQUIRE(&phi_2.real() == &phi_1.real());
            REQUIRE(phi_2.iscomplex() == phi_1.iscomplex());
        }

        SECTION("default constructor plus assignment") {
            Orbital phi_2;
            phi_2 = phi_1;
            REQUIRE(phi_2.occ() == phi_1.occ());
            REQUIRE(phi_2.spin() == phi_1.spin());
            REQUIRE(phi_2.norm() == phi_1.norm());
            REQUIRE(&phi_2.real() == &phi_1.real());
            REQUIRE(phi_2.iscomplex() == phi_1.iscomplex());
        }

        SECTION("assigment constructor") {
            Orbital phi_2 = phi_1;
            REQUIRE(phi_2.occ() == phi_1.occ());
            REQUIRE(phi_2.spin() == phi_1.spin());
            REQUIRE(phi_2.norm() == phi_1.norm());
            REQUIRE(&phi_2.real() == &phi_1.real());
            REQUIRE(phi_2.iscomplex() == phi_1.iscomplex());
        }

        SECTION("deep copy") {
            Orbital phi_2;
            mrcpp::deep_copy(phi_2, phi_1);
            REQUIRE(phi_2.occ() == phi_1.occ());
            REQUIRE(phi_2.spin() == phi_1.spin());
            REQUIRE(phi_2.norm() == phi_1.norm());
            REQUIRE(&phi_2.real() != &phi_1.real());
            REQUIRE(not(phi_2.iscomplex()));
        }

        SECTION("parameter copy") {
            Orbital phi_2 = phi_1.paramCopy();
            REQUIRE(phi_2.occ() == phi_1.occ());
            REQUIRE(phi_2.spin() == phi_1.spin());
            REQUIRE(phi_2.norm() < 1.0);
            REQUIRE(phi_2.isreal());
            REQUIRE(not(phi_2.iscomplex()));
        }
    }

    SECTION("normalize") {
        Orbital phi(SPIN::Paired);
        REQUIRE(phi.norm() == Catch::Approx(0.0));

        mrcpp::project(phi, f, prec);
        REQUIRE(phi.norm() > 0.8);

        orbital::normalize(phi);
        REQUIRE(phi.norm() == Catch::Approx(1.0));
    }

    SECTION("orthogonalize") {
        Orbital phi_1(SPIN::Alpha);
        mrcpp::project(phi_1, f, prec);

        WHEN("orbitals have different spins") {
            Orbital phi_2(SPIN::Beta);
            mrcpp::project(phi_2, g, prec);

            THEN("their overlap is zero") {
                ComplexDouble S = mrcpp::dot(phi_1, phi_2);
                REQUIRE(std::abs(S.real()) < thrs);
                REQUIRE(std::abs(S.imag()) < thrs);
            }
        }

        WHEN("orbitals have the same spin") {
            Orbital phi_2(SPIN::Alpha);
            mrcpp::project(phi_2, f, prec);

            THEN("their overlap is non-zero") {
                ComplexDouble S1 = mrcpp::dot(phi_1, phi_2);
                REQUIRE(std::abs(S1.real()) > thrs);
                REQUIRE(std::abs(S1.imag()) < thrs);
            }

            AND_THEN("they are orthogonalized") {
                mrcpp::orthogonalize(prec, phi_2, phi_1);

                THEN("their overlap is zero") {
                    ComplexDouble S3 = mrcpp::dot(phi_1, phi_2);
                    REQUIRE(std::abs(S3.real()) < thrs);
                    REQUIRE(std::abs(S3.imag()) < thrs);
                }
            }
        }
    }

    SECTION("save and load on the default MRA") {
        const std::string name = "orbital_test_mra_default_" + std::to_string(mrcpp::mpi::wrk_rank);
        OrbitalFileGuard guard(name);

        Orbital phi(SPIN::Paired);
        mrcpp::project(phi, g, prec);
        orbital::saveOrbital(name, phi);

        Orbital phi_in;
        orbital::loadOrbital(name, phi_in);
        REQUIRE(phi_in.real().getMRA() == *MRA);
        check_same_orbital(phi, phi_in);
    }

    SECTION("save and load on another MRA") {
        // another root scale, another order, another basis type
        auto [type, order, scale] = GENERATE(table<int, int, int>({{mrcpp::Interpol, 5, -4}, {mrcpp::Interpol, 3, -5}, {mrcpp::Legendre, 5, -5}}));
        const std::string name = "orbital_test_mra_other_" + std::to_string(type) + std::to_string(order) + std::to_string(-scale) + "_" + std::to_string(mrcpp::mpi::wrk_rank);
        OrbitalFileGuard guard(name);

        mrcpp::BoundingBox<3> world(scale, {-1, -1, -1}, {2, 2, 2});
        mrcpp::InterpolatingBasis ibasis(order);
        mrcpp::LegendreBasis lbasis(order);
        mrcpp::MultiResolutionAnalysis<3> mra = (type == mrcpp::Interpol) ? mrcpp::MultiResolutionAnalysis<3>(world, ibasis, 25) : mrcpp::MultiResolutionAnalysis<3>(world, lbasis, 25);
        REQUIRE(not(mra == *MRA));

        Orbital phi(SPIN::Paired);
        phi.setReal(new mrcpp::FunctionTree<3, double>(mra));
        mrcpp::project<3, double>(prec, phi.real(), g);
        orbital::saveOrbital(name, phi);

        Orbital phi_in;
        orbital::loadOrbital(name, phi_in);
        REQUIRE(phi_in.real().getMRA() == mra);
        check_same_orbital(phi, phi_in);
    }

    SECTION("load legacy meta data") {
        const std::string name = "orbital_test_mra_legacy_" + std::to_string(mrcpp::mpi::wrk_rank);
        OrbitalFileGuard guard(name);

        Orbital phi(SPIN::Paired);
        mrcpp::project(phi, g, prec);
        orbital::saveOrbital(name, phi);

        // overwrite meta data by one without MRA data
        mrcpp::CompFunctionData<3> legacy;
        legacy.isreal = 1;
        legacy.Ncomp = 1;
        std::fstream f(name + ".meta", std::ios::out | std::ios::binary);
        f.write((char *)&legacy, sizeof(mrcpp::CompFunctionData<3>));
        f.close();

        Orbital phi_in;
        orbital::loadOrbital(name, phi_in);
        REQUIRE(phi_in.real().getMRA() == *MRA);
        check_same_orbital(phi, phi_in);
    }
}

} // namespace orbital_tests
