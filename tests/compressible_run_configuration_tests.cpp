#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "compressible_run_configuration.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Function>
void require_throws(Function&& function, const std::string& message) {
    bool rejected = false;
    try {
        std::forward<Function>(function)();
    } catch (const Exception&) {
        rejected = true;
    }
    require(rejected, message);
}

void require_same_bits(double actual, double expected, const std::string& message) {
    require(std::bit_cast<std::uint64_t>(actual) == std::bit_cast<std::uint64_t>(expected),
            message);
}

void test_v2_round_trip_preserves_reference_length() {
    pde::app::CompressibleRunConfiguration expected;
    expected.gas = {1.4, 287.05};
    expected.target_reference = {1.18, 63.25, -12.5, 100800.0};
    expected.dynamic_viscosity = 1.91e-5;
    expected.subgrid_scale.model = pde::SubgridScaleModel::Vreman;
    expected.subgrid_scale.vreman_coefficient = 0.071;
    expected.subgrid_scale.turbulent_prandtl_number = 0.69;
    expected.startup_time = 3.0e-4;
    expected.cfl = 0.37;
    expected.reference_length = 0.731;

    const std::string manifest = pde::app::serialize_compressible_run_configuration(expected);
    require(manifest.starts_with("pde-compressible-run-configuration-v2\n"),
            "le manifest courant n'annonce pas sa version v2");
    require(manifest.find("aerodynamics.reference_length=") != std::string::npos,
            "la longueur de référence est absente du manifest");

    const auto actual = pde::app::parse_compressible_run_configuration(manifest, expected.gas);
    require_same_bits(actual.reference_length, expected.reference_length,
                      "le round-trip a altéré la longueur de référence");
    require_same_bits(actual.target_reference.velocity_x, expected.target_reference.velocity_x,
                      "le round-trip a altéré la vitesse amont");
    require_same_bits(actual.dynamic_viscosity, expected.dynamic_viscosity,
                      "le round-trip a altéré la viscosité");
    require_same_bits(actual.cfl, expected.cfl, "le round-trip a altéré le CFL");
}

void test_v1_and_invalid_reference_are_rejected() {
    static constexpr std::string_view legacy_manifest =
        "pde-compressible-run-configuration-v1\n"
        "equations=compressible-navier-stokes-2d\n";
    require_throws<std::runtime_error>(
        [&] {
            static_cast<void>(
                pde::app::parse_compressible_run_configuration(legacy_manifest, pde::IdealGas{}));
        },
        "un manifest v1 sans longueur de référence a été accepté");

    pde::app::CompressibleRunConfiguration configuration;
    configuration.target_reference = {1.2, 50.0, 0.0, 101325.0};
    configuration.reference_length = 0.0;
    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(pde::app::serialize_compressible_run_configuration(configuration));
        },
        "une longueur de référence nulle a été sérialisée");
}

void test_name_based_boundary_convention_is_shared() {
    pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(2U, 2U);
    mesh.boundary_names = {{1, "Airfoil"}, {2, "Outlet"}, {3, "Farfield"}, {4, "Paroi secondaire"}};

    const pde::BoundaryConditionMap inviscid =
        pde::app::make_name_based_boundary_conditions(mesh, false);
    require(inviscid.at(1) == pde::BoundaryCondition::SlipWall,
            "Airfoil n'est pas une paroi glissante en Euler");
    require(inviscid.at(2) == pde::BoundaryCondition::Extrapolation,
            "Outlet n'active pas l'extrapolation");
    require(inviscid.at(3) == pde::BoundaryCondition::Farfield,
            "Farfield n'active pas la condition lointaine");

    const pde::BoundaryConditionMap viscous =
        pde::app::make_name_based_boundary_conditions(mesh, true);
    require(viscous.at(1) == pde::BoundaryCondition::AdiabaticNoSlipWall,
            "Airfoil n'est pas une paroi visqueuse");
    require(viscous.at(4) == pde::BoundaryCondition::AdiabaticNoSlipWall,
            "le nom français Paroi n'est pas reconnu");
}

}  // namespace

int main() {
    try {
        test_v2_round_trip_preserves_reference_length();
        std::cout << "[OK] Manifest v2 autonome et longueur de référence exacte\n";
        test_v1_and_invalid_reference_are_rejected();
        std::cout << "[OK] Rejet explicite du v1 incomplet et des longueurs invalides\n";
        test_name_based_boundary_convention_is_shared();
        std::cout << "[OK] Convention de frontières partagée entre orchestrateurs\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
