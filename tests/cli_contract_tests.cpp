#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "optimization_cli_status.hpp"
#include "run_path_validation.hpp"
#include "strict_cli_parse.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Callable>
void require_invalid(Callable&& callable, const std::string& message) {
    bool rejected = false;
    try {
        callable();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, message);
}

void test_file_path_collisions() {
    pde::app::PdeSolveFilePaths paths{
        "/private/tmp/input.msh",
        "/private/tmp/state.pdechk",
        {},
        "/private/tmp/next-state.pdechk",
        "/private/tmp/next-state-furthest.pdechk",
        "/private/tmp/solution.vtk",
        {},
        {},
    };
    pde::app::validate_pde_solve_file_paths(paths);

    paths.output = "/private/tmp/folder/../input.msh";
    require_invalid([&paths] { pde::app::validate_pde_solve_file_paths(paths); },
                    "--output peut écraser --mesh");
    paths.output = "/private/tmp/solution.vtk";
    paths.checkpoint = paths.output;
    require_invalid([&paths] { pde::app::validate_pde_solve_file_paths(paths); },
                    "--output peut écraser --checkpoint");
    paths.checkpoint = "/private/tmp/next-state.pdechk";
    paths.checkpoint_record = paths.checkpoint;
    require_invalid([&paths] { pde::app::validate_pde_solve_file_paths(paths); },
                    "le checkpoint normal peut écraser le record");
    paths.checkpoint_record = "/private/tmp/next-state-furthest.pdechk";

    paths.mesh = "/private/tmp/input.msh";
    paths.output = "/private/tmp/solution.vtk";
    paths.restart = "/private/tmp/state.pdechk";
    paths.checkpoint = paths.restart;
    pde::app::validate_pde_solve_file_paths(paths);

    paths.restart.clear();
    paths.warm_start = paths.checkpoint;
    require_invalid([&paths] { pde::app::validate_pde_solve_file_paths(paths); },
                    "--checkpoint peut écraser --warm-start");

    paths.warm_start.clear();
    paths.live_solid_mesh = "/private/tmp/solid.msh";
    paths.live_solid_output = "/private/tmp/solid.vtk";
    pde::app::validate_pde_solve_file_paths(paths);
    paths.live_solid_output = paths.output;
    require_invalid([&paths] { pde::app::validate_pde_solve_file_paths(paths); },
                    "les sorties fluide et structure peuvent se recouvrir");
    paths.live_solid_output = "/private/tmp/solid.vtk";
    paths.live_solid_mesh = paths.mesh;
    require_invalid([&paths] { pde::app::validate_pde_solve_file_paths(paths); },
                    "le maillage structure peut être confondu avec le maillage fluide");

    require(pde::app::default_checkpoint_record_path("/private/tmp/state.pdechk") ==
                "/private/tmp/state-furthest.pdechk",
            "le chemin record par défaut est incorrect");
}

void test_optimization_exit_statuses() {
    require(
        pde::app::optimization_exit_code(pde::OptimizationStatus::ConvergedProjectedGradient) == 0,
        "une convergence d'optimisation retourne un échec");
    require(pde::app::optimization_exit_code(pde::OptimizationStatus::StagnatedStep) == 3 &&
                pde::app::optimization_exit_code(pde::OptimizationStatus::MaximumIterations) == 3 &&
                pde::app::optimization_exit_code(pde::OptimizationStatus::LineSearchFailed) == 3,
            "un arrêt non convergé retourne un succès");
}

void test_strict_numeric_parsing() {
    require(pde::app::parse_finite_double("1.25e-3", "--time") == 1.25e-3,
            "un réel valide est mal lu");
    require(pde::app::parse_unsigned_integer<std::uint32_t>("4294967295", "--nx") == 4294967295U,
            "la borne uint32 valide est mal lue");
    require_invalid([] { static_cast<void>(pde::app::parse_finite_double("1junk", "--time")); },
                    "un suffixe après un réel a été accepté");
    require_invalid([] { static_cast<void>(pde::app::parse_finite_double("nan", "--time")); },
                    "NaN a été accepté");
    require_invalid(
        [] {
            static_cast<void>(
                pde::app::parse_unsigned_integer<std::uint32_t>("4294967296", "--nx"));
        },
        "un entier débordant uint32 a été accepté");
    require_invalid(
        [] { static_cast<void>(pde::app::parse_unsigned_integer<std::size_t>("2x", "--steps")); },
        "un suffixe après un entier a été accepté");
}

}  // namespace

int main() {
    try {
        test_file_path_collisions();
        std::cout << "[OK] collisions de chemins refusées\n";
        test_optimization_exit_statuses();
        std::cout << "[OK] statuts de sortie d'optimisation\n";
        test_strict_numeric_parsing();
        std::cout << "[OK] parsing numérique strict\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
