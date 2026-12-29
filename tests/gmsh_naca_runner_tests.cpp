#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gmsh_naca_runner.hpp"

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

double set_number_value(const std::vector<std::string>& arguments, const std::string& name) {
    for (std::size_t index = 0; index + 2U < arguments.size(); ++index) {
        if (arguments[index] == "-setnumber" && arguments[index + 1U] == name) {
            return std::stod(arguments[index + 2U]);
        }
    }
    throw std::runtime_error("paramètre -setnumber absent : " + name);
}

void test_arguments_are_structured_and_complete() {
    pde::app::GmshNacaMeshRequest request;
    request.gmsh_executable = "/Applications/Gmsh safe/bin/gmsh;literal";
    request.geometry_path = "/tmp/source mesh;echo injected.geo";
    request.output_path = "/tmp/result mesh$(touch bad).msh";
    request.parameters = {0.035, 0.5, 0.14, 12.5, 2.5, -17.0};

    const std::vector<std::string> arguments = pde::app::build_gmsh_naca_arguments(request);
    const std::vector<std::string> expected{
        request.gmsh_executable.string(),
        "-2",
        request.geometry_path.string(),
        "-v",
        "2",
        "-setnumber",
        "maximum_camber",
        "0.035000000000000003",
        "-setnumber",
        "camber_position",
        "0.5",
        "-setnumber",
        "thickness_ratio",
        "0.14000000000000001",
        "-setnumber",
        "angle_degrees",
        "12.5",
        "-setnumber",
        "resolution_factor",
        "2.5",
        "-setnumber",
        "global_rotation_degrees",
        "-17",
        "-setnumber",
        "Mesh.Binary",
        "0",
        "-nt",
        "1",
        "-format",
        "msh41",
        "-o",
        request.output_path.string(),
        "-nopopup",
    };

    require(arguments == expected,
            "argv Gmsh ne conserve pas exactement les paramètres et chemins structurés");
    require(std::find(arguments.begin(), arguments.end(), "sh") == arguments.end() &&
                std::find(arguments.begin(), arguments.end(), "-c") == arguments.end(),
            "argv Gmsh tente de passer par un interpréteur de commandes");
    require(std::count(arguments.begin(), arguments.end(), "-setnumber") == 7,
            "nombre de paramètres Gmsh incorrect");
    require(std::abs(set_number_value(arguments, "maximum_camber") - 0.035) < 1.0e-15,
            "cambrure maximale perdue dans argv");
    require(std::abs(set_number_value(arguments, "thickness_ratio") - 0.14) < 1.0e-15,
            "épaisseur perdue dans argv");
    request.parameters.wall_resolution_factor = 3.0;
    require(set_number_value(pde::app::build_gmsh_naca_arguments(request),
                             "wall_resolution_factor") == 3.,
            "résolution de paroi perdue dans argv");
    request.parameters.wall_resolution_factor = 2.;
    require_invalid([&request] { request.validate(); },
                    "résolution de paroi inférieure à la résolution de base acceptée");
}

void test_parameter_bounds_and_resolution_grid() {
    pde::app::NacaMultiblockParameters lower_bounds{0.0, 0.2, 0.08, -20.0, 0.5, -45.0};
    lower_bounds.validate();
    pde::app::NacaMultiblockParameters upper_bounds{0.06, 0.7, 0.18, 20.0, 4.0, 45.0};
    upper_bounds.validate();

    auto invalid = lower_bounds;
    invalid.maximum_camber = std::numeric_limits<double>::quiet_NaN();
    require_invalid([&invalid] { invalid.validate(); }, "une cambrure NaN a été acceptée");

    invalid = lower_bounds;
    invalid.camber_position = 0.19;
    require_invalid([&invalid] { invalid.validate(); },
                    "une position de cambrure hors borne a été acceptée");

    invalid = upper_bounds;
    invalid.thickness_ratio = 0.181;
    require_invalid([&invalid] { invalid.validate(); }, "une épaisseur hors borne a été acceptée");

    invalid = upper_bounds;
    invalid.angle_degrees = 20.1;
    require_invalid([&invalid] { invalid.validate(); }, "un angle hors borne a été accepté");

    invalid = lower_bounds;
    invalid.resolution_factor = 0.75;
    require_invalid([&invalid] { invalid.validate(); },
                    "un facteur de résolution hors de la grille de demi-pas a été accepté");

    invalid = upper_bounds;
    invalid.global_rotation_degrees = 45.1;
    require_invalid([&invalid] { invalid.validate(); },
                    "une rotation globale hors borne a été acceptée");
}

void test_request_paths_are_explicit_and_distinct() {
    pde::app::GmshNacaMeshRequest request;
    request.geometry_path = "/tmp/profile.geo";
    request.output_path = "/tmp/profile.msh";
    request.validate();

    request.output_path.clear();
    require_invalid([&request] { request.validate(); }, "une sortie vide a été acceptée");

    request.output_path = "/tmp/mesh/../profile.geo";
    require_invalid([&request] { request.validate(); },
                    "la source et la sortie normalisées identiques ont été acceptées");
}

}  // namespace

int main() {
    try {
        test_arguments_are_structured_and_complete();
        std::cout << "[OK] argv Gmsh structuré et complet\n";
        test_parameter_bounds_and_resolution_grid();
        std::cout << "[OK] bornes NACA et grille de résolution\n";
        test_request_paths_are_explicit_and_distinct();
        std::cout << "[OK] chemins explicites et distincts\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
