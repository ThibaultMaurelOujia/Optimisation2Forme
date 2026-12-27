#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "pde/io/vtk_writer.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const char* message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message);
    }
}

std::vector<double> read_scalar(const std::filesystem::path& path, const std::string& name,
                                std::size_t value_count) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("sortie VTK de test absente");
    }
    std::string line;
    const std::string header = "SCALARS " + name + " double 1";
    while (std::getline(input, line) && line != header) {
    }
    if (line != header || !std::getline(input, line) || line != "LOOKUP_TABLE default") {
        throw std::runtime_error("scalaire VTK absent ou mal formé");
    }
    std::vector<double> values(value_count);
    for (double& value : values) {
        if (!(input >> value)) {
            throw std::runtime_error("valeurs scalaires VTK incomplètes");
        }
    }
    return values;
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("fichier texte de test absent");
    }
    return {std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
}

void write_text(const std::filesystem::path& path, const std::string& content) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    output << content;
    if (!output) {
        throw std::runtime_error("écriture du témoin de test impossible");
    }
}

bool temporary_exists_for(const std::filesystem::path& target) {
    const std::string prefix = "." + target.filename().string() + ".partial.";
    for (const auto& entry : std::filesystem::directory_iterator(target.parent_path())) {
        if (entry.path().filename().string().starts_with(prefix)) {
            return true;
        }
    }
    return false;
}

}  // namespace

int main() {
    try {
        const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(1U, 1U);
        const pde::IdealGas gas{};
        const pde::PrimitiveState reference{1.225, 50.0, 0.0, 101325.0};
        const double dynamic_pressure =
            0.5 * reference.density * reference.velocity_x * reference.velocity_x;
        pde::Field<pde::compressible_component_count> solution(mesh.cell_count());
        solution.set_value(0U, pde::primitive_to_conservative(reference, gas));
        auto elevated_pressure = reference;
        elevated_pressure.pressure += dynamic_pressure;
        solution.set_value(1U, pde::primitive_to_conservative(elevated_pressure, gas));
        const std::vector<double> density_gradient_magnitude{0.25, 1.5};
        const std::vector<double> vorticity{-3.0, 4.5};

        const std::string existing_content = "VTK antérieur valide\n";
        const auto preservation_path =
            std::filesystem::temp_directory_path() / "pde-vtk-preserve-existing.vtk";
        write_text(preservation_path, existing_content);
        const std::vector<double> non_finite_diagnostic{0.0,
                                                        std::numeric_limits<double>::quiet_NaN()};
        bool non_finite_rejected = false;
        try {
            pde::write_legacy_vtk(preservation_path, mesh, solution, gas, reference,
                                  {std::span<const double>{density_gradient_magnitude},
                                   std::span<const double>{non_finite_diagnostic}});
        } catch (const std::invalid_argument&) {
            non_finite_rejected = true;
        }
        require(non_finite_rejected, "le VTK accepte un diagnostic non fini");
        require(read_text(preservation_path) == existing_content,
                "un diagnostic non fini a tronqué la sortie VTK antérieure");
        require(!temporary_exists_for(preservation_path),
                "la prévalidation VTK non finie laisse un fichier temporaire");

        const std::vector<double> invalid_size{0.0};
        bool invalid_size_rejected = false;
        try {
            pde::write_legacy_vtk(
                std::filesystem::temp_directory_path() / "pde-vtk-invalid-diagnostic.vtk", mesh,
                solution, gas, reference,
                {std::span<const double>{invalid_size}, std::span<const double>{vorticity}});
        } catch (const std::invalid_argument&) {
            invalid_size_rejected = true;
        }
        if (!invalid_size_rejected) {
            throw std::runtime_error("le VTK accepte un diagnostic de taille incompatible");
        }

        const auto path =
            std::filesystem::temp_directory_path() / "pde-vtk-writer-pressure-coefficient.vtk";
        write_text(path, existing_content);
        pde::write_legacy_vtk(path, mesh, solution, gas, reference,
                              {std::span<const double>{density_gradient_magnitude},
                               std::span<const double>{vorticity}});
        const auto coefficients = read_scalar(path, "pressure_coefficient", mesh.cell_count());
        const auto written_density_gradient =
            read_scalar(path, "density_gradient_magnitude", mesh.cell_count());
        const auto written_vorticity = read_scalar(path, "vorticity", mesh.cell_count());
        require_near(coefficients[0], 0.0, 1.0e-13, "Cp uniforme incorrect dans le VTK");
        require_near(coefficients[1], 1.0, 1.0e-13, "Cp perturbé incorrect dans le VTK");
        require_near(written_density_gradient[0], density_gradient_magnitude[0], 0.0,
                     "gradient de densité incorrect dans le VTK");
        require_near(written_density_gradient[1], density_gradient_magnitude[1], 0.0,
                     "gradient de densité incorrect dans le VTK");
        require_near(written_vorticity[0], vorticity[0], 0.0,
                     "vorticité négative incorrecte dans le VTK");
        require_near(written_vorticity[1], vorticity[1], 0.0,
                     "vorticité positive incorrecte dans le VTK");

        pde::Field<2U> displacement(mesh.node_count());
        pde::Field<2U> nodal_force(mesh.node_count());
        for (pde::Index node = 0; node < mesh.node_count(); ++node) {
            displacement.set_value(
                node, {0.01 * static_cast<double>(node), -0.02 * static_cast<double>(node)});
            nodal_force.set_value(
                node, {3.0 + static_cast<double>(node), -4.0 - static_cast<double>(node)});
        }
        const std::vector<double> strain_xx{0.01, 0.02};
        const std::vector<double> strain_yy{-0.03, -0.04};
        const std::vector<double> engineering_shear_xy{0.05, 0.06};
        const std::vector<double> stress_xx{100.0, 200.0};
        const std::vector<double> stress_yy{-30.0, -40.0};
        const std::vector<double> stress_xy{50.0, 60.0};
        const std::vector<double> von_mises{120.0, 230.0};
        const auto structural_path =
            std::filesystem::temp_directory_path() / "pde-vtk-writer-structure.vtk";
        pde::write_legacy_structural_vtk(structural_path, mesh, displacement, nodal_force,
                                         {strain_xx, strain_yy, engineering_shear_xy, stress_xx,
                                          stress_yy, stress_xy, von_mises});
        const std::string structural_text = read_text(structural_path);
        require(structural_text.find("VECTORS displacement double") != std::string::npos,
                "le déplacement nodal est absent du VTK structure");
        require(structural_text.find("VECTORS transferred_force double") != std::string::npos,
                "la force transférée est absente du VTK structure");
        const auto written_von_mises = read_scalar(structural_path, "von_mises", mesh.cell_count());
        require_near(written_von_mises[0], von_mises[0], 0.0,
                     "contrainte de von Mises incorrecte dans le VTK");
        require_near(written_von_mises[1], von_mises[1], 0.0,
                     "contrainte de von Mises incorrecte dans le VTK");

        const pde::fem::TriangleP2Space quadratic_space = pde::fem::make_triangle_p2_space(mesh);
        pde::Field<2U> quadratic_displacement(quadratic_space.node_count());
        pde::Field<2U> quadratic_force(quadratic_space.node_count());
        for (pde::Index node = 0U; node < quadratic_space.node_count(); ++node) {
            quadratic_displacement.set_value(
                node, {0.005 * static_cast<double>(node), -0.007 * static_cast<double>(node)});
            quadratic_force.set_value(
                node, {2.0 + static_cast<double>(node), -1.0 - static_cast<double>(node)});
        }
        quadratic_force(0U, 0U) = 0.12345678901234566;
        const auto quadratic_structural_path =
            std::filesystem::temp_directory_path() / "pde-vtk-writer-structure-p2.vtk";
        pde::write_legacy_structural_vtk(quadratic_structural_path, mesh, quadratic_space,
                                         quadratic_displacement, quadratic_force,
                                         {strain_xx, strain_yy, engineering_shear_xy, stress_xx,
                                          stress_yy, stress_xy, von_mises});
        const std::string quadratic_text = read_text(quadratic_structural_path);
        require(quadratic_text.find("POINTS 9 double") != std::string::npos,
                "les neuf nœuds enrichis sont absents du VTK P2");
        require(quadratic_text.find("CELLS 2 14") != std::string::npos &&
                    quadratic_text.find("CELL_TYPES 2\n22\n22\n") != std::string::npos,
                "la topologie quadratique VTK type 22 est absente");
        require(quadratic_text.find("0.12345678901234566") != std::string::npos,
                "la sortie P2 perd la précision nécessaire aux forces nodales");

        const auto unique_suffix = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto failed_install_target =
            std::filesystem::temp_directory_path() /
            ("pde-vtk-install-failure-" + std::to_string(unique_suffix));
        std::filesystem::create_directory(failed_install_target);
        const auto marker_path = failed_install_target / "temoin.txt";
        write_text(marker_path, existing_content);
        bool installation_rejected = false;
        try {
            pde::write_legacy_vtk(failed_install_target, mesh, solution, gas, reference);
        } catch (const std::runtime_error&) {
            installation_rejected = true;
        }
        require(installation_rejected, "une installation VTK impossible n'est pas signalée");
        require(read_text(marker_path) == existing_content,
                "un échec d'installation VTK a modifié la cible existante");
        require(!temporary_exists_for(failed_install_target),
                "un échec d'installation VTK laisse un fichier temporaire");

        std::error_code removal_error;
        std::filesystem::remove(path, removal_error);
        if (removal_error) {
            throw std::runtime_error("nettoyage de la sortie VTK de test impossible");
        }
        std::filesystem::remove(structural_path, removal_error);
        if (removal_error) {
            throw std::runtime_error("nettoyage de la sortie VTK structure impossible");
        }
        std::filesystem::remove(quadratic_structural_path, removal_error);
        if (removal_error) {
            throw std::runtime_error("nettoyage de la sortie VTK structure P2 impossible");
        }
        std::filesystem::remove(preservation_path, removal_error);
        if (removal_error) {
            throw std::runtime_error("nettoyage du témoin VTK impossible");
        }
        std::filesystem::remove(marker_path, removal_error);
        if (removal_error) {
            throw std::runtime_error("nettoyage du témoin d'installation VTK impossible");
        }
        std::filesystem::remove(failed_install_target, removal_error);
        if (removal_error) {
            throw std::runtime_error("nettoyage de la cible VTK impossible");
        }
        std::cout << "[OK] Le VTK exporte ses champs et préserve atomiquement la cible\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
