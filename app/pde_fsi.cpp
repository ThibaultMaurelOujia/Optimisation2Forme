#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "compressible_run_configuration.hpp"
#include "pde/core/parallel.hpp"
#include "pde/fem/csr_matrix.hpp"
#include "pde/fem/linear_elasticity.hpp"
#include "pde/io/checkpoint.hpp"
#include "pde/io/gmsh_reader.hpp"
#include "pde/io/vtk_writer.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/compressible_fv.hpp"
#include "pde/numerics/compressible_solver.hpp"
#include "run_path_validation.hpp"
#include "static_fsi.hpp"
#include "strict_cli_parse.hpp"

namespace {

struct CommandLine {
    std::filesystem::path fluid_checkpoint;
    std::filesystem::path solid_mesh;
    std::filesystem::path output;
    pde::fem::LinearElasticMaterial material{70.0e9, 0.33, 1.0,
                                             pde::fem::PlaneElasticityModel::PlaneStress};
    double interface_tolerance{1.0e-10};
    pde::fem::ConjugateGradientOptions conjugate_gradient;
    std::size_t thread_count{0U};
    std::optional<pde::fem::PlaneElasticityModel> explicit_plane_model;
    std::optional<double> pressure_reference;
    bool absolute_pressure{false};
};

void print_help() {
    std::cout << "Usage: pde_fsi --fluid-checkpoint <état.pdechk> --solid-mesh <structure.msh> "
                 "--output <structure.vtk> [options]\n"
              << "  --fluid-checkpoint <fichier>   checkpoint CFD compressible autonome\n"
              << "  --solid-mesh <fichier.msh>     géométrie triangulaire linéaire, enrichie P2\n"
              << "  --output <fichier.vtk>         déplacement, charge, déformation et contrainte\n"
              << "  --young-modulus <Pa>           module de Young (défaut 70e9)\n"
              << "  --poisson-ratio <nu>           coefficient de Poisson (défaut 0.33)\n"
              << "  --thickness <m>                épaisseur hors plan (défaut 1)\n"
              << "  --plane-stress                 hypothèse de contraintes planes (défaut)\n"
              << "  --plane-strain                 hypothèse de déformations planes\n"
              << "  --pressure-reference <Pa>      pression équilibrée (défaut p_inf checkpoint)\n"
              << "  --absolute-pressure            charge totale, structure sous vide\n"
              << "  --interface-tolerance <m>      tolérance de conformité (défaut 1e-10)\n"
              << "  --cg-relative-tolerance <x>    tolérance relative CG (défaut 1e-9)\n"
              << "  --cg-absolute-tolerance <x>    tolérance absolue CG (défaut 0)\n"
              << "  --cg-maximum-iterations <n>    plafond d'itérations CG (défaut 10000)\n"
              << "  --threads <n>                  threads OpenMP ; 0 garde l'environnement\n";
}

void set_plane_model(CommandLine& command_line, pde::fem::PlaneElasticityModel model) {
    if (command_line.explicit_plane_model.has_value() &&
        command_line.explicit_plane_model.value() != model) {
        throw std::invalid_argument("--plane-stress et --plane-strain sont mutuellement exclusifs");
    }
    command_line.explicit_plane_model = model;
    command_line.material.model = model;
}

CommandLine parse_command_line(int argc, char** argv) {
    CommandLine command_line;
    const auto require_value = [&](int& index, std::string_view option) -> std::string {
        if (index + 1 >= argc) {
            throw std::invalid_argument("valeur manquante après " + std::string(option));
        }
        return argv[++index];
    };
    for (int index = 1; index < argc; ++index) {
        const std::string_view option = argv[index];
        if (option == "--help" || option == "-h") {
            print_help();
            std::exit(0);
        }
        if (option == "--fluid-checkpoint") {
            command_line.fluid_checkpoint = require_value(index, option);
        } else if (option == "--solid-mesh") {
            command_line.solid_mesh = require_value(index, option);
        } else if (option == "--output") {
            command_line.output = require_value(index, option);
        } else if (option == "--young-modulus") {
            command_line.material.young_modulus =
                pde::app::parse_finite_double(require_value(index, option), option);
        } else if (option == "--poisson-ratio") {
            command_line.material.poisson_ratio =
                pde::app::parse_finite_double(require_value(index, option), option);
        } else if (option == "--thickness") {
            command_line.material.thickness =
                pde::app::parse_finite_double(require_value(index, option), option);
        } else if (option == "--plane-stress") {
            set_plane_model(command_line, pde::fem::PlaneElasticityModel::PlaneStress);
        } else if (option == "--plane-strain") {
            set_plane_model(command_line, pde::fem::PlaneElasticityModel::PlaneStrain);
        } else if (option == "--pressure-reference") {
            command_line.pressure_reference =
                pde::app::parse_finite_double(require_value(index, option), option);
        } else if (option == "--absolute-pressure") {
            command_line.absolute_pressure = true;
        } else if (option == "--interface-tolerance") {
            command_line.interface_tolerance =
                pde::app::parse_finite_double(require_value(index, option), option);
        } else if (option == "--cg-relative-tolerance") {
            command_line.conjugate_gradient.relative_tolerance =
                pde::app::parse_finite_double(require_value(index, option), option);
        } else if (option == "--cg-absolute-tolerance") {
            command_line.conjugate_gradient.absolute_tolerance =
                pde::app::parse_finite_double(require_value(index, option), option);
        } else if (option == "--cg-maximum-iterations") {
            command_line.conjugate_gradient.maximum_iterations =
                pde::app::parse_unsigned_integer<std::size_t>(require_value(index, option), option);
        } else if (option == "--threads") {
            command_line.thread_count =
                pde::app::parse_unsigned_integer<std::size_t>(require_value(index, option), option);
        } else {
            throw std::invalid_argument("option inconnue : " + std::string(option));
        }
    }
    if (command_line.absolute_pressure && command_line.pressure_reference.has_value()) {
        throw std::invalid_argument(
            "--absolute-pressure et --pressure-reference sont mutuellement exclusifs");
    }
    if (command_line.pressure_reference.has_value() &&
        !(command_line.pressure_reference.value() >= 0.0)) {
        throw std::invalid_argument("--pressure-reference doit être positive ou nulle");
    }
    return command_line;
}

void require_regular_input(const std::filesystem::path& path, std::string_view option) {
    if (path.empty() || path.filename().empty()) {
        throw std::invalid_argument(std::string(option) + " est obligatoire");
    }
    std::error_code error;
    const bool regular_file = std::filesystem::is_regular_file(path, error);
    if (error || !regular_file) {
        throw std::invalid_argument(
            std::string(option) + " doit désigner un fichier régulier existant : " + path.string());
    }
}

void validate_output_path(const std::filesystem::path& path) {
    if (path.empty() || path.filename().empty()) {
        throw std::invalid_argument("--output est obligatoire");
    }
    std::error_code error;
    if (std::filesystem::exists(path, error) && !std::filesystem::is_regular_file(path, error)) {
        throw std::invalid_argument(
            "--output ne peut pas désigner un dossier ou un fichier "
            "spécial : " +
            path.string());
    }
    if (error) {
        throw std::invalid_argument("impossible d'inspecter --output : " + path.string());
    }
    const std::filesystem::path parent = path.parent_path().empty() ? "." : path.parent_path();
    if (!std::filesystem::is_directory(parent, error) || error) {
        throw std::invalid_argument("le dossier parent de --output n'existe pas : " +
                                    parent.string());
    }
}

void validate_paths(const CommandLine& command_line) {
    require_regular_input(command_line.fluid_checkpoint, "--fluid-checkpoint");
    require_regular_input(command_line.solid_mesh, "--solid-mesh");
    validate_output_path(command_line.output);
    pde::app::require_distinct_paths(command_line.fluid_checkpoint, "--fluid-checkpoint",
                                     command_line.solid_mesh, "--solid-mesh");
    pde::app::require_distinct_paths(command_line.output, "--output", command_line.fluid_checkpoint,
                                     "--fluid-checkpoint");
    pde::app::require_distinct_paths(command_line.output, "--output", command_line.solid_mesh,
                                     "--solid-mesh");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CommandLine command_line = parse_command_line(argc, argv);
        pde::configure_parallel_execution(command_line.thread_count);
        std::cout << (pde::openmp_available() ? "OpenMP actif : " : "Mode séquentiel : ")
                  << pde::parallel_thread_count() << " thread"
                  << (pde::parallel_thread_count() > 1U ? "s.\n" : ".\n");
        validate_paths(command_line);
        command_line.material.validate();
        command_line.conjugate_gradient.validate();
        if (!(command_line.interface_tolerance > 0.0) ||
            !std::isfinite(command_line.interface_tolerance)) {
            throw std::invalid_argument(
                "--interface-tolerance doit être finie et strictement positive");
        }

        const pde::CompressibleCheckpoint checkpoint =
            pde::read_compressible_checkpoint(command_line.fluid_checkpoint);
        const pde::app::CompressibleRunConfiguration fluid_configuration =
            pde::app::parse_compressible_run_configuration(checkpoint.configuration,
                                                           checkpoint.gas);
        if (fluid_configuration.subgrid_scale.enabled() &&
            !(fluid_configuration.dynamic_viscosity > 0.0)) {
            throw std::runtime_error(
                "configuration CFD invalide : Vreman exige une viscosité moléculaire positive");
        }
        pde::BoundaryConditionMap fluid_boundaries = pde::app::make_name_based_boundary_conditions(
            checkpoint.mesh, fluid_configuration.dynamic_viscosity > 0.0 ||
                                 fluid_configuration.subgrid_scale.enabled());
        pde::CompressibleFiniteVolumeOperator fluid_operator(
            checkpoint.mesh, checkpoint.gas,
            {fluid_configuration.dynamic_viscosity, fluid_configuration.prandtl_number},
            std::move(fluid_boundaries), fluid_configuration.target_reference,
            fluid_configuration.subgrid_scale);
        pde::CompressibleSolver fluid_solver(checkpoint.mesh, std::move(fluid_operator),
                                             checkpoint.gas);
        fluid_solver.restore(checkpoint.solution,
                             {checkpoint.accepted_step_count, checkpoint.time});
        std::vector<pde::WallFaceLoad> fluid_loads = fluid_solver.compute_wall_face_loads();
        const double reference_pressure =
            command_line.pressure_reference.value_or(fluid_configuration.target_reference.pressure);
        if (!command_line.absolute_pressure) {
            pde::subtract_uniform_reference_pressure(checkpoint.mesh, reference_pressure,
                                                     fluid_loads);
        }

        const pde::Mesh2d solid_mesh = pde::GmshReader::read(command_line.solid_mesh);
        pde::app::StaticFsiProblem static_problem(
            checkpoint.mesh, solid_mesh, command_line.material, fluid_loads,
            command_line.interface_tolerance, command_line.conjugate_gradient);
        const pde::app::StaticFsiSolution structural_solution = static_problem.solve(fluid_loads);
        const pde::app::StructuralCellFields& cell_fields = structural_solution.cell_fields;
        const pde::ConformalLoadTransferResult& transfer = structural_solution.transfer;
        pde::write_legacy_structural_vtk(
            command_line.output, solid_mesh, static_problem.structural_space(),
            structural_solution.displacement, structural_solution.structural_force,
            {cell_fields.strain_xx, cell_fields.strain_yy, cell_fields.engineering_shear_xy,
             cell_fields.stress_xx, cell_fields.stress_yy, cell_fields.stress_xy,
             cell_fields.von_mises});

        const double maximum_von_mises =
            *std::max_element(cell_fields.von_mises.begin(), cell_fields.von_mises.end());
        std::cout << "Couplage statique CFD -> FEM terminé :\n"
                  << "  checkpoint CFD : pas=" << checkpoint.accepted_step_count
                  << ", t=" << checkpoint.time << " s, " << checkpoint.mesh.cell_count()
                  << " cellules\n"
                  << "  interface : " << transfer.matched_face_count
                  << " arêtes, écart maximal=" << transfer.maximum_endpoint_gap << " m\n";
        if (command_line.absolute_pressure) {
            std::cout << "  pression transférée : absolue (structure de référence sous vide)\n";
        } else {
            std::cout << "  pression transférée : incrémentale p-p_ref, p_ref="
                      << reference_pressure << " Pa\n";
        }
        std::cout << "  résultante CFD par unité d'envergure : Fx=" << transfer.structural_force.x
                  << " N/m, Fy=" << transfer.structural_force.y
                  << " N/m, Mz=" << transfer.structural_moment_z << " N\n"
                  << "  résultante de la tranche FEM : Fx="
                  << transfer.structural_force.x * command_line.material.thickness
                  << " N, Fy=" << transfer.structural_force.y * command_line.material.thickness
                  << " N, Mz=" << transfer.structural_moment_z * command_line.material.thickness
                  << " N.m\n"
                  << "  structure : " << solid_mesh.cell_count() << " triangles P2, "
                  << static_problem.structural_space().node_count() << " nœuds P2 ("
                  << 2U * static_problem.structural_space().node_count() << " ddl), "
                  << static_problem.constrained_node_count() << " nœuds bloqués\n"
                  << "  CG : " << structural_solution.conjugate_gradient_iteration_count
                  << " itérations, résidu="
                  << structural_solution.conjugate_gradient_final_residual_norm << '\n'
                  << "  déplacement maximal="
                  << pde::app::maximum_displacement(structural_solution.displacement)
                  << " m, von Mises maximal=" << maximum_von_mises << " Pa\n"
                  << "  sortie : " << command_line.output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Erreur FSI : " << error.what() << '\n';
        return 1;
    }
}
