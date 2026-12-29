#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "compressible_run_configuration.hpp"
#include "pde/core/parallel.hpp"
#include "pde/io/checkpoint.hpp"
#include "pde/io/gmsh_reader.hpp"
#include "pde/io/vtk_writer.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/compressible_solver.hpp"
#include "pde/numerics/flow_diagnostics.hpp"
#include "pde/numerics/subgrid_scale.hpp"
#include "pde/physics/compressible_flow.hpp"
#include "run_path_validation.hpp"
#include "static_fsi.hpp"
#include "strict_cli_parse.hpp"
#include "structural_display.hpp"

#if PDE_HAS_LIVE_VIEWER
#include "live_viewer.hpp"
#endif

namespace {

struct CommandLine {
    std::filesystem::path mesh_path;
    std::filesystem::path output_path{"solution.vtk"};
    pde::Index cells_x{24U};
    pde::Index cells_y{24U};
    double final_time{2.0e-4};
    bool final_time_explicit{false};
    double cfl{0.45};
    double mach{0.2};
    std::optional<double> angle_of_attack_degrees;
    std::optional<double> flow_angle_degrees;
    double viscosity{0.0};
    std::optional<double> reynolds_number;
    double reference_length{1.0};
    double startup_time{0.0};
    std::size_t maximum_steps{100000U};
    std::size_t thread_count{0U};
    std::filesystem::path restart_path;
    std::filesystem::path warm_start_path;
    std::filesystem::path checkpoint_path;
    std::filesystem::path checkpoint_record_path;
    std::uint64_t checkpoint_every{0U};
    std::string subgrid_model{"none"};
    double vreman_coefficient{0.07};
    double turbulent_prandtl{0.7};
    bool live{false};
    std::string live_field{"pressure"};
    std::size_t live_every{10U};
    unsigned int live_width{1200U};
    unsigned int live_height{800U};
    bool live_vectors{true};
    bool live_hold{true};
    std::filesystem::path live_solid_mesh_path;
    std::filesystem::path live_solid_output_path;
    pde::fem::LinearElasticMaterial live_solid_material{
        70.0e9, 0.33, 1.0, pde::fem::PlaneElasticityModel::PlaneStress};
    std::optional<pde::fem::PlaneElasticityModel> explicit_live_solid_plane_model;
    std::optional<double> live_solid_pressure_reference;
    double live_solid_interface_tolerance{1.0e-10};
    pde::fem::ConjugateGradientOptions live_solid_conjugate_gradient;
    bool live_solid_absolute_pressure{false};
    std::string live_solid_field{"von-mises"};
    bool live_solid_option_explicit{false};
    bool report_forces{false};
    bool configuration_option_explicit{false};
};

void print_help() {
    std::cout
        << "Usage: pde_solve [options]\n"
        << "  --mesh <fichier.msh>  importe un maillage Gmsh ASCII 2.2/4.1\n"
        << "  --nx <n> --ny <n>     maillage triangulaire de démonstration (défaut 24x24)\n"
        << "  --time <secondes>      temps physique final (défaut 2e-4)\n"
        << "  --cfl <valeur>         nombre CFL (défaut 0.45)\n"
        << "  --mach <valeur>        Mach de l'écoulement de référence (défaut 0.2)\n"
        << "  --angle-of-attack <°>  incidence aérodynamique du flux, aile fixe (défaut 0)\n"
        << "  --flow-angle <°>       angle direct du vecteur vitesse vers +y\n"
        << "  --viscosity <Pa.s>     viscosité dynamique constante (défaut 0, Euler)\n"
        << "  --reynolds <valeur>    calcule la viscosité depuis Re=rho*U*L/mu\n"
        << "  --reference-length <m> longueur L de Reynolds et CL/CD (défaut 1)\n"
        << "  --report-forces        affiche les forces et coefficients CL/CD des parois\n"
        << "  --startup-time <s>     montée quintique du courant depuis le repos\n"
        << "  --maximum-steps <n>    nombre maximal de pas acceptés (défaut 100000)\n"
        << "  --threads <n>          threads OpenMP ; 0 conserve OMP_NUM_THREADS (défaut 0)\n"
        << "  --restart <fichier>    reprend strictement un checkpoint .pdechk\n"
        << "  --warm-start <fichier> réutilise son champ à t=0 avec la configuration courante\n"
        << "  --checkpoint <fichier> écrit un checkpoint final atomique\n"
        << "  --checkpoint-record <fichier> conserve le temps le plus avancé\n"
        << "  --checkpoint-every <n> écrit aussi toutes les n étapes acceptées\n"
        << "  --sgs-model <modèle>   none ou vreman (défaut none)\n"
        << "  --vreman-coefficient   constante Cv du modèle Vreman (défaut 0.07)\n"
        << "  --turbulent-prandtl    nombre de Prandtl SGS (défaut 0.7)\n"
        << "  --output <fichier.vtk> sortie VTK legacy (défaut solution.vtk)\n"
        << "  --live                 ouvre la visualisation temps réel optionnelle\n"
        << "  --live-field <champ>   pressure, cp, density, mach, speed, schlieren,\n"
        << "                         schlieren-dark ou vorticity\n"
        << "  --live-every <n>       actualise toutes les n étapes (défaut 10)\n"
        << "  --live-width <px>      largeur de fenêtre (défaut 1200)\n"
        << "  --live-height <px>     hauteur de fenêtre (défaut 800)\n"
        << "  --live-no-vectors      masque les vecteurs de vitesse\n"
        << "  --live-no-hold         ne garde pas la fenêtre après le calcul\n"
        << "  --live-solid-mesh <msh> superpose une structure conforme enrichie P2\n"
        << "  --live-solid-field <champ> von-mises, stress-xx, stress-yy, shear-stress,\n"
        << "                             strain-xx, strain-yy, shear-strain ou displacement\n"
        << "  --live-solid-output <vtk> écrit aussi l'instantané structurel final\n"
        << "  --live-solid-young-modulus <Pa> module de Young (défaut 70e9)\n"
        << "  --live-solid-poisson-ratio <nu> coefficient de Poisson (défaut 0.33)\n"
        << "  --live-solid-thickness <m> épaisseur hors plan (défaut 1)\n"
        << "  --live-solid-plane-stress contraintes planes (défaut)\n"
        << "  --live-solid-plane-strain déformations planes\n"
        << "  --live-solid-pressure-reference <Pa> pression équilibrée (défaut p_inf)\n"
        << "  --live-solid-absolute-pressure charge totale, structure sous vide\n"
        << "  --live-solid-interface-tolerance <m> tolérance conforme (défaut 1e-10)\n"
        << "  --live-solid-cg-relative-tolerance <x> tolérance CG (défaut 1e-9)\n"
        << "  --live-solid-cg-absolute-tolerance <x> tolérance absolue CG (défaut 0)\n"
        << "  --live-solid-cg-maximum-iterations <n> plafond CG (défaut 10000)\n";
#if !PDE_HAS_LIVE_VIEWER
    std::cout << "  Note : cet exécutable a été compilé sans SFML ; --live est indisponible.\n";
#endif
}

void set_live_solid_plane_model(CommandLine& command_line, pde::fem::PlaneElasticityModel model) {
    if (command_line.explicit_live_solid_plane_model.has_value() &&
        command_line.explicit_live_solid_plane_model.value() != model) {
        throw std::invalid_argument(
            "--live-solid-plane-stress et --live-solid-plane-strain sont mutuellement exclusifs");
    }
    command_line.explicit_live_solid_plane_model = model;
    command_line.live_solid_material.model = model;
    command_line.live_solid_option_explicit = true;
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
        } else if (option == "--mesh") {
            command_line.mesh_path = require_value(index, option);
        } else if (option == "--output") {
            command_line.output_path = require_value(index, option);
        } else if (option == "--nx") {
            command_line.cells_x =
                pde::app::parse_unsigned_integer<pde::Index>(require_value(index, option), option);
        } else if (option == "--ny") {
            command_line.cells_y =
                pde::app::parse_unsigned_integer<pde::Index>(require_value(index, option), option);
        } else if (option == "--time") {
            command_line.final_time =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.final_time_explicit = true;
        } else if (option == "--cfl") {
            command_line.cfl = pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--mach") {
            command_line.mach = pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--angle-of-attack") {
            command_line.angle_of_attack_degrees =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--flow-angle") {
            command_line.flow_angle_degrees =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--viscosity") {
            command_line.viscosity =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--reynolds") {
            command_line.reynolds_number =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--reference-length") {
            command_line.reference_length =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--startup-time") {
            command_line.startup_time =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--maximum-steps") {
            command_line.maximum_steps =
                pde::app::parse_unsigned_integer<std::size_t>(require_value(index, option), option);
        } else if (option == "--threads") {
            command_line.thread_count =
                pde::app::parse_unsigned_integer<std::size_t>(require_value(index, option), option);
        } else if (option == "--restart") {
            command_line.restart_path = require_value(index, option);
        } else if (option == "--warm-start") {
            command_line.warm_start_path = require_value(index, option);
        } else if (option == "--checkpoint") {
            command_line.checkpoint_path = require_value(index, option);
        } else if (option == "--checkpoint-record") {
            command_line.checkpoint_record_path = require_value(index, option);
        } else if (option == "--checkpoint-every") {
            command_line.checkpoint_every = pde::app::parse_unsigned_integer<std::uint64_t>(
                require_value(index, option), option);
        } else if (option == "--sgs-model") {
            command_line.subgrid_model = require_value(index, option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--vreman-coefficient") {
            command_line.vreman_coefficient =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--turbulent-prandtl") {
            command_line.turbulent_prandtl =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.configuration_option_explicit = true;
        } else if (option == "--live") {
            command_line.live = true;
        } else if (option == "--live-field") {
            command_line.live_field = require_value(index, option);
        } else if (option == "--live-every") {
            command_line.live_every =
                pde::app::parse_unsigned_integer<std::size_t>(require_value(index, option), option);
        } else if (option == "--live-width") {
            command_line.live_width = pde::app::parse_unsigned_integer<unsigned int>(
                require_value(index, option), option);
        } else if (option == "--live-height") {
            command_line.live_height = pde::app::parse_unsigned_integer<unsigned int>(
                require_value(index, option), option);
        } else if (option == "--live-no-vectors") {
            command_line.live_vectors = false;
        } else if (option == "--live-no-hold") {
            command_line.live_hold = false;
        } else if (option == "--live-solid-mesh") {
            command_line.live_solid_mesh_path = require_value(index, option);
        } else if (option == "--live-solid-field") {
            command_line.live_solid_field = require_value(index, option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-output") {
            command_line.live_solid_output_path = require_value(index, option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-young-modulus") {
            command_line.live_solid_material.young_modulus =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-poisson-ratio") {
            command_line.live_solid_material.poisson_ratio =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-thickness") {
            command_line.live_solid_material.thickness =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-plane-stress") {
            set_live_solid_plane_model(command_line, pde::fem::PlaneElasticityModel::PlaneStress);
        } else if (option == "--live-solid-plane-strain") {
            set_live_solid_plane_model(command_line, pde::fem::PlaneElasticityModel::PlaneStrain);
        } else if (option == "--live-solid-pressure-reference") {
            command_line.live_solid_pressure_reference =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-absolute-pressure") {
            command_line.live_solid_absolute_pressure = true;
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-interface-tolerance") {
            command_line.live_solid_interface_tolerance =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-cg-relative-tolerance") {
            command_line.live_solid_conjugate_gradient.relative_tolerance =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-cg-absolute-tolerance") {
            command_line.live_solid_conjugate_gradient.absolute_tolerance =
                pde::app::parse_finite_double(require_value(index, option), option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--live-solid-cg-maximum-iterations") {
            command_line.live_solid_conjugate_gradient.maximum_iterations =
                pde::app::parse_unsigned_integer<std::size_t>(require_value(index, option), option);
            command_line.live_solid_option_explicit = true;
        } else if (option == "--report-forces") {
            command_line.report_forces = true;
        } else {
            throw std::invalid_argument("option inconnue : " + std::string(option));
        }
    }
    if (!command_line.checkpoint_path.empty() && command_line.checkpoint_record_path.empty()) {
        command_line.checkpoint_record_path =
            pde::app::default_checkpoint_record_path(command_line.checkpoint_path);
    }
    return command_line;
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

pde::SubgridScaleProperties make_subgrid_scale_properties(const CommandLine& command_line) {
    pde::SubgridScaleProperties properties;
    const std::string model = lowercase(command_line.subgrid_model);
    if (model == "none") {
        properties.model = pde::SubgridScaleModel::None;
    } else if (model == "vreman") {
        properties.model = pde::SubgridScaleModel::Vreman;
    } else {
        throw std::invalid_argument("modèle SGS inconnu : " + command_line.subgrid_model);
    }
    properties.vreman_coefficient = command_line.vreman_coefficient;
    properties.turbulent_prandtl_number = command_line.turbulent_prandtl;
    properties.validate();
    return properties;
}

pde::PrimitiveState isentropic_startup_state(const pde::PrimitiveState& target,
                                             const pde::IdealGas& gas, double velocity_fraction) {
    if (!(velocity_fraction >= 0.0 && velocity_fraction <= 1.0) ||
        !std::isfinite(velocity_fraction)) {
        throw std::invalid_argument("fraction de démarrage hors de [0,1]");
    }
    const double heat_capacity_pressure =
        gas.heat_capacity_ratio * gas.gas_constant / (gas.heat_capacity_ratio - 1.0);
    const double target_temperature = target.pressure / (target.density * gas.gas_constant);
    const double target_speed_squared =
        target.velocity_x * target.velocity_x + target.velocity_y * target.velocity_y;
    const double total_temperature =
        target_temperature + target_speed_squared / (2.0 * heat_capacity_pressure);
    const double speed_squared = velocity_fraction * velocity_fraction * target_speed_squared;
    const double temperature = total_temperature - speed_squared / (2.0 * heat_capacity_pressure);
    const double temperature_ratio = temperature / target_temperature;
    const double pressure =
        target.pressure *
        std::pow(temperature_ratio, gas.heat_capacity_ratio / (gas.heat_capacity_ratio - 1.0));
    const double density = pressure / (gas.gas_constant * temperature);
    return {density, velocity_fraction * target.velocity_x, velocity_fraction * target.velocity_y,
            pressure};
}

#if PDE_HAS_LIVE_VIEWER
std::span<const double> structural_display_values(const pde::app::StructuralCellFields& fields,
                                                  pde::app::StructuralDisplayField field) {
    switch (field) {
        case pde::app::StructuralDisplayField::VonMises:
            return fields.von_mises;
        case pde::app::StructuralDisplayField::StressXx:
            return fields.stress_xx;
        case pde::app::StructuralDisplayField::StressYy:
            return fields.stress_yy;
        case pde::app::StructuralDisplayField::ShearStress:
            return fields.stress_xy;
        case pde::app::StructuralDisplayField::StrainXx:
            return fields.strain_xx;
        case pde::app::StructuralDisplayField::StrainYy:
            return fields.strain_yy;
        case pde::app::StructuralDisplayField::ShearStrain:
            return fields.engineering_shear_xy;
        case pde::app::StructuralDisplayField::Displacement:
            return fields.displacement_magnitude;
    }
    throw std::logic_error("champ structurel d'affichage inconnu");
}
#endif

}  // namespace

int main(int argc, char** argv) {
    try {
        const CommandLine command_line = parse_command_line(argc, argv);
        pde::configure_parallel_execution(command_line.thread_count);
        std::cout << (pde::openmp_available() ? "OpenMP actif : " : "Mode séquentiel : ")
                  << pde::parallel_thread_count() << " thread"
                  << (pde::parallel_thread_count() > 1U ? "s.\n" : ".\n");
        pde::app::validate_pde_solve_file_paths(
            {command_line.mesh_path, command_line.restart_path, command_line.warm_start_path,
             command_line.checkpoint_path, command_line.checkpoint_record_path,
             command_line.output_path, command_line.live_solid_mesh_path,
             command_line.live_solid_output_path});
        const bool live_solid_enabled = !command_line.live_solid_mesh_path.empty();
        if (live_solid_enabled && !command_line.live) {
            throw std::invalid_argument("--live-solid-mesh exige --live");
        }
        if (!live_solid_enabled && command_line.live_solid_option_explicit) {
            throw std::invalid_argument("les options --live-solid-* exigent --live-solid-mesh");
        }
        if (command_line.live_solid_absolute_pressure &&
            command_line.live_solid_pressure_reference.has_value()) {
            throw std::invalid_argument(
                "--live-solid-absolute-pressure et --live-solid-pressure-reference sont "
                "mutuellement exclusifs");
        }
        if (command_line.live_solid_pressure_reference.has_value() &&
            !(command_line.live_solid_pressure_reference.value() >= 0.0)) {
            throw std::invalid_argument(
                "--live-solid-pressure-reference doit être positive ou nulle");
        }
        if (!(command_line.live_solid_interface_tolerance > 0.0) ||
            !std::isfinite(command_line.live_solid_interface_tolerance)) {
            throw std::invalid_argument(
                "--live-solid-interface-tolerance doit être finie et strictement positive");
        }
        if (live_solid_enabled) {
            command_line.live_solid_material.validate();
            command_line.live_solid_conjugate_gradient.validate();
        }
#if PDE_HAS_LIVE_VIEWER
        const pde::app::StructuralDisplayField live_solid_display_field =
            pde::app::parse_structural_display_field(command_line.live_solid_field);
#endif
        if (!(command_line.startup_time >= 0.0) || !std::isfinite(command_line.startup_time)) {
            throw std::invalid_argument("--startup-time doit être fini et positif ou nul");
        }
        if (!command_line.restart_path.empty() && !command_line.warm_start_path.empty()) {
            throw std::invalid_argument("--restart et --warm-start sont mutuellement exclusifs");
        }
        if (command_line.checkpoint_every > 0U && command_line.checkpoint_path.empty()) {
            throw std::invalid_argument("--checkpoint-every exige --checkpoint");
        }
        if (!command_line.checkpoint_record_path.empty() && command_line.checkpoint_path.empty()) {
            throw std::invalid_argument("--checkpoint-record exige --checkpoint");
        }
        std::optional<pde::CompressibleCheckpoint> input_checkpoint;
        const std::filesystem::path input_checkpoint_path = !command_line.restart_path.empty()
                                                                ? command_line.restart_path
                                                                : command_line.warm_start_path;
        if (!input_checkpoint_path.empty()) {
            input_checkpoint = pde::read_compressible_checkpoint(input_checkpoint_path);
        }
        const bool strict_restart = !command_line.restart_path.empty();
        if (strict_restart && command_line.configuration_option_explicit) {
            throw std::invalid_argument(
                "un restart strict restaure sa configuration ; utilisez --warm-start pour "
                "changer Mach, incidence, viscosité, longueur de référence, CFL, rampe ou SGS");
        }
        std::optional<pde::app::CompressibleRunConfiguration> restored_configuration;
        if (strict_restart) {
            restored_configuration = pde::app::parse_compressible_run_configuration(
                input_checkpoint->configuration, input_checkpoint->gas);
        }
        pde::Mesh2d mesh;
        if (!command_line.mesh_path.empty()) {
            mesh = pde::GmshReader::read(command_line.mesh_path);
        } else if (input_checkpoint.has_value()) {
            mesh = input_checkpoint->mesh;
        } else {
            mesh =
                pde::make_unit_square_triangular_mesh(command_line.cells_x, command_line.cells_y);
        }
        if (command_line.maximum_steps == 0U) {
            throw std::invalid_argument("--maximum-steps doit être strictement positif");
        }
        if (!(command_line.reference_length > 0.0) ||
            !std::isfinite(command_line.reference_length)) {
            throw std::invalid_argument("--reference-length doit être finie et positive");
        }
        pde::IdealGas gas{};
        pde::PrimitiveState target_reference{};
        double dynamic_viscosity = 0.0;
        double prandtl_number = 0.72;
        pde::SubgridScaleProperties subgrid_scale;
        double startup_time = command_line.startup_time;
        double cfl = command_line.cfl;
        double reference_length = command_line.reference_length;
        if (restored_configuration.has_value()) {
            gas = restored_configuration->gas;
            target_reference = restored_configuration->target_reference;
            dynamic_viscosity = restored_configuration->dynamic_viscosity;
            prandtl_number = restored_configuration->prandtl_number;
            subgrid_scale = restored_configuration->subgrid_scale;
            startup_time = restored_configuration->startup_time;
            cfl = restored_configuration->cfl;
            reference_length = restored_configuration->reference_length;
            const double restored_flow_angle =
                std::atan2(target_reference.velocity_y, target_reference.velocity_x) * 180.0 /
                std::numbers::pi;
            std::cout << "Configuration restaurée depuis le checkpoint : angle du courant="
                      << restored_flow_angle << " degrés, mu=" << dynamic_viscosity
                      << " Pa.s, Lref=" << reference_length << " m, CFL=" << cfl << ".\n";
        } else {
            constexpr double density = 1.225;
            constexpr double pressure = 101325.0;
            if (!(command_line.mach >= 0.0) || !std::isfinite(command_line.mach)) {
                throw std::invalid_argument("--mach doit être fini et positif ou nul");
            }
            if (command_line.angle_of_attack_degrees.has_value() &&
                command_line.flow_angle_degrees.has_value()) {
                throw std::invalid_argument(
                    "--angle-of-attack et --flow-angle sont mutuellement exclusifs");
            }
            const double angle_of_attack_degrees =
                command_line.angle_of_attack_degrees.value_or(0.0);
            const double flow_angle_degrees = command_line.flow_angle_degrees.value_or(
                command_line.angle_of_attack_degrees.has_value() ? -angle_of_attack_degrees : 0.0);
            if (!std::isfinite(angle_of_attack_degrees) ||
                std::abs(angle_of_attack_degrees) >= 90.0) {
                throw std::invalid_argument(
                    "--angle-of-attack doit être fini et strictement compris entre -90 et 90 "
                    "degrés");
            }
            if (!std::isfinite(flow_angle_degrees) || std::abs(flow_angle_degrees) >= 90.0) {
                throw std::invalid_argument(
                    "--flow-angle doit être fini et strictement compris entre -90 et 90 degrés");
            }
            if (!(command_line.viscosity >= 0.0) || !std::isfinite(command_line.viscosity)) {
                throw std::invalid_argument("--viscosity doit être finie et positive ou nulle");
            }
            const double acoustic_speed = std::sqrt(gas.heat_capacity_ratio * pressure / density);
            const double reference_speed = command_line.mach * acoustic_speed;
            const double flow_angle_radians = flow_angle_degrees * std::numbers::pi / 180.0;
            target_reference = {density, reference_speed * std::cos(flow_angle_radians),
                                reference_speed * std::sin(flow_angle_radians), pressure};
            dynamic_viscosity = command_line.viscosity;
            if (command_line.reynolds_number.has_value()) {
                if (!(command_line.reynolds_number.value() > 0.0) ||
                    !std::isfinite(command_line.reynolds_number.value())) {
                    throw std::invalid_argument("--reynolds doit être fini et strictement positif");
                }
                if (command_line.viscosity > 0.0) {
                    throw std::invalid_argument(
                        "--reynolds et --viscosity ne peuvent pas être activés ensemble");
                }
                if (!(reference_speed > 0.0)) {
                    throw std::invalid_argument("--reynolds exige un Mach strictement positif");
                }
                dynamic_viscosity = density * reference_speed * reference_length /
                                    command_line.reynolds_number.value();
                std::cout << "Re=" << command_line.reynolds_number.value()
                          << " imposé avec L=" << reference_length
                          << " m : viscosité dynamique=" << dynamic_viscosity << " Pa.s.\n";
            }
            if (command_line.angle_of_attack_degrees.has_value()) {
                std::cout << "Incidence aérodynamique=" << angle_of_attack_degrees
                          << " degrés : profil fixe, vecteur de courant incliné de "
                          << flow_angle_degrees << " degrés.\n";
            } else if (command_line.flow_angle_degrees.has_value()) {
                std::cout << "Angle direct du courant=" << flow_angle_degrees << " degrés.\n";
            }
            subgrid_scale = make_subgrid_scale_properties(command_line);
        }
        pde::PrimitiveState initial_reference = target_reference;
        if (startup_time > 0.0) {
            initial_reference = isentropic_startup_state(target_reference, gas, 0.0);
        }
        if (subgrid_scale.enabled() && !(dynamic_viscosity > 0.0)) {
            throw std::invalid_argument(
                "--sgs-model vreman exige une viscosité moléculaire strictement positive");
        }
        auto boundaries = pde::app::make_name_based_boundary_conditions(
            mesh, dynamic_viscosity > 0.0 || subgrid_scale.enabled());
        const std::string checkpoint_configuration =
            pde::app::serialize_compressible_run_configuration(
                {gas, target_reference, dynamic_viscosity, prandtl_number, subgrid_scale,
                 startup_time, cfl, reference_length});
        pde::CompressibleFiniteVolumeOperator spatial_operator(
            mesh, gas, {dynamic_viscosity, prandtl_number}, std::move(boundaries),
            initial_reference, subgrid_scale);
        if (subgrid_scale.enabled()) {
            std::cout << "SGS Vreman activé : Cv=" << subgrid_scale.vreman_coefficient
                      << ", Pr_t=" << subgrid_scale.turbulent_prandtl_number
                      << ", filtre tensoriel G=12M. Avertissement : le backend 2D vérifie "
                         "l'algèbre mais ne constitue pas une LES physique qualifiée.\n";
        }
        pde::CompressibleSolver solver(mesh, std::move(spatial_operator), gas);
        if (input_checkpoint.has_value()) {
            if (!command_line.restart_path.empty()) {
                pde::validate_compressible_checkpoint_compatibility(input_checkpoint.value(), mesh,
                                                                    gas, checkpoint_configuration);
                solver.restore(input_checkpoint->solution,
                               {input_checkpoint->accepted_step_count, input_checkpoint->time});
                std::cout << "Restart strict chargé : pas=" << input_checkpoint->accepted_step_count
                          << ", t=" << input_checkpoint->time << " s.\n";
            } else {
                pde::validate_compressible_checkpoint_compatibility(
                    input_checkpoint.value(), mesh, gas, input_checkpoint->configuration);
                if (startup_time > 0.0) {
                    throw std::invalid_argument(
                        "--warm-start n'accepte pas encore --startup-time ; utilisez une "
                        "continuation sans rampe ou un restart strict");
                }
                solver.restore(input_checkpoint->solution, {});
                std::cout << "Warm start chargé : champ conservatif réutilisé, horloge remise à "
                             "zéro et configuration courante appliquée.\n";
            }
        } else {
            solver.initialize([&](pde::Vec2 point) {
                if (!command_line.mesh_path.empty() || startup_time > 0.0) {
                    return initial_reference;
                }
                const double radius_squared =
                    (point.x - 0.35) * (point.x - 0.35) + (point.y - 0.5) * (point.y - 0.5);
                const double perturbation = 0.02 * std::exp(-radius_squared / 0.01);
                auto state = target_reference;
                state.density *= 1.0 + perturbation;
                return state;
            });
        }

        double final_time = command_line.final_time;
        if (!command_line.restart_path.empty() && !command_line.final_time_explicit) {
            final_time = solver.clock().time;
            std::cout << "Aucun --time fourni : export immédiat de l'état restauré.\n";
        }

        pde::ReferenceStateSchedule reference_state_schedule;
        if (startup_time > 0.0) {
            reference_state_schedule = [target_reference, gas, startup_time](double time) {
                const double normalized_time = std::clamp(time / startup_time, 0.0, 1.0);
                const double ramp = normalized_time * normalized_time * normalized_time *
                                    (10.0 + normalized_time * (-15.0 + 6.0 * normalized_time));
                return isentropic_startup_state(target_reference, gas, ramp);
            };
            std::cout << "Démarrage progressif : courant imposé par une rampe quintique sur "
                      << startup_time << " s.\n";
        }

        pde::StepObserver live_observer;
#if PDE_HAS_LIVE_VIEWER
        std::unique_ptr<pde::app::LiveViewer> live_viewer;
        std::optional<pde::Mesh2d> live_solid_mesh;
        std::unique_ptr<pde::app::StaticFsiProblem> live_static_problem;
        std::optional<pde::app::StaticFsiSolution> latest_live_static_solution;
        std::optional<std::uint64_t> latest_live_static_step;
        const double live_solid_pressure_reference =
            command_line.live_solid_pressure_reference.value_or(target_reference.pressure);
        if (command_line.live) {
            pde::app::LiveViewerOptions viewer_options{
                .field = pde::app::parse_live_field(command_line.live_field),
                .update_interval = command_line.live_every,
                .width = command_line.live_width,
                .height = command_line.live_height,
                .show_velocity_vectors = command_line.live_vectors,
                .structural_field = live_solid_display_field,
            };
            if (live_solid_enabled) {
                live_solid_mesh.emplace(pde::GmshReader::read(command_line.live_solid_mesh_path));
                std::vector<pde::WallFaceLoad> reference_loads = solver.compute_wall_face_loads();
                if (!command_line.live_solid_absolute_pressure) {
                    pde::subtract_uniform_reference_pressure(mesh, live_solid_pressure_reference,
                                                             reference_loads);
                }
                live_static_problem = std::make_unique<pde::app::StaticFsiProblem>(
                    mesh, live_solid_mesh.value(), command_line.live_solid_material,
                    reference_loads, command_line.live_solid_interface_tolerance,
                    command_line.live_solid_conjugate_gradient);
                live_viewer = std::make_unique<pde::app::LiveViewer>(
                    mesh, gas, target_reference, live_solid_mesh.value(), viewer_options);
                std::cout << "Vue couplée activée : " << command_line.live_field << " fluide et "
                          << pde::app::structural_display_field_name(live_solid_display_field)
                          << " structurel quasi-statique, "
                          << live_static_problem->interface_map().face_pairs.size()
                          << " arêtes conformes, écart maximal="
                          << live_static_problem->interface_map().maximum_endpoint_gap << " m.\n";
                if (command_line.live_solid_absolute_pressure) {
                    std::cout << "Charge structurelle absolue : référence sous vide.\n";
                } else {
                    std::cout << "Charge structurelle incrémentale : p_ref="
                              << live_solid_pressure_reference << " Pa.\n";
                }
            } else {
                live_viewer = std::make_unique<pde::app::LiveViewer>(mesh, gas, target_reference,
                                                                     viewer_options);
            }
            live_observer = [&](std::uint64_t step, double time,
                                const pde::Field<pde::compressible_component_count>& solution) {
                if (!live_static_problem) {
                    live_viewer->update(step, time, solution);
                    return;
                }
                if (!live_viewer->wants_update(step)) {
                    return;
                }
                std::vector<pde::WallFaceLoad> fluid_loads = solver.compute_wall_face_loads();
                if (!command_line.live_solid_absolute_pressure) {
                    pde::subtract_uniform_reference_pressure(mesh, live_solid_pressure_reference,
                                                             fluid_loads);
                }
                latest_live_static_solution = live_static_problem->solve(fluid_loads);
                latest_live_static_step = step;
                live_viewer->update(
                    step, time, solution,
                    structural_display_values(latest_live_static_solution->cell_fields,
                                              live_solid_display_field),
                    true);
            };
        }
#else
        if (command_line.live) {
            throw std::runtime_error(
                "--live indisponible : reconfigurez avec SFML 3 et "
                "-DPDE_ENABLE_LIVE_VIEWER=ON");
        }
#endif

        const auto update_checkpoint_record =
            [&](std::uint64_t step, double time,
                const pde::Field<pde::compressible_component_count>& solution) {
                const bool installed = pde::write_compressible_checkpoint_record_atomic(
                    command_line.checkpoint_record_path, mesh, solution, gas, step, time,
                    checkpoint_configuration);
                std::cout << (installed ? "Checkpoint record avancé"
                                        : "Checkpoint record déjà aussi avancé ou plus avancé")
                          << " : pas=" << step << ", t=" << time
                          << ", fichier=" << command_line.checkpoint_record_path << '\n';
            };

        std::uint64_t last_checkpoint_step = solver.clock().accepted_step_count;
        pde::StepObserver observer;
        if (live_observer || command_line.checkpoint_every > 0U) {
            observer = [&](std::uint64_t step, double time,
                           const pde::Field<pde::compressible_component_count>& solution) {
                if (live_observer) {
                    live_observer(step, time, solution);
                }
                if (command_line.checkpoint_every > 0U && step != last_checkpoint_step &&
                    step % command_line.checkpoint_every == 0U) {
                    pde::write_compressible_checkpoint_atomic(command_line.checkpoint_path, mesh,
                                                              solution, gas, step, time,
                                                              checkpoint_configuration);
                    update_checkpoint_record(step, time, solution);
                    last_checkpoint_step = step;
                    std::cout << "Checkpoint intermédiaire : pas=" << step << ", t=" << time
                              << ", fichier=" << command_line.checkpoint_path << '\n';
                }
            };
        }

        const auto statistics = solver.run({cfl, final_time, command_line.maximum_steps}, observer,
                                           reference_state_schedule);
        if (!command_line.checkpoint_path.empty()) {
            const std::filesystem::path& checkpoint_output = command_line.checkpoint_path;
            const auto clock = solver.clock();
            pde::write_compressible_checkpoint_atomic(checkpoint_output, mesh, solver.solution(),
                                                      gas, clock.accepted_step_count, clock.time,
                                                      checkpoint_configuration);
            update_checkpoint_record(clock.accepted_step_count, clock.time, solver.solution());
            last_checkpoint_step = clock.accepted_step_count;
            std::cout << "Checkpoint final : pas=" << clock.accepted_step_count
                      << ", t=" << clock.time << ", fichier=" << checkpoint_output << '\n';
        }
        const double output_reference_speed_squared =
            target_reference.velocity_x * target_reference.velocity_x +
            target_reference.velocity_y * target_reference.velocity_y;
        const std::optional<pde::PrimitiveState> output_reference =
            output_reference_speed_squared > 0.0
                ? std::optional<pde::PrimitiveState>{target_reference}
                : std::nullopt;
        if (command_line.report_forces) {
            const auto loads =
                solver.compute_aerodynamic_loads({target_reference, reference_length});
            std::cout << "Charges aérodynamiques instantanées (" << loads.wall_face_count
                      << " faces) : CL=" << loads.total.lift_coefficient
                      << ", CD=" << loads.total.drag_coefficient
                      << ", pression(CL/CD)=" << loads.pressure.lift_coefficient << '/'
                      << loads.pressure.drag_coefficient
                      << ", visqueux(CL/CD)=" << loads.viscous.lift_coefficient << '/'
                      << loads.viscous.drag_coefficient << ".\n";
        }
        pde::CompressibleFlowDiagnostics flow_diagnostics(mesh);
        flow_diagnostics.update(solver.solution(), gas);
        pde::write_legacy_vtk(
            command_line.output_path, mesh, solver.solution(), gas, output_reference,
            {flow_diagnostics.density_gradient_magnitude(), flow_diagnostics.vorticity()});
        std::cout << "Simulation terminée : " << mesh.cell_count() << " cellules, "
                  << statistics.step_count << " nouveaux pas (total " << statistics.final_step_count
                  << "), t=" << statistics.final_time << ", sortie=" << command_line.output_path
                  << '\n';
        if (statistics.center_fallback_count > 0U) {
            std::cout << "Avertissement : " << statistics.center_fallback_count
                      << " replis de déconvolution P2 vers la moyenne de cellule ; maximum "
                      << statistics.maximum_center_fallbacks_per_residual
                      << " sur une évaluation du résidu.\n";
        }
        if (subgrid_scale.enabled()) {
            const auto& diagnostics = statistics.maximum_subgrid_diagnostics;
            std::cout << "Diagnostics SGS maximaux : cellules actives="
                      << diagnostics.active_cell_count
                      << ", nu_t,max=" << diagnostics.maximum_kinematic_viscosity
                      << " m2/s, <nu_t>_A,max="
                      << diagnostics.area_weighted_mean_kinematic_viscosity
                      << " m2/s, mu_t,max=" << diagnostics.maximum_dynamic_viscosity
                      << " Pa.s, max(mu_t/mu)="
                      << diagnostics.maximum_dynamic_to_molecular_viscosity_ratio
                      << ", dissipation intégrée max=" << diagnostics.integrated_dissipation
                      << " W/m.\n";
        }
#if PDE_HAS_LIVE_VIEWER
        if (live_viewer) {
            if (live_static_problem) {
                if (!latest_live_static_step.has_value() ||
                    latest_live_static_step.value() != statistics.final_step_count) {
                    std::vector<pde::WallFaceLoad> fluid_loads = solver.compute_wall_face_loads();
                    if (!command_line.live_solid_absolute_pressure) {
                        pde::subtract_uniform_reference_pressure(
                            mesh, live_solid_pressure_reference, fluid_loads);
                    }
                    latest_live_static_solution = live_static_problem->solve(fluid_loads);
                    latest_live_static_step = statistics.final_step_count;
                }
                if (live_viewer->is_open()) {
                    live_viewer->update(
                        statistics.final_step_count, statistics.final_time, solver.solution(),
                        structural_display_values(latest_live_static_solution->cell_fields,
                                                  live_solid_display_field),
                        true);
                }
                if (!command_line.live_solid_output_path.empty()) {
                    const pde::app::StructuralCellFields& fields =
                        latest_live_static_solution->cell_fields;
                    pde::write_legacy_structural_vtk(
                        command_line.live_solid_output_path, live_solid_mesh.value(),
                        live_static_problem->structural_space(),
                        latest_live_static_solution->displacement,
                        latest_live_static_solution->structural_force,
                        {fields.strain_xx, fields.strain_yy, fields.engineering_shear_xy,
                         fields.stress_xx, fields.stress_yy, fields.stress_xy, fields.von_mises});
                    std::cout << "Instantané structurel final : "
                              << command_line.live_solid_output_path << '\n';
                }
            } else {
                live_viewer->update(statistics.final_step_count, statistics.final_time,
                                    solver.solution(), true);
            }
            std::cout << "SFML : " << live_viewer->displayed_frames()
                      << " images affichées pendant le calcul.\n";
            if (command_line.live_hold && live_viewer->is_open()) {
                std::cout << "Fermez la fenêtre temps réel ou appuyez sur Échap pour terminer.\n";
                live_viewer->wait_until_closed();
            }
        }
#endif
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Erreur : " << error.what() << '\n';
        return 1;
    }
}
