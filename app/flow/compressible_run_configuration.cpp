#include "compressible_run_configuration.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace pde::app {
namespace {

constexpr std::string_view manifest_header = "pde-compressible-run-configuration-v2\n";
constexpr std::string_view legacy_manifest_header = "pde-compressible-run-configuration-v1\n";

std::unordered_map<std::string, std::string> parse_manifest_entries(std::string_view manifest) {
    if (manifest.starts_with(legacy_manifest_header)) {
        throw std::runtime_error(
            "manifest de configuration v1 incomplet : la longueur de référence de CL/CD est "
            "absente ; utilisez un warm-start explicite ou recréez le checkpoint");
    }
    if (!manifest.starts_with(manifest_header)) {
        throw std::runtime_error("version de configuration du checkpoint non prise en charge");
    }

    std::unordered_map<std::string, std::string> entries;
    std::size_t begin = manifest_header.size();
    while (begin < manifest.size()) {
        const std::size_t end = manifest.find('\n', begin);
        const std::size_t line_end = end == std::string_view::npos ? manifest.size() : end;
        const std::string_view line = manifest.substr(begin, line_end - begin);
        const std::size_t separator = line.find('=');
        if (separator == std::string_view::npos || separator == 0U ||
            separator + 1U >= line.size()) {
            throw std::runtime_error("entrée de configuration du checkpoint invalide");
        }
        const auto [iterator, inserted] = entries.emplace(std::string(line.substr(0U, separator)),
                                                          std::string(line.substr(separator + 1U)));
        static_cast<void>(iterator);
        if (!inserted) {
            throw std::runtime_error("clé dupliquée dans la configuration du checkpoint");
        }
        if (end == std::string_view::npos) {
            break;
        }
        begin = end + 1U;
    }
    return entries;
}

std::string_view required_manifest_value(
    const std::unordered_map<std::string, std::string>& entries, std::string_view key) {
    const auto iterator = entries.find(std::string(key));
    if (iterator == entries.end()) {
        throw std::runtime_error("clé absente de la configuration du checkpoint : " +
                                 std::string(key));
    }
    return iterator->second;
}

double required_manifest_double(const std::unordered_map<std::string, std::string>& entries,
                                std::string_view key) {
    const std::string text(required_manifest_value(entries, key));
    std::size_t parsed_size = 0U;
    double value = 0.0;
    try {
        value = std::stod(text, &parsed_size);
    } catch (const std::exception&) {
        throw std::runtime_error("valeur numérique invalide dans le checkpoint : " +
                                 std::string(key));
    }
    if (parsed_size != text.size() || !std::isfinite(value)) {
        throw std::runtime_error("valeur numérique invalide dans le checkpoint : " +
                                 std::string(key));
    }
    return value;
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

}  // namespace

void CompressibleRunConfiguration::validate() const {
    gas.validate();
    static_cast<void>(primitive_to_conservative(target_reference, gas));
    subgrid_scale.validate();
    if (!(dynamic_viscosity >= 0.0) || !std::isfinite(dynamic_viscosity) ||
        !(prandtl_number > 0.0) || !std::isfinite(prandtl_number) || !(startup_time >= 0.0) ||
        !std::isfinite(startup_time) || !(cfl > 0.0) || !std::isfinite(cfl) ||
        !(reference_length > 0.0) || !std::isfinite(reference_length)) {
        throw std::invalid_argument("paramètre physique invalide dans la configuration checkpoint");
    }
    if (prandtl_number != 0.72) {
        throw std::invalid_argument(
            "le manifest v2 ne prend en charge que le nombre de Prandtl 0.72");
    }
}

std::string serialize_compressible_run_configuration(
    const CompressibleRunConfiguration& configuration) {
    configuration.validate();
    std::ostringstream manifest;
    manifest << std::setprecision(17);
    manifest << manifest_header;
    manifest << "equations=compressible-navier-stokes-2d\n";
    manifest << "components=rho,rho_u,rho_v,rho_E\n";
    manifest << "spatial=p2-kexact-muscl-venkatakrishnan-hllc-v1\n";
    manifest << "temporal=ssp-rk2-v1\n";
    manifest << "gas.gamma=" << configuration.gas.heat_capacity_ratio << '\n';
    manifest << "gas.R=" << configuration.gas.gas_constant << '\n';
    manifest << "transport.mu=" << configuration.dynamic_viscosity << '\n';
    manifest << "transport.Pr=0.72\n";
    manifest << "sgs.model=" << static_cast<int>(configuration.subgrid_scale.model) << '\n';
    manifest << "sgs.vreman_coefficient=" << configuration.subgrid_scale.vreman_coefficient << '\n';
    manifest << "sgs.turbulent_prandtl=" << configuration.subgrid_scale.turbulent_prandtl_number
             << '\n';
    manifest << "farfield.rho=" << configuration.target_reference.density << '\n';
    manifest << "farfield.u=" << configuration.target_reference.velocity_x << '\n';
    manifest << "farfield.v=" << configuration.target_reference.velocity_y << '\n';
    manifest << "farfield.p=" << configuration.target_reference.pressure << '\n';
    manifest << "farfield.startup=isentropic-quintic-from-rest-v1\n";
    manifest << "farfield.startup_time=" << configuration.startup_time << '\n';
    manifest << "aerodynamics.reference_length=" << configuration.reference_length << '\n';
    manifest << "boundaries=name-convention-v1\n";
    manifest << "cfl=" << configuration.cfl << '\n';
    return manifest.str();
}

CompressibleRunConfiguration parse_compressible_run_configuration(std::string_view manifest,
                                                                  const IdealGas& checkpoint_gas) {
    const auto entries = parse_manifest_entries(manifest);
    if (required_manifest_value(entries, "equations") != "compressible-navier-stokes-2d" ||
        required_manifest_value(entries, "components") != "rho,rho_u,rho_v,rho_E" ||
        required_manifest_value(entries, "spatial") != "p2-kexact-muscl-venkatakrishnan-hllc-v1" ||
        required_manifest_value(entries, "temporal") != "ssp-rk2-v1" ||
        required_manifest_value(entries, "farfield.startup") != "isentropic-quintic-from-rest-v1" ||
        required_manifest_value(entries, "boundaries") != "name-convention-v1") {
        throw std::runtime_error("configuration numérique du checkpoint non prise en charge");
    }

    CompressibleRunConfiguration configuration;
    configuration.gas = checkpoint_gas;
    configuration.target_reference = {required_manifest_double(entries, "farfield.rho"),
                                      required_manifest_double(entries, "farfield.u"),
                                      required_manifest_double(entries, "farfield.v"),
                                      required_manifest_double(entries, "farfield.p")};
    configuration.dynamic_viscosity = required_manifest_double(entries, "transport.mu");
    configuration.prandtl_number = required_manifest_double(entries, "transport.Pr");
    const double subgrid_model = required_manifest_double(entries, "sgs.model");
    if (subgrid_model == 0.0) {
        configuration.subgrid_scale.model = SubgridScaleModel::None;
    } else if (subgrid_model == 1.0) {
        configuration.subgrid_scale.model = SubgridScaleModel::Vreman;
    } else {
        throw std::runtime_error("modèle SGS du checkpoint non pris en charge");
    }
    configuration.subgrid_scale.vreman_coefficient =
        required_manifest_double(entries, "sgs.vreman_coefficient");
    configuration.subgrid_scale.turbulent_prandtl_number =
        required_manifest_double(entries, "sgs.turbulent_prandtl");
    configuration.startup_time = required_manifest_double(entries, "farfield.startup_time");
    configuration.cfl = required_manifest_double(entries, "cfl");
    configuration.reference_length =
        required_manifest_double(entries, "aerodynamics.reference_length");

    const double manifest_gamma = required_manifest_double(entries, "gas.gamma");
    const double manifest_gas_constant = required_manifest_double(entries, "gas.R");
    if (manifest_gamma != checkpoint_gas.heat_capacity_ratio ||
        manifest_gas_constant != checkpoint_gas.gas_constant) {
        throw std::runtime_error("gaz du manifest incompatible avec l'en-tête du checkpoint");
    }
    try {
        configuration.validate();
    } catch (const std::invalid_argument& error) {
        throw std::runtime_error(std::string("configuration physique du checkpoint invalide : ") +
                                 error.what());
    }
    return configuration;
}

BoundaryConditionMap make_name_based_boundary_conditions(const Mesh2d& mesh, bool viscous) {
    BoundaryConditionMap result;
    for (Index face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] != invalid_index) {
            continue;
        }
        const std::int32_t tag = mesh.face_boundary_tag[face];
        const auto name_iterator = mesh.boundary_names.find(tag);
        const std::string original_name =
            name_iterator == mesh.boundary_names.end() ? "Boundary" : name_iterator->second;
        const std::string name = lowercase(original_name);
        BoundaryCondition condition = BoundaryCondition::Farfield;
        if (name.find("wall") != std::string::npos || name.find("airfoil") != std::string::npos ||
            name.find("paroi") != std::string::npos) {
            condition =
                viscous ? BoundaryCondition::AdiabaticNoSlipWall : BoundaryCondition::SlipWall;
        } else if (name.find("outlet") != std::string::npos ||
                   name.find("sortie") != std::string::npos) {
            condition = BoundaryCondition::Extrapolation;
        }
        result.set(tag, condition);
    }
    return result;
}

}  // namespace pde::app
