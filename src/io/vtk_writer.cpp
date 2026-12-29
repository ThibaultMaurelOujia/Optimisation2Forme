#include "pde/io/vtk_writer.hpp"

#if defined(_WIN32)
#include "windows_temporary_file.hpp"
#else
#include <unistd.h>
#endif

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace pde {
namespace {

struct PreparedCellFields {
    std::vector<PrimitiveState> primitive;
    std::vector<double> mach;
    std::vector<double> pressure_coefficient;
};

#if !defined(_WIN32)
std::filesystem::path create_unique_temporary_file(const std::filesystem::path& target) {
    const std::filesystem::path template_path =
        target.parent_path() / ("." + target.filename().string() + ".partial.XXXXXX");
    std::string template_text = template_path.string();
    std::vector<char> writable_template(template_text.begin(), template_text.end());
    writable_template.push_back('\0');

    errno = 0;
    const int descriptor = ::mkstemp(writable_template.data());
    if (descriptor < 0) {
        const std::error_code error(errno, std::generic_category());
        throw std::runtime_error("impossible de créer la sortie VTK temporaire : " +
                                 error.message());
    }
    const std::filesystem::path temporary{writable_template.data()};
    if (::close(descriptor) != 0) {
        const std::error_code error(errno, std::generic_category());
        std::error_code removal_error;
        std::filesystem::remove(temporary, removal_error);
        throw std::runtime_error("impossible de fermer la sortie VTK temporaire : " +
                                 error.message());
    }
    return temporary;
}
#endif

void validate_diagnostic(std::span<const double> values, std::size_t cell_count,
                         std::string_view name) {
    if (!values.empty() && values.size() != cell_count) {
        throw std::invalid_argument("taille du diagnostic " + std::string(name) +
                                    " incompatible avec la sortie VTK");
    }
    for (const double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("diagnostic VTK non fini : " + std::string(name));
        }
    }
}

void validate_mesh_for_vtk(const Mesh2d& mesh) {
    mesh.validate();
    for (std::size_t node = 0; node < mesh.node_count(); ++node) {
        if (!std::isfinite(mesh.node_x[node]) || !std::isfinite(mesh.node_y[node])) {
            throw std::invalid_argument("coordonnée de maillage non finie pour la sortie VTK");
        }
    }
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        if (nodes.size() != 3U && nodes.size() != 4U) {
            throw std::runtime_error("VTK legacy : cellule autre que triangle/quadrilatère");
        }
        for (const Index node : nodes) {
            if (node >= mesh.node_count()) {
                throw std::runtime_error("VTK legacy : indice de nœud hors du maillage");
            }
        }
    }
}

void write_unstructured_grid(std::ofstream& output, const Mesh2d& mesh, std::string_view title) {
    output << std::setprecision(17);
    output << "# vtk DataFile Version 3.0\n" << title << "\nASCII\nDATASET UNSTRUCTURED_GRID\n";
    output << "POINTS " << mesh.node_count() << " double\n";
    for (std::size_t node = 0; node < mesh.node_count(); ++node) {
        output << mesh.node_x[node] << ' ' << mesh.node_y[node] << " 0\n";
    }
    output << "CELLS " << mesh.cell_count() << ' ' << mesh.cell_nodes.size() + mesh.cell_count()
           << '\n';
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        output << nodes.size();
        for (const Index node : nodes) {
            output << ' ' << node;
        }
        output << '\n';
    }
    output << "CELL_TYPES " << mesh.cell_count() << '\n';
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        output << (mesh.nodes_of_cell(cell).size() == 3U ? "5\n" : "9\n");
    }
}

template <typename WriteContents>
void write_atomic_text_file(const std::filesystem::path& path, WriteContents&& write_contents) {
#if defined(_WIN32)
    windows_io::TemporaryFile file(path, true);
    const auto& temporary = file.path();
    {
#else
    const std::filesystem::path temporary = create_unique_temporary_file(path);
    try {
#endif
        std::ofstream output(temporary, std::ios::out | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("impossible d'ouvrir la sortie VTK temporaire : " +
                                     temporary.string());
        }
        write_contents(output);
        output.flush();
        if (!output) {
            throw std::runtime_error("échec pendant l'écriture VTK temporaire : " +
                                     temporary.string());
        }
        output.close();
        if (!output) {
            throw std::runtime_error("échec pendant la fermeture VTK temporaire : " +
                                     temporary.string());
        }

#if defined(_WIN32)
        file.install(path);
#else
        std::error_code rename_error;
        std::filesystem::rename(temporary, path, rename_error);
        if (rename_error) {
            throw std::runtime_error("impossible d'installer atomiquement la sortie VTK : " +
                                     rename_error.message());
        }
    } catch (...) {
        std::error_code removal_error;
        std::filesystem::remove(temporary, removal_error);
        throw;
#endif
    }
}

PreparedCellFields prepare_cell_fields(const Mesh2d& mesh,
                                       const Field<compressible_component_count>& solution,
                                       const IdealGas& gas,
                                       std::optional<PrimitiveState> reference_state) {
    PreparedCellFields fields;
    fields.primitive.reserve(mesh.cell_count());
    fields.mach.reserve(mesh.cell_count());

    std::optional<double> reference_dynamic_pressure;
    if (reference_state.has_value()) {
        // Cette conversion applique le même contrat physique que les états
        // du calcul avant toute création de fichier temporaire.
        static_cast<void>(primitive_to_conservative(*reference_state, gas));
        const double reference_speed_squared =
            reference_state->velocity_x * reference_state->velocity_x +
            reference_state->velocity_y * reference_state->velocity_y;
        const double dynamic_pressure = 0.5 * reference_state->density * reference_speed_squared;
        if (!(dynamic_pressure > 0.0) || !std::isfinite(dynamic_pressure)) {
            throw std::invalid_argument(
                "état de référence invalide pour le coefficient de pression VTK");
        }
        reference_dynamic_pressure = dynamic_pressure;
        fields.pressure_coefficient.reserve(mesh.cell_count());
    }

    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const PrimitiveState primitive = conservative_to_primitive(solution.value(cell), gas);
        const double cell_mach =
            std::hypot(primitive.velocity_x, primitive.velocity_y) / sound_speed(primitive, gas);
        if (!std::isfinite(cell_mach)) {
            throw std::runtime_error("nombre de Mach non fini pour la sortie VTK");
        }
        fields.primitive.push_back(primitive);
        fields.mach.push_back(cell_mach);
        if (reference_dynamic_pressure.has_value()) {
            const double pressure_coefficient = (primitive.pressure - reference_state->pressure) /
                                                reference_dynamic_pressure.value();
            if (!std::isfinite(pressure_coefficient)) {
                throw std::runtime_error("coefficient de pression non fini pour la sortie VTK");
            }
            fields.pressure_coefficient.push_back(pressure_coefficient);
        }
    }
    return fields;
}

}  // namespace

void write_legacy_vtk(const std::filesystem::path& path, const Mesh2d& mesh,
                      const Field<compressible_component_count>& solution, const IdealGas& gas,
                      std::optional<PrimitiveState> reference_state,
                      VtkFlowDiagnostics diagnostics) {
    if (path.empty() || path.filename().empty()) {
        throw std::invalid_argument("chemin de sortie VTK vide");
    }
    validate_mesh_for_vtk(mesh);
    gas.validate();
    if (solution.size() != mesh.cell_count()) {
        throw std::invalid_argument("taille de solution incompatible avec la sortie VTK");
    }
    validate_diagnostic(diagnostics.density_gradient_magnitude, mesh.cell_count(),
                        "density_gradient_magnitude");
    validate_diagnostic(diagnostics.vorticity, mesh.cell_count(), "vorticity");
    const PreparedCellFields fields = prepare_cell_fields(mesh, solution, gas, reference_state);

    write_atomic_text_file(path, [&](std::ofstream& output) {
        write_unstructured_grid(output, mesh, "PDE compressible 2D");
        output << "CELL_DATA " << mesh.cell_count() << '\n';

        const auto write_scalar = [&](std::string_view name, const auto& getter) {
            output << "SCALARS " << name << " double 1\nLOOKUP_TABLE default\n";
            for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
                output << getter(cell) << '\n';
            }
        };
        write_scalar("density", [&](Index cell) { return fields.primitive[cell].density; });
        write_scalar("pressure", [&](Index cell) { return fields.primitive[cell].pressure; });
        write_scalar("mach", [&](Index cell) { return fields.mach[cell]; });
        if (!fields.pressure_coefficient.empty()) {
            write_scalar("pressure_coefficient",
                         [&](Index cell) { return fields.pressure_coefficient[cell]; });
        }
        const auto write_precomputed_scalar = [&](std::string_view name,
                                                  std::span<const double> values) {
            if (values.empty()) {
                return;
            }
            output << "SCALARS " << name << " double 1\nLOOKUP_TABLE default\n";
            for (const double value : values) {
                output << value << '\n';
            }
        };
        write_precomputed_scalar("density_gradient_magnitude",
                                 diagnostics.density_gradient_magnitude);
        write_precomputed_scalar("vorticity", diagnostics.vorticity);
        output << "VECTORS velocity double\n";
        for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
            const PrimitiveState& primitive = fields.primitive[cell];
            output << primitive.velocity_x << ' ' << primitive.velocity_y << " 0\n";
        }
    });
}

void write_legacy_structural_vtk(const std::filesystem::path& path, const Mesh2d& mesh,
                                 const Field<2U>& displacement, const Field<2U>& nodal_force,
                                 VtkStructuralCellFields cell_fields) {
    if (path.empty() || path.filename().empty()) {
        throw std::invalid_argument("chemin de sortie VTK structure vide");
    }
    validate_mesh_for_vtk(mesh);
    if (displacement.size() != mesh.node_count() || nodal_force.size() != mesh.node_count()) {
        throw std::invalid_argument("taille de champ nodal incompatible avec la sortie structure");
    }
    for (Index node = 0; node < mesh.node_count(); ++node) {
        for (std::size_t component = 0U; component < 2U; ++component) {
            if (!std::isfinite(displacement(component, node)) ||
                !std::isfinite(nodal_force(component, node))) {
                throw std::invalid_argument("champ nodal structure non fini");
            }
        }
    }
    const std::array<std::pair<std::string_view, std::span<const double>>, 7U> scalars{{
        {"strain_xx", cell_fields.strain_xx},
        {"strain_yy", cell_fields.strain_yy},
        {"engineering_shear_xy", cell_fields.engineering_shear_xy},
        {"stress_xx", cell_fields.stress_xx},
        {"stress_yy", cell_fields.stress_yy},
        {"stress_xy", cell_fields.stress_xy},
        {"von_mises", cell_fields.von_mises},
    }};
    for (const auto& [name, values] : scalars) {
        validate_diagnostic(values, mesh.cell_count(), name);
        if (values.empty()) {
            throw std::invalid_argument("champ cellulaire structure absent : " + std::string(name));
        }
    }

    write_atomic_text_file(path, [&](std::ofstream& output) {
        write_unstructured_grid(output, mesh, "PDE élasticité linéaire 2D");
        output << "POINT_DATA " << mesh.node_count() << '\n';
        output << "VECTORS displacement double\n";
        for (Index node = 0; node < mesh.node_count(); ++node) {
            output << displacement(0U, node) << ' ' << displacement(1U, node) << " 0\n";
        }
        output << "VECTORS transferred_force double\n";
        for (Index node = 0; node < mesh.node_count(); ++node) {
            output << nodal_force(0U, node) << ' ' << nodal_force(1U, node) << " 0\n";
        }
        output << "CELL_DATA " << mesh.cell_count() << '\n';
        for (const auto& [name, values] : scalars) {
            output << "SCALARS " << name << " double 1\nLOOKUP_TABLE default\n";
            for (const double value : values) {
                output << value << '\n';
            }
        }
    });
}

void write_legacy_structural_vtk(const std::filesystem::path& path, const Mesh2d& linear_mesh,
                                 const fem::TriangleP2Space& space, const Field<2U>& displacement,
                                 const Field<2U>& nodal_force,
                                 VtkStructuralCellFields cell_fields) {
    if (path.empty() || path.filename().empty()) {
        throw std::invalid_argument("chemin de sortie VTK structure P2 vide");
    }
    space.validate(linear_mesh);
    if (displacement.size() != space.node_count() || nodal_force.size() != space.node_count()) {
        throw std::invalid_argument("taille de champ nodal incompatible avec la sortie P2");
    }
    for (Index node = 0U; node < space.node_count(); ++node) {
        for (std::size_t component = 0U; component < 2U; ++component) {
            if (!std::isfinite(displacement(component, node)) ||
                !std::isfinite(nodal_force(component, node))) {
                throw std::invalid_argument("champ nodal structure P2 non fini");
            }
        }
    }
    const std::array<std::pair<std::string_view, std::span<const double>>, 7U> scalars{{
        {"strain_xx", cell_fields.strain_xx},
        {"strain_yy", cell_fields.strain_yy},
        {"engineering_shear_xy", cell_fields.engineering_shear_xy},
        {"stress_xx", cell_fields.stress_xx},
        {"stress_yy", cell_fields.stress_yy},
        {"stress_xy", cell_fields.stress_xy},
        {"von_mises", cell_fields.von_mises},
    }};
    for (const auto& [name, values] : scalars) {
        validate_diagnostic(values, space.cell_count(), name);
        if (values.empty()) {
            throw std::invalid_argument("champ cellulaire structure P2 absent : " +
                                        std::string(name));
        }
    }

    write_atomic_text_file(path, [&](std::ofstream& output) {
        output << std::setprecision(17);
        output << "# vtk DataFile Version 3.0\n";
        output << "PDE élasticité quadratique P2 2D\n";
        output << "ASCII\n";
        output << "DATASET UNSTRUCTURED_GRID\n";
        output << "POINTS " << space.node_count() << " double\n";
        for (Index node = 0U; node < space.node_count(); ++node) {
            output << space.node_x[node] << ' ' << space.node_y[node] << " 0\n";
        }
        output << "CELLS " << space.cell_count() << ' ' << 7U * space.cell_count() << '\n';
        for (Index cell = 0U; cell < space.cell_count(); ++cell) {
            output << "6";
            for (const Index node : space.nodes_of_cell(cell)) {
                output << ' ' << node;
            }
            output << '\n';
        }
        output << "CELL_TYPES " << space.cell_count() << '\n';
        for (Index cell = 0U; cell < space.cell_count(); ++cell) {
            output << "22\n";
        }
        output << "POINT_DATA " << space.node_count() << '\n';
        output << "VECTORS displacement double\n";
        for (Index node = 0U; node < space.node_count(); ++node) {
            output << displacement(0U, node) << ' ' << displacement(1U, node) << " 0\n";
        }
        output << "VECTORS transferred_force double\n";
        for (Index node = 0U; node < space.node_count(); ++node) {
            output << nodal_force(0U, node) << ' ' << nodal_force(1U, node) << " 0\n";
        }
        output << "CELL_DATA " << space.cell_count() << '\n';
        for (const auto& [name, values] : scalars) {
            output << "SCALARS " << name << " double 1\nLOOKUP_TABLE default\n";
            for (const double value : values) {
                output << value << '\n';
            }
        }
    });
}

}  // namespace pde
