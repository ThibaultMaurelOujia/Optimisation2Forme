#include "pde/io/volume_vtk.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>

#include "vtk_atomic.hpp"

namespace pde {
namespace {

void check_fields(const VolumeFields& fields, std::size_t count) {
    const auto check = [count](std::string_view name, std::span<const double> values) {
        if (name.empty() && values.empty()) {
            return;
        }
        constexpr std::string_view valid =
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-";
        if (name.empty() || name.find_first_not_of(valid) != std::string_view::npos ||
            values.size() != count ||
            !std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); })) {
            throw std::invalid_argument("nom, taille ou valeur invalide pour un champ VTK 3D");
        }
    };
    check(fields.scalar_name, fields.scalar);
    check(fields.vector_name, fields.x);
    check(fields.vector_name, fields.y);
    check(fields.vector_name, fields.z);
    if (!fields.scalar_name.empty() && fields.scalar_name == fields.vector_name) {
        throw std::invalid_argument("noms de champs VTK 3D identiques");
    }
}

void write_fields(std::ofstream& output, std::string_view location, std::size_t count,
                  const VolumeFields& fields) {
    if (fields.scalar.empty() && fields.x.empty()) {
        return;
    }
    output << location << ' ' << count << '\n';
    if (!fields.scalar.empty()) {
        output << "SCALARS " << fields.scalar_name << " double 1\nLOOKUP_TABLE default\n";
        for (const double value : fields.scalar) {
            output << value << '\n';
        }
    }
    if (!fields.x.empty()) {
        output << "VECTORS " << fields.vector_name << " double\n";
        for (std::size_t i = 0; i < count; ++i) {
            output << fields.x[i] << ' ' << fields.y[i] << ' ' << fields.z[i] << '\n';
        }
    }
}

}  // namespace

void write_volume_vtk(const std::filesystem::path& path, const Mesh3d& mesh, VolumeFields nodes,
                      VolumeFields cells) {
    mesh.validate();
    check_fields(nodes, mesh.node_count());
    check_fields(cells, mesh.cell_count());
    const auto connectivity_size = mesh.cell_nodes.size() + mesh.cell_count();
    constexpr auto legacy_max = std::numeric_limits<std::int32_t>::max();
    if (connectivity_size > legacy_max || mesh.node_count() > legacy_max) {
        throw std::length_error("indices trop grands pour une sortie VTK legacy");
    }
    vtk_detail::write_atomic_text_file(path, [&](std::ofstream& out) {
        out.imbue(std::locale::classic());
        out << std::setprecision(17);
        out << "# vtk DataFile Version 3.0\nPDE volumes\nASCII\nDATASET UNSTRUCTURED_GRID\n";
        out << "POINTS " << mesh.node_count() << " double\n";
        for (Index n = 0; n < mesh.node_count(); ++n) {
            out << mesh.node_x[n] << ' ' << mesh.node_y[n] << ' ' << mesh.node_z[n] << '\n';
        }
        out << "CELLS " << mesh.cell_count() << ' ' << connectivity_size << '\n';
        for (Index c = 0; c < mesh.cell_count(); ++c) {
            const auto vertices = mesh.nodes_of_cell(c);
            out << vertices.size();
            for (const Index n : vertices) {
                out << ' ' << n;
            }
            out << '\n';
        }
        out << "CELL_TYPES " << mesh.cell_count() << '\n';
        for (Index c = 0; c < mesh.cell_count(); ++c) {
            // Le parcours des deux bases est celui de VTK_WEDGE et VTK_HEXAHEDRON.
            out << (mesh.nodes_of_cell(c).size() == 6U ? "13\n" : "12\n");
        }
        write_fields(out, "POINT_DATA", mesh.node_count(), nodes);
        write_fields(out, "CELL_DATA", mesh.cell_count(), cells);
    });
}

}  // namespace pde
