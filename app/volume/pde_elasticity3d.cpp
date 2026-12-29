#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "pde/core/parallel.hpp"
#include "pde/fem/elasticity3d.hpp"
#include "pde/io/gmsh_reader.hpp"
#include "pde/io/volume_vtk.hpp"
#include "strict_cli_parse.hpp"

namespace {

using namespace pde;
using namespace pde::fem;
using Clock = std::chrono::steady_clock;

struct Options {
    Index cells{8}, layers{1}, threads{0};
    double depth{1.0}, load{-1.0e4};
    SolidMaterial material{70.0e9, 0.30};
    std::filesystem::path mesh, vtk;
    std::optional<std::int32_t> clamp_tag;
    std::optional<bool> plane;
};

Options parse(int argc, char** argv) {
    Options config;
    bool specified_cells = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--plane-strain" || flag == "--full-3d") {
            if (config.plane.has_value()) throw std::invalid_argument("choisir un seul modèle");
            config.plane = flag == "--plane-strain";
            continue;
        }
        if (++i == argc) throw std::invalid_argument("valeur manquante pour " + std::string(flag));
        const std::string_view value(argv[i]);
        if (flag == "--cells") {
            config.cells = app::parse_unsigned_integer<Index>(value, flag);
            specified_cells = true;
        } else if (flag == "--layers")
            config.layers = app::parse_unsigned_integer<Index>(value, flag);
        else if (flag == "--threads")
            config.threads = app::parse_unsigned_integer<Index>(value, flag);
        else if (flag == "--depth")
            config.depth = app::parse_finite_double(value, flag);
        else if (flag == "--young")
            config.material.young_modulus = app::parse_finite_double(value, flag);
        else if (flag == "--poisson")
            config.material.poisson_ratio = app::parse_finite_double(value, flag);
        else if (flag == "--load-y")
            config.load = app::parse_finite_double(value, flag);
        else if (flag == "--mesh")
            config.mesh = value;
        else if (flag == "--vtk")
            config.vtk = value;
        else if (flag == "--clamp-tag") {
            const auto tag = app::parse_unsigned_integer<Index>(value, flag);
            if (tag > 2147483647U) throw std::invalid_argument("étiquette hors limites");
            config.clamp_tag = static_cast<std::int32_t>(tag);
        } else
            throw std::invalid_argument("option inconnue " + std::string(flag));
    }
    if (!config.cells || !config.layers || config.depth <= 0 ||
        config.mesh.empty() == config.clamp_tag.has_value() ||
        (!config.mesh.empty() && specified_cells)) {
        throw std::invalid_argument(
            "choisir --cells N ou --mesh fichier --clamp-tag T, dimensions positives");
    }
    if (config.plane.value_or(false) && config.layers != 1) {
        throw std::invalid_argument("--plane-strain exige une seule couche");
    }
    config.material.validate();
    return config;
}

std::vector<DirichletConstraint> supports(const Mesh3d& mesh, const Options& config) {
    const auto count = static_cast<Index>(mesh.node_count());
    const bool plane = config.plane.value_or(config.layers == 1);
    std::vector<bool> fixed(count, false);
    for (Index face = 0; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] != invalid_index) continue;
        if (config.clamp_tag ? mesh.face_boundary_tag[face] == *config.clamp_tag
                             : mesh.face_x[face] == 0) {
            for (const Index i : mesh.nodes_of_face(face)) fixed[i] = true;
        }
    }
    std::vector<DirichletConstraint> constraints;
    for (Index i = 0; i < count; ++i) {
        if (fixed[i]) {
            constraints.push_back({i, 0});
            constraints.push_back({count + i, 0});
        }
        if (fixed[i] || plane) constraints.push_back({2 * count + i, 0});
    }
    return constraints;
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

int run(const Options& config) {
    configure_parallel_execution(config.threads);
    const auto section = config.mesh.empty()
                             ? make_unit_square_triangular_mesh(config.cells, config.cells)
                             : GmshReader::read(config.mesh);
    const auto mesh = extrude_mesh(section, config.layers, config.depth);
    const auto start = Clock::now();
    auto matrix = assemble_elasticity3d(mesh, config.material);
    auto rhs = assemble_body_force3d(mesh, {0, config.load, 0});
    const auto constraints = supports(mesh, config);
    apply_elasticity3d_constraints(mesh, matrix, rhs, constraints);
    const double assembly = elapsed(start);
    const auto solve_start = Clock::now();
    const auto result = solve_conjugate_gradient(matrix, rhs);
    const double solve = elapsed(solve_start);
    std::cout << std::setprecision(12) << "cells=" << mesh.cell_count()
              << " dofs=" << matrix.dimension << " layers=" << config.layers
              << " plane_strain=" << config.plane.value_or(config.layers == 1)
              << " threads=" << parallel_thread_count() << " assembly_s=" << assembly
              << " solve_s=" << solve << " iterations=" << result.iteration_count
              << " residual=" << result.final_residual_norm
              << " target=" << result.target_residual_norm << '\n';
    if (!result.converged()) throw std::runtime_error("CG non convergé");
    const auto n = mesh.node_count();
    const auto u = std::span<const double>(result.solution);
    double maximum = 0;
    for (std::size_t i = 0; i < n; ++i)
        maximum = std::max(maximum, std::hypot(u[i], u[i + n], u[i + 2 * n]));
    std::vector<double> mises;
    for (const auto& stress : stress_3d(mesh, config.material, u))
        mises.push_back(stress.von_mises());
    std::cout << "max_displacement_m=" << maximum
              << " max_von_mises_Pa=" << *std::max_element(mises.begin(), mises.end()) << '\n';
    if (!config.vtk.empty()) {
        write_volume_vtk(
            config.vtk, mesh,
            VolumeFields{"", {}, "displacement", u.first(n), u.subspan(n, n), u.last(n)},
            VolumeFields{"von_mises", mises});
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "pde_elasticity3d [--cells N | --mesh section.msh --clamp-tag T] "
                         "[--layers K] [--depth m] [--plane-strain | --full-3d] "
                         "[--young Pa] [--poisson nu] [--load-y N/m^3] [--threads N] [--vtk "
                         "fichier.vtk]\n";
            return 0;
        }
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "pde_elasticity3d : " << e.what() << '\n';
        return 1;
    }
}
