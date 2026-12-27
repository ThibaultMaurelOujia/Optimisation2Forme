#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "pde/mesh/mesh.hpp"
#include "pde/numerics/reconstruction.hpp"

namespace {

std::uint64_t mix_bits(std::uint64_t value) noexcept {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

double signed_random(std::uint64_t value) noexcept {
    constexpr double inverse_53_bits = 1.0 / 9007199254740992.0;
    return 2.0 * (static_cast<double>(mix_bits(value) >> 11U) * inverse_53_bits) - 1.0;
}

pde::Mesh2d make_perturbed_mesh(pde::Index resolution) {
    const pde::Index nodes_per_direction = resolution + 1U;
    const std::size_t node_count =
        static_cast<std::size_t>(nodes_per_direction) * nodes_per_direction;
    std::vector<double> node_x(node_count);
    std::vector<double> node_y(node_count);
    const auto node_id = [nodes_per_direction](pde::Index i, pde::Index j) {
        return j * nodes_per_direction + i;
    };
    const double inverse_resolution = 1.0 / static_cast<double>(resolution);
    for (pde::Index j = 0; j < nodes_per_direction; ++j) {
        for (pde::Index i = 0; i < nodes_per_direction; ++i) {
            double x = static_cast<double>(i) * inverse_resolution;
            double y = static_cast<double>(j) * inverse_resolution;
            if (i > 0U && i < resolution && j > 0U && j < resolution) {
                const std::uint64_t key = (static_cast<std::uint64_t>(resolution) << 40U) ^
                                          (static_cast<std::uint64_t>(j) << 20U) ^
                                          static_cast<std::uint64_t>(i);
                x += 0.20 * inverse_resolution * signed_random(key);
                y += 0.20 * inverse_resolution * signed_random(key ^ 0xd1b54a32d192ed03ULL);
            }
            node_x[node_id(i, j)] = x;
            node_y[node_id(i, j)] = y;
        }
    }

    std::vector<std::vector<pde::Index>> cells;
    cells.reserve(static_cast<std::size_t>(2U) * resolution * resolution);
    for (pde::Index j = 0; j < resolution; ++j) {
        for (pde::Index i = 0; i < resolution; ++i) {
            const pde::Index n00 = node_id(i, j);
            const pde::Index n10 = node_id(i + 1U, j);
            const pde::Index n01 = node_id(i, j + 1U);
            const pde::Index n11 = node_id(i + 1U, j + 1U);
            if (((i + j) & 1U) == 0U) {
                cells.push_back({n00, n10, n11});
                cells.push_back({n00, n11, n01});
            } else {
                cells.push_back({n00, n10, n01});
                cells.push_back({n10, n11, n01});
            }
        }
    }

    std::vector<pde::BoundaryEdge> boundaries;
    boundaries.reserve(static_cast<std::size_t>(4U) * resolution);
    for (pde::Index j = 0; j < resolution; ++j) {
        boundaries.push_back({node_id(0U, j), node_id(0U, j + 1U), 1});
        boundaries.push_back({node_id(resolution, j), node_id(resolution, j + 1U), 2});
    }
    for (pde::Index i = 0; i < resolution; ++i) {
        boundaries.push_back({node_id(i, 0U), node_id(i + 1U, 0U), 3});
        boundaries.push_back({node_id(i, resolution), node_id(i + 1U, resolution), 4});
    }
    return pde::build_mesh_2d(std::move(node_x), std::move(node_y), cells, boundaries,
                              {{1, "Left"}, {2, "Right"}, {3, "Bottom"}, {4, "Top"}});
}

double manufactured_value(double x, double y) noexcept {
    return 1.0 + 0.7 * x - 0.4 * y + 0.25 * x * x - 0.3 * x * y + 0.2 * y * y + 0.4 * x * x * x -
           0.6 * x * x * y + 0.35 * x * y * y - 0.2 * y * y * y;
}

pde::Vec2 manufactured_gradient(double x, double y) noexcept {
    return {0.7 + 0.5 * x - 0.3 * y + 1.2 * x * x - 1.2 * x * y + 0.35 * y * y,
            -0.4 - 0.3 * x + 0.4 * y - 0.6 * x * x + 0.7 * x * y - 0.6 * y * y};
}

double cubic_cell_average(const pde::Mesh2d& mesh, pde::Index cell) {
    const auto nodes = mesh.nodes_of_cell(cell);
    if (nodes.size() != 3U) {
        throw std::runtime_error("la vérification cubique exige des triangles");
    }
    std::array<pde::Vec2, 3U> vertex{};
    for (std::size_t local = 0; local < vertex.size(); ++local) {
        vertex[local] = {mesh.node_x[nodes[local]], mesh.node_y[nodes[local]]};
    }
    const auto evaluate_barycentric = [&](double first, double second, double third) {
        const double x = first * vertex[0].x + second * vertex[1].x + third * vertex[2].x;
        const double y = first * vertex[0].y + second * vertex[1].y + third * vertex[2].y;
        return manufactured_value(x, y);
    };
    return (-9.0 / 16.0) * evaluate_barycentric(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0) +
           (25.0 / 48.0) *
               (evaluate_barycentric(0.6, 0.2, 0.2) + evaluate_barycentric(0.2, 0.6, 0.2) +
                evaluate_barycentric(0.2, 0.2, 0.6));
}

struct GradientErrors {
    double domain{0.0};
    double boundary{0.0};
};

GradientErrors gradient_errors(pde::Index resolution) {
    const auto mesh = make_perturbed_mesh(resolution);
    const pde::QuadraticCellAverageGradient gradient_operator(mesh);
    std::vector<double> average(mesh.cell_count());
    std::vector<double> center(mesh.cell_count());
    std::vector<double> gradient_x(mesh.cell_count());
    std::vector<double> gradient_y(mesh.cell_count());
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        average[cell] = cubic_cell_average(mesh, cell);
    }
    gradient_operator.compute(average, center, gradient_x, gradient_y);

    double squared_error_integral = 0.0;
    double area = 0.0;
    double boundary_squared_error_integral = 0.0;
    double boundary_area = 0.0;
    for (pde::Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto exact = manufactured_gradient(mesh.cell_x[cell], mesh.cell_y[cell]);
        const double error_x = gradient_x[cell] - exact.x;
        const double error_y = gradient_y[cell] - exact.y;
        const double squared_error = error_x * error_x + error_y * error_y;
        squared_error_integral += mesh.cell_area[cell] * squared_error;
        area += mesh.cell_area[cell];
        bool touches_boundary = false;
        for (const pde::Index face : mesh.faces_of_cell(cell)) {
            touches_boundary = touches_boundary || mesh.face_neighbour[face] == pde::invalid_index;
        }
        if (touches_boundary) {
            boundary_squared_error_integral += mesh.cell_area[cell] * squared_error;
            boundary_area += mesh.cell_area[cell];
        }
    }
    if (!(boundary_area > 0.0)) {
        throw std::runtime_error("le maillage de convergence ne contient aucune cellule de bord");
    }
    return {std::sqrt(squared_error_integral / area),
            std::sqrt(boundary_squared_error_integral / boundary_area)};
}

double fitted_order(const std::vector<double>& mesh_sizes, const std::vector<double>& errors) {
    double mean_log_h = 0.0;
    double mean_log_error = 0.0;
    for (std::size_t level = 0; level < mesh_sizes.size(); ++level) {
        mean_log_h += std::log(mesh_sizes[level]);
        mean_log_error += std::log(errors[level]);
    }
    mean_log_h /= static_cast<double>(mesh_sizes.size());
    mean_log_error /= static_cast<double>(errors.size());
    double numerator = 0.0;
    double denominator = 0.0;
    for (std::size_t level = 0; level < mesh_sizes.size(); ++level) {
        const double centered_h = std::log(mesh_sizes[level]) - mean_log_h;
        numerator += centered_h * (std::log(errors[level]) - mean_log_error);
        denominator += centered_h * centered_h;
    }
    return numerator / denominator;
}

}  // namespace

int main() {
    try {
        const std::array<pde::Index, 5U> resolutions{8U, 12U, 18U, 27U, 40U};
        std::vector<double> mesh_sizes;
        std::vector<double> domain_errors;
        std::vector<double> boundary_errors;
        mesh_sizes.reserve(resolutions.size());
        domain_errors.reserve(resolutions.size());
        boundary_errors.reserve(resolutions.size());
        std::cout << "Gradient P2 k-exact, champ cubique, maillages triangulaires perturbés\n";
        std::cout << "n      h              erreur domaine  ordre       erreur bord     ordre\n";
        for (const pde::Index resolution : resolutions) {
            const double h = 1.0 / static_cast<double>(resolution);
            const auto errors = gradient_errors(resolution);
            double domain_local_order = 0.0;
            double boundary_local_order = 0.0;
            if (!domain_errors.empty()) {
                domain_local_order = std::log(domain_errors.back() / errors.domain) /
                                     std::log(mesh_sizes.back() / h);
                boundary_local_order = std::log(boundary_errors.back() / errors.boundary) /
                                       std::log(mesh_sizes.back() / h);
            }
            std::cout << resolution << "      " << h << "      " << errors.domain << "      ";
            if (domain_errors.empty()) {
                std::cout << "-           " << errors.boundary << "      -\n";
            } else {
                std::cout << domain_local_order << "      " << errors.boundary << "      "
                          << boundary_local_order << '\n';
            }
            mesh_sizes.push_back(h);
            domain_errors.push_back(errors.domain);
            boundary_errors.push_back(errors.boundary);
        }
        const double domain_order = fitted_order(mesh_sizes, domain_errors);
        const double boundary_order = fitted_order(mesh_sizes, boundary_errors);
        const double final_domain_local_order =
            std::log(domain_errors[domain_errors.size() - 2U] / domain_errors.back()) /
            std::log(mesh_sizes[mesh_sizes.size() - 2U] / mesh_sizes.back());
        const double final_boundary_local_order =
            std::log(boundary_errors[boundary_errors.size() - 2U] / boundary_errors.back()) /
            std::log(mesh_sizes[mesh_sizes.size() - 2U] / mesh_sizes.back());
        std::cout << "ordre L2 ajusté domaine = " << domain_order
                  << ", cellules de bord = " << boundary_order << '\n';
        if (!(domain_order > 1.8) || !(final_domain_local_order > 1.7) || !(boundary_order > 1.8) ||
            !(final_boundary_local_order > 1.7)) {
            throw std::runtime_error(
                "le gradient P2 n'atteint pas l'ordre deux attendu au domaine et au bord");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "échec de convergence : " << error.what() << '\n';
        return 1;
    }
}
