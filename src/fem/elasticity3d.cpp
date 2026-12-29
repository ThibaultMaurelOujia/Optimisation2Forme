#include "pde/fem/elasticity3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace pde::fem {
namespace {

using Vector = std::array<double, 3>;
using Nodes = std::span<const Index>;

struct Lame {
    double lambda, mu;
    explicit Lame(SolidMaterial material) {
        material.validate();
        const double nu = material.poisson_ratio;
        mu = 0.5 * material.young_modulus / (1.0 + nu);
        lambda = mu * (2.0 * nu / (1.0 - 2.0 * nu));
        if (!(mu > 0) || !std::isfinite(lambda) || !std::isfinite(mu)) {
            throw std::invalid_argument("coefficients de Lamé non représentables");
        }
    }
};

Index checked_nodes(const Mesh3d& mesh) {
    mesh.validate();
    if (mesh.node_count() == 0 || mesh.node_count() > invalid_index / 3U) {
        throw std::invalid_argument("dimension FEM invalide");
    }
    return static_cast<Index>(mesh.node_count());
}

struct IntegrationPoint {
    double volume{};
    std::array<double, 8> values{};
    std::array<Vector, 8> gradients{};
};

// La géométrie d'extrusion droite donne un jacobien bloc diagonal.
// Le produit de la base P1 ou Q1 et des deux fonctions en z est conforme
// sur les faces latérales partagées, même entre prismes et hexaèdres.
template <class Callback>
void integrate(const Mesh3d& mesh, Nodes nodes, Callback&& visit) {
    if (nodes.size() != 6 && nodes.size() != 8) {
        throw std::invalid_argument("élément volumique FEM inconnu");
    }
    constexpr double gauss[] = {0.5 - 0.28867513459481288225, 0.5 + 0.28867513459481288225};
    const std::size_t n = nodes.size() / 2;
    const double h = mesh.node_z[nodes[n]] - mesh.node_z[nodes.front()];
    const auto column = [&](double r, double s, double weight) {
        std::array<double, 4> shape{1.0 - r - s, r, s, 0.0};
        std::array<double, 4> dr{-1.0, 1.0, 0.0, 0.0};
        std::array<double, 4> ds{-1.0, 0.0, 1.0, 0.0};
        if (n == 4) {
            shape = {(1 - r) * (1 - s), r * (1 - s), r * s, (1 - r) * s};
            dr = {s - 1, 1 - s, s, -s};
            ds = {r - 1, -r, r, 1 - r};
        }
        double xr = 0, xs = 0, yr = 0, ys = 0;
        for (std::size_t i = 1; i < n; ++i) {
            const double x = mesh.node_x[nodes[i]] - mesh.node_x[nodes.front()];
            const double y = mesh.node_y[nodes[i]] - mesh.node_y[nodes.front()];
            xr += x * dr[i];
            xs += x * ds[i];
            yr += y * dr[i];
            ys += y * ds[i];
        }
        const double det = xr * ys - xs * yr;
        const double dvol = 0.5 * h * det * weight;
        if (!(dvol > 0) || !std::isfinite(dvol)) {
            throw std::invalid_argument("jacobien FEM invalide");
        }
        for (const double t : gauss) {
            IntegrationPoint p;
            p.volume = dvol;
            for (std::size_t i = 0; i < n; ++i) {
                const double dx = (ys * dr[i] - yr * ds[i]) / det;
                const double dy = (xr * ds[i] - xs * dr[i]) / det;
                p.values[i] = shape[i] * (1 - t);
                p.values[i + n] = shape[i] * t;
                p.gradients[i] = {dx * (1 - t), dy * (1 - t), -shape[i] / h};
                p.gradients[i + n] = {dx * t, dy * t, shape[i] / h};
            }
            visit(p);
        }
    };
    if (n == 3) {
        constexpr double a = 1.0 / 6.0;
        column(a, a, a);
        column(a, 4 * a, a);
        column(4 * a, a, a);
    } else {
        for (const double r : gauss) {
            for (const double s : gauss) {
                column(r, s, 0.25);
            }
        }
    }
}

CsrMatrix stiffness_pattern(const Mesh3d& mesh, Index count) {
    std::vector<std::vector<Index>> neighbours(count);
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        for (const Index i : nodes) {
            neighbours[i].insert(neighbours[i].end(), nodes.begin(), nodes.end());
        }
    }
    std::size_t entries = 0;
    for (auto& row : neighbours) {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
        if (row.empty() || row.size() > (invalid_index - entries) / 9U) {
            throw std::invalid_argument("nœud isolé ou système CSR trop grand");
        }
        entries += 9 * row.size();
    }
    CsrMatrix matrix;
    matrix.dimension = 3 * count;
    matrix.values.resize(entries);
    matrix.column_indices.reserve(entries);
    matrix.row_offsets.reserve(static_cast<std::size_t>(matrix.dimension) + 1);
    matrix.row_offsets.push_back(0);
    for (Index row = 0; row < matrix.dimension; ++row) {
        for (Index component = 0; component < 3; ++component) {
            for (const Index neighbour : neighbours[row % count]) {
                matrix.column_indices.push_back(component * count + neighbour);
            }
        }
        matrix.row_offsets.push_back(static_cast<Index>(matrix.column_indices.size()));
    }
    return matrix;
}

double& entry(CsrMatrix& matrix, Index row, Index col) {
    const auto first = matrix.column_indices.begin() + matrix.row_offsets[row];
    const auto last = matrix.column_indices.begin() + matrix.row_offsets[row + 1];
    const auto it = std::lower_bound(first, last, col);
    if (it == last || *it != col) {
        throw std::logic_error("coefficient FEM absent de la structure CSR");
    }
    return matrix.values[static_cast<std::size_t>(it - matrix.column_indices.begin())];
}

// Rang des traces de (translation + rotation × position) sur les ddl imposés.
struct RigidModes {
    using Row = std::array<double, 6>;
    std::array<Row, 6> basis{};
    std::size_t rank{};
    void add(Row row) {
        if (rank == basis.size()) return;
        const auto norm = [&]() {
            return std::sqrt(std::inner_product(row.begin(), row.end(), row.begin(), 0.0));
        };
        const double scale = norm();
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t i = 0; i < rank; ++i) {
                const double dot =
                    std::inner_product(row.begin(), row.end(), basis[i].begin(), 0.0);
                for (std::size_t j = 0; j < row.size(); ++j) row[j] -= dot * basis[i][j];
            }
        }
        const double length = norm();
        if (length > scale * 256.0 * std::numeric_limits<double>::epsilon()) {
            for (double& value : row) value /= length;
            basis[rank++] = row;
        }
    }
};

void check_supports(const Mesh3d& mesh, Index count,
                    std::span<const DirichletConstraint> constraints) {
    std::vector<Index> parent(count);
    std::iota(parent.begin(), parent.end(), 0U);
    const auto root = [&](Index i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        const Index first = root(nodes.front());
        for (Index node : nodes) parent[root(node)] = first;
    }
    std::unordered_map<Index, RigidModes> ranks;
    for (const auto& bc : constraints) {
        const Index axis = bc.degree_of_freedom / count;
        const Index i = bc.degree_of_freedom % count;
        const Index base = root(i);
        const double x = mesh.node_x[i] - mesh.node_x[base];
        const double y = mesh.node_y[i] - mesh.node_y[base];
        const double z = mesh.node_z[i] - mesh.node_z[base];
        switch (axis) {
            case 0:
                ranks[base].add({1, 0, 0, 0, z, -y});
                break;
            case 1:
                ranks[base].add({0, 1, 0, -z, 0, x});
                break;
            case 2:
                ranks[base].add({0, 0, 1, y, -x, 0});
                break;
            default:
                throw std::invalid_argument("indice de condition FEM hors limites");
        }
    }
    for (Index node = 0; node < count; ++node) {
        if (node == parent[node] && ranks[node].rank < 6) {
            throw std::invalid_argument("mouvement rigide 3D libre sur une composante");
        }
    }
}

}  // namespace

void SolidMaterial::validate() const {
    if (!(young_modulus > 0.0) || !std::isfinite(young_modulus) ||
        !(poisson_ratio > -1.0 && poisson_ratio < 0.5)) {
        throw std::invalid_argument("matériau 3D invalide");
    }
}

double Stress3d::von_mises() const {
    const double normal = std::hypot(xx - yy, yy - zz, zz - xx);
    const double shear = std::hypot(xy, yz, zx);
    return std::hypot(normal / std::sqrt(2.0), std::sqrt(3.0) * shear);
}

CsrMatrix assemble_elasticity3d(const Mesh3d& mesh, SolidMaterial material) {
    const Index count = checked_nodes(mesh);
    const Lame law(material);
    auto matrix = stiffness_pattern(mesh, count);
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        const std::size_t size = 3 * nodes.size();
        std::array<double, 24 * 24> local{};
        integrate(mesh, nodes, [&](const IntegrationPoint& p) {
            for (std::size_t a = 0; a < size; ++a) {
                const auto& ga = p.gradients[a / 3];
                const auto i = a % 3;
                for (std::size_t b = a; b < size; ++b) {
                    const auto& gb = p.gradients[b / 3];
                    const auto j = b % 3;
                    const double dot = i == j ? ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2] : 0.0;
                    local[a * size + b] +=
                        p.volume * (law.lambda * ga[i] * gb[j] + law.mu * (ga[j] * gb[i] + dot));
                }
            }
        });
        const auto dof = [&](std::size_t a) {
            return nodes[a / 3] + static_cast<Index>(a % 3) * count;
        };
        for (std::size_t a = 0; a < size; ++a) {
            for (std::size_t b = a; b < size; ++b) {
                const double k = local[a * size + b];
                entry(matrix, dof(a), dof(b)) += k;
                if (a != b) entry(matrix, dof(b), dof(a)) += k;
            }
        }
    }
    matrix.validate();
    return matrix;
}

std::vector<double> assemble_body_force3d(const Mesh3d& mesh, Vector force_density) {
    const Index count = checked_nodes(mesh);
    std::vector<double> result(3 * count);
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        integrate(mesh, nodes, [&](const IntegrationPoint& p) {
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                for (Index k = 0; k < 3; ++k) {
                    result[k * count + nodes[i]] += p.volume * p.values[i] * force_density[k];
                }
            }
        });
    }
    for (double value : result) {
        if (!std::isfinite(value)) throw std::invalid_argument("force volumique non finie");
    }
    return result;
}

void apply_elasticity3d_constraints(const Mesh3d& mesh, CsrMatrix& matrix, std::span<double> rhs,
                                    std::span<const DirichletConstraint> constraints) {
    const Index count = checked_nodes(mesh);
    if (matrix.dimension != 3 * count) throw std::invalid_argument("dimension FEM incohérente");
    check_supports(mesh, count, constraints);
    apply_dirichlet_constraints(matrix, rhs, constraints);
}

std::vector<Stress3d> stress_3d(const Mesh3d& mesh, SolidMaterial material,
                                std::span<const double> displacement) {
    const Index count = checked_nodes(mesh);
    const Lame law(material);
    if (displacement.size() != 3 * count)
        throw std::invalid_argument("déplacement FEM incompatible");
    std::vector<Stress3d> result(mesh.cell_count());
    for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
        const auto nodes = mesh.nodes_of_cell(cell);
        std::array<Vector, 3> gradient{};
        integrate(mesh, nodes, [&](const IntegrationPoint& p) {
            const double weight = p.volume / mesh.cell_volume[cell];
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                for (Index k = 0; k < 3; ++k) {
                    const double u = weight * displacement[k * count + nodes[i]];
                    for (Index j = 0; j < 3; ++j) gradient[k][j] += u * p.gradients[i][j];
                }
            }
        });
        const auto& g = gradient;
        const double trace = law.lambda * (g[0][0] + g[1][1] + g[2][2]);
        result[cell] = {trace + 2 * law.mu * g[0][0], trace + 2 * law.mu * g[1][1],
                        trace + 2 * law.mu * g[2][2], law.mu * (g[0][1] + g[1][0]),
                        law.mu * (g[1][2] + g[2][1]), law.mu * (g[2][0] + g[0][2])};
        if (!std::isfinite(result[cell].von_mises())) {
            throw std::invalid_argument("contrainte FEM non finie");
        }
    }
    return result;
}

}  // namespace pde::fem
