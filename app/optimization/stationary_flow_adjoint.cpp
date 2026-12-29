#include "stationary_flow_adjoint.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "adjoint_linearization.hpp"
#include "volume_section.hpp"
#if PDE_HAS_CUDA
#include "cuda_adjoint.hpp"
#endif

namespace pde::app {
namespace {

constexpr std::size_t components = compressible_component_count;

FlowScales state_scales(const AerodynamicReference& reference, const IdealGas& gas) {
    reference.validate(gas);
    const double velocity = sound_speed(reference.freestream, gas);
    const double density = reference.freestream.density;
    return {density, density * velocity, density * velocity, density * velocity * velocity};
}

std::size_t dof(std::size_t cell, std::size_t component) { return cell * components + component; }

// Numérotation de Cuthill–McKee inversée par cellules. Chaque bloc
// conserve l'ordre de ses quatre variables. On permute simultanément les
// équations et les inconnues, puis on restitue λ dans l'ordre du maillage.
AdjointLinearSolution solve_reordered(const std::vector<std::vector<Index>>& stencils,
                                      const AdjointCsrMatrix& matrix, std::span<const double> rhs) {
    const auto n = stencils.size();
    std::vector<Index> order;
    order.reserve(n);
    std::vector<bool> visited(n);
    const auto by_degree = [&](Index x, Index y) {
        return stencils[x].size() == stencils[y].size() ? x < y
                                                        : stencils[x].size() < stencils[y].size();
    };
    std::vector<Index> seeds(n);
    for (Index cell = 0; cell < n; ++cell) {
        seeds[cell] = cell;
    }
    std::sort(seeds.begin(), seeds.end(), by_degree);
    for (const auto seed : seeds) {
        if (visited[seed]) {
            continue;
        }
        auto first = order.size();
        visited[seed] = true;
        order.push_back(seed);
        for (; first < order.size(); ++first) {
            const auto begin = order.size();
            for (const Index other : stencils[order[first]]) {
                if (!visited[other]) {
                    visited[other] = true;
                    order.push_back(other);
                }
            }
            std::sort(order.begin() + static_cast<std::ptrdiff_t>(begin), order.end(), by_degree);
        }
    }
    std::reverse(order.begin(), order.end());
    std::vector<Index> pos(n);
    for (Index cell = 0; cell < n; ++cell) {
        pos[order[cell]] = cell;
    }
    AdjointCsrMatrix reordered;
    reordered.row_offsets.push_back(0);
    reordered.columns.reserve(matrix.columns.size());
    reordered.values.reserve(matrix.values.size());
    std::vector<double> b(rhs.size());
    std::vector<std::pair<Index, double>> entries;
    for (Index cell = 0; cell < n; ++cell) {
        for (std::size_t k = 0; k < components; ++k) {
            const auto row = dof(order[cell], k);
            b[dof(cell, k)] = rhs[row];
            entries.clear();
            for (auto e = matrix.row_offsets[row]; e < matrix.row_offsets[row + 1U]; ++e) {
                const auto c = matrix.columns[e];
                entries.emplace_back(static_cast<Index>(dof(pos[c / components], c % components)),
                                     matrix.values[e]);
            }
            std::sort(entries.begin(), entries.end());
            for (const auto& [column, value] : entries) {
                reordered.columns.push_back(column);
                reordered.values.push_back(value);
            }
            reordered.row_offsets.push_back(reordered.columns.size());
        }
    }
    // La connectivité du maillage détermine le conditionnement, même pour
    // un même nombre de cellules. Garder une base de Krylov plus longue
    // permet de corriger le résidu vrai après le premier cycle sur le NACA.
    AdjointLinearSolverOptions options;
    options.first_level_fill = true;
    options.restart = 400U;
    options.maximum_iterations = 700U;
    auto result = solve_discrete_adjoint(reordered, b, options);
    for (Index cell = 0; cell < n; ++cell) {
        for (std::size_t k = 0; k < components; ++k) {
            b[dof(order[cell], k)] = result.lambda[dof(cell, k)];
        }
    }
    result.lambda.swap(b);
    return result;
}

// Deux cellules d'une couleur ne peuvent affecter la même ligne de
// résidu. La liste transposée évite de matérialiser le graphe des conflits.
std::vector<std::vector<Index>> color_columns(const std::vector<std::vector<Index>>& stencils) {
    const std::size_t cell_count = stencils.size();
    std::vector<std::vector<Index>> incident_rows(cell_count);
    for (Index row = 0; row < cell_count; ++row) {
        for (const Index column : stencils[row]) {
            incident_rows[column].push_back(row);
        }
    }

    std::vector<std::vector<Index>> colors;
    std::vector<Index> cell_color(cell_count, invalid_index);
    std::vector<Index> color_mark;
    for (Index cell = 0; cell < cell_count; ++cell) {
        for (const Index row : incident_rows[cell]) {
            for (const Index other : stencils[row]) {
                if (cell_color[other] != invalid_index) {
                    color_mark[cell_color[other]] = cell;
                }
            }
        }
        const auto free_color = std::find_if(color_mark.begin(), color_mark.end(),
                                             [cell](Index mark) { return mark != cell; });
        const auto color = static_cast<Index>(free_color - color_mark.begin());
        if (free_color == color_mark.end()) {
            colors.emplace_back();
            color_mark.push_back(invalid_index);
        }
        cell_color[cell] = color;
        colors[color].push_back(cell);
    }
    return colors;
}

AdjointCsrMatrix make_matrix(const std::vector<std::vector<Index>>& stencils) {
    AdjointCsrMatrix matrix;
    matrix.row_offsets.reserve(components * stencils.size() + 1U);
    matrix.row_offsets.push_back(0U);
    for (const auto& columns : stencils) {
        for (std::size_t equation = 0; equation < components; ++equation) {
            for (const Index column : columns) {
                for (std::size_t variable = 0; variable < components; ++variable) {
                    matrix.columns.push_back(static_cast<Index>(dof(column, variable)));
                }
            }
            matrix.row_offsets.push_back(matrix.columns.size());
        }
    }
    matrix.values.resize(matrix.columns.size());
    return matrix;
}

double set_state_pair(FlowField& plus, FlowField& minus, const FlowField& base,
                      std::size_t component, Index cell, double scale, const IdealGas& gas,
                      double state_step) {
    const double original = base(component, cell);
    double h = state_step * std::max(scale, std::abs(original));
    for (int attempt = 0; attempt < 12; ++attempt, h *= 0.5) {
        plus(component, cell) = original + h;
        minus(component, cell) = original - h;
        const double denominator = (plus(component, cell) - minus(component, cell)) / scale;
        if (!(denominator > 0.0)) {
            break;
        }
        try {
            static_cast<void>(conservative_to_primitive(plus.value(cell), gas));
            static_cast<void>(conservative_to_primitive(minus.value(cell), gas));
            return denominator;
        } catch (const std::runtime_error&) {
            // Une perturbation près du bord de l'ensemble physique doit
            // rester centrée et admissible des deux côtés.
        }
    }
    throw std::runtime_error("impossible de perturber un état conservatif pour l'adjoint");
}

template <class Operator>
double direction_error(Operator& spatial_operator, const AdjointCsrMatrix& matrix,
                       const FlowField& base, const FlowScales& conservative_scales,
                       const FlowScales& residual_scales, double state_step) {
    const std::size_t cells = base.size();
    std::vector<double> direction(cells * components);
    FlowField plus(base);
    FlowField minus(base);
    for (std::size_t cell = 0; cell < cells; ++cell) {
        for (std::size_t k = 0; k < components; ++k) {
            const std::size_t column = dof(cell, k);
            direction[column] = std::sin(1.37 * static_cast<double>(column + 1U));
            const double perturbation =
                0.25 * state_step * conservative_scales[k] * direction[column];
            plus(k, cell) += perturbation;
            minus(k, cell) -= perturbation;
        }
    }
    FlowField rp(cells);
    FlowField rm(cells);
    spatial_operator.compute(plus, rp);
    spatial_operator.compute(minus, rm);
    double error_squared = 0.0;
    double reference_squared = 0.0;
    for (std::size_t cell = 0; cell < cells; ++cell) {
        for (std::size_t k = 0; k < components; ++k) {
            const std::size_t row = dof(cell, k);
            double product = 0.0;
            for (std::size_t entry = matrix.row_offsets[row]; entry < matrix.row_offsets[row + 1U];
                 ++entry) {
                product += matrix.values[entry] * direction[matrix.columns[entry]];
            }
            const double reference =
                (rp(k, cell) - rm(k, cell)) / (0.5 * state_step * residual_scales[k]);
            const double error = product - reference;
            error_squared += error * error;
            reference_squared += reference * reference;
        }
    }
    return std::sqrt(error_squared / std::max(reference_squared, 1.0e-300));
}

}  // namespace

FlowScales stationary_residual_scales(const AerodynamicReference& reference, const IdealGas& gas) {
    FlowScales scales = state_scales(reference, gas);
    const double factor = sound_speed(reference.freestream, gas) * reference.reference_length;
    for (double& scale : scales) {
        scale *= factor;
        if (!(scale > 0.0) || !std::isfinite(scale)) {
            throw std::invalid_argument("échelle résiduelle de l'adjoint invalide");
        }
    }
    return scales;
}

namespace {
template <class Operator>
StationaryFlowAdjoint solve_adjoint_impl(const Mesh2d& mesh, Operator& spatial_operator,
                                         const FlowField& state,
                                         const AerodynamicReference& reference, const IdealGas& gas,
                                         std::span<const std::int32_t> wall_tags,
                                         Vec2 objective_force_derivative, AdjointBackend backend) {
    constexpr bool volume = std::is_same_v<Operator, VolumeSectionOperator>;
    const std::size_t cells = mesh.cell_count();
    if (state.size() != cells || cells > invalid_index / components) {
        throw std::invalid_argument("dimension invalide pour l'adjoint CFD");
    }
    const FlowScales conservative_scales = state_scales(reference, gas);
    const FlowScales residual_scales = stationary_residual_scales(reference, gas);
    const auto stencils = spatial_operator.residual_state_stencil();
    const auto wall_stencils = spatial_operator.aerodynamic_face_state_stencils(wall_tags);
    const auto colors = color_columns(stencils);
    AdjointCsrMatrix matrix = make_matrix(stencils);
    std::vector<double> objective_derivative(cells * components, 0.0);
    FlowField plus(state);
    FlowField minus(state);
    FlowField rp(cells);
    FlowField rm(cells);
    std::vector<double> denominators(cells, 0.0);
    const auto assemble = [&](double state_step) {
        std::fill(objective_derivative.begin(), objective_derivative.end(), 0.);
        for (const auto& color : colors) {
            for (std::size_t j = 0; j < components; ++j) {
                for (const Index cell : color) {
                    denominators[cell] = set_state_pair(plus, minus, state, j, cell,
                                                        conservative_scales[j], gas, state_step);
                }
                spatial_operator.compute(plus, rp);
                spatial_operator.compute(minus, rm);
                const auto fp = spatial_operator.compute_wall_face_loads(plus, wall_tags);
                const auto fm = spatial_operator.compute_wall_face_loads(minus, wall_tags);
                if (fp.size() != wall_stencils.size() || fm.size() != wall_stencils.size()) {
                    throw std::logic_error(
                        "charges et stencils de paroi incompatibles pour l'adjoint");
                }

                for (std::size_t row_cell = 0; row_cell < cells; ++row_cell) {
                    const auto& columns = stencils[row_cell];
                    for (std::size_t c = 0; c < columns.size(); ++c) {
                        const double denominator = denominators[columns[c]];
                        if (denominator == 0.0) {
                            continue;
                        }
                        for (std::size_t k = 0; k < components; ++k) {
                            const std::size_t slot =
                                matrix.row_offsets[dof(row_cell, k)] + c * components + j;
                            matrix.values[slot] = (rp(k, row_cell) - rm(k, row_cell)) /
                                                  (denominator * residual_scales[k]);
                        }
                        break;
                    }
                }
                for (std::size_t face = 0; face < wall_stencils.size(); ++face) {
                    for (const Index column : wall_stencils[face]) {
                        if (denominators[column] != 0.0) {
                            const Vec2 delta = fp[face].total_force() - fm[face].total_force();
                            objective_derivative[dof(column, j)] +=
                                dot(objective_force_derivative, delta) / denominators[column];
                            break;
                        }
                    }
                }
                for (const Index cell : color) {
                    plus(j, cell) = state(j, cell);
                    minus(j, cell) = state(j, cell);
                    denominators[cell] = 0.0;
                }
            }
        }

        return direction_error(spatial_operator, matrix, state, conservative_scales,
                               residual_scales, state_step);
    };
    constexpr double planar_step = 6.e-6;
    const auto check = volume ? check_volume_linearization(assemble)
                              : LinearizationCheck{planar_step, assemble(planar_step), 1U};
    if (!std::isfinite(check.error)) {
        throw std::runtime_error("contrôle directionnel non fini de la jacobienne CFD");
    }
    // Mesurer le système linéaire seul, transferts éventuels compris.
    const auto start = std::chrono::steady_clock::now();
    AdjointLinearSolution solution;
    if (backend == AdjointBackend::Cpu) {
        solution = volume ? solve_reordered(stencils, matrix, objective_derivative)
                          : solve_discrete_adjoint(matrix, objective_derivative);
#if PDE_HAS_CUDA
    } else if (volume && backend == AdjointBackend::Cuda) {
        solution = solve_cuda_adjoint(matrix, objective_derivative);
#endif
    } else {
        throw std::invalid_argument("moteur adjoint indisponible pour cet opérateur CFD");
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto calls = check.trials * (2U * components * colors.size() + 2U);
    return {std::move(solution), colors.size(), calls, check.error, seconds, check.step};
}

}  // namespace

StationaryFlowAdjoint solve_stationary_flow_adjoint(
    const Mesh2d& mesh, CompressibleFiniteVolumeOperator& spatial_operator, const FlowField& state,
    const AerodynamicReference& reference, const IdealGas& gas,
    std::span<const std::int32_t> wall_tags, Vec2 objective_force_derivative,
    AdjointBackend backend) {
    return solve_adjoint_impl(mesh, spatial_operator, state, reference, gas, wall_tags,
                              objective_force_derivative, backend);
}

StationaryFlowAdjoint solve_stationary_flow_adjoint(
    const Mesh2d& mesh, VolumeSectionOperator& spatial_operator, const FlowField& state,
    const AerodynamicReference& reference, const IdealGas& gas,
    std::span<const std::int32_t> wall_tags, Vec2 objective_force_derivative,
    AdjointBackend backend) {
    return solve_adjoint_impl(mesh, spatial_operator, state, reference, gas, wall_tags,
                              objective_force_derivative, backend);
}

}  // namespace pde::app
