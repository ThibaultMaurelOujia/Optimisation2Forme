#include "stationary_flow_adjoint.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pde::app {
namespace {

constexpr std::size_t components = compressible_component_count;
constexpr double state_step = 6.0e-6;

FlowScales state_scales(const AerodynamicReference& reference, const IdealGas& gas) {
    reference.validate(gas);
    const double velocity = sound_speed(reference.freestream, gas);
    const double density = reference.freestream.density;
    return {density, density * velocity, density * velocity, density * velocity * velocity};
}

std::size_t dof(std::size_t cell, std::size_t component) { return cell * components + component; }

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
                      std::size_t component, Index cell, double scale, const IdealGas& gas) {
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

double direction_error(CompressibleFiniteVolumeOperator& spatial_operator,
                       const AdjointCsrMatrix& matrix, const FlowField& base,
                       const FlowScales& conservative_scales, const FlowScales& residual_scales) {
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

StationaryFlowAdjoint solve_stationary_flow_adjoint(
    const Mesh2d& mesh, CompressibleFiniteVolumeOperator& spatial_operator, const FlowField& state,
    const AerodynamicReference& reference, const IdealGas& gas,
    std::span<const std::int32_t> wall_tags, Vec2 objective_force_derivative) {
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
    for (const auto& color : colors) {
        for (std::size_t j = 0; j < components; ++j) {
            for (const Index cell : color) {
                denominators[cell] =
                    set_state_pair(plus, minus, state, j, cell, conservative_scales[j], gas);
            }
            spatial_operator.compute(plus, rp);
            spatial_operator.compute(minus, rm);
            const auto fp = spatial_operator.compute_wall_face_loads(plus, wall_tags);
            const auto fm = spatial_operator.compute_wall_face_loads(minus, wall_tags);
            if (fp.size() != wall_stencils.size() || fm.size() != wall_stencils.size()) {
                throw std::logic_error("charges et stencils de paroi incompatibles pour l'adjoint");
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

    const double state_error =
        direction_error(spatial_operator, matrix, state, conservative_scales, residual_scales);
    if (!std::isfinite(state_error)) {
        throw std::runtime_error("contrôle directionnel non fini de la jacobienne CFD");
    }
    return {solve_discrete_adjoint(matrix, objective_derivative), colors.size(),
            2U * components * colors.size() + 2U, state_error};
}

}  // namespace pde::app
