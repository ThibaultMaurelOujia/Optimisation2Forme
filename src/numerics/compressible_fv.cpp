#include "pde/numerics/compressible_fv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace pde {
namespace {

bool is_physical(const PrimitiveState& state) noexcept {
    return state.density > 0.0 && state.pressure > 0.0 && std::isfinite(state.density) &&
           std::isfinite(state.velocity_x) && std::isfinite(state.velocity_y) &&
           std::isfinite(state.pressure);
}

bool is_wall_condition(BoundaryCondition condition) noexcept {
    return condition == BoundaryCondition::SlipWall ||
           condition == BoundaryCondition::AdiabaticNoSlipWall;
}

Vec2 corrected_face_gradient(Vec2 left_gradient, Vec2 right_gradient, double left_value,
                             double right_value, Vec2 center_delta) {
    Vec2 gradient{0.5 * (left_gradient.x + right_gradient.x),
                  0.5 * (left_gradient.y + right_gradient.y)};
    const double distance_squared = dot(center_delta, center_delta);
    if (distance_squared > 0.0) {
        const double correction =
            (right_value - left_value - dot(gradient, center_delta)) / distance_squared;
        gradient.x += correction * center_delta.x;
        gradient.y += correction * center_delta.y;
    }
    return gradient;
}

FilterMetric2d cell_filter_metric(const Mesh2d& mesh, Index cell) noexcept {
    return {12.0 * mesh.cell_moment_xx[cell], 12.0 * mesh.cell_moment_xy[cell],
            12.0 * mesh.cell_moment_yy[cell]};
}

}  // namespace

struct CompressibleFiniteVolumeOperator::FaceFluxEvaluation {
    FluxState inviscid_flux{};
    FluxState viscous_flux{};
    FluxState total_flux{};
    bool wall_boundary{false};
};

CompressibleFiniteVolumeOperator::CompressibleFiniteVolumeOperator(
    const Mesh2d& mesh, IdealGas gas, TransportProperties transport,
    BoundaryConditionMap boundary_conditions, PrimitiveState reference_state,
    SubgridScaleProperties subgrid_scale)
    : mesh_(mesh),
      gas_(gas),
      transport_(transport),
      subgrid_scale_(subgrid_scale),
      boundary_conditions_(std::move(boundary_conditions)),
      reference_state_(reference_state),
      reconstruction_(mesh),
      cell_subgrid_kinematic_viscosity_(mesh.cell_count(), 0.0),
      cell_subgrid_dynamic_viscosity_(mesh.cell_count(), 0.0),
      integrated_face_flux_(mesh.face_count()) {
    mesh_.validate();
    gas_.validate();
    transport_.validate();
    subgrid_scale_.validate();
    static_cast<void>(primitive_to_conservative(reference_state_, gas_));
    if (subgrid_scale_.enabled()) {
        for (Index cell = 0; cell < mesh_.cell_count(); ++cell) {
            static_cast<void>(vreman_eddy_kinematic_viscosity({}, cell_filter_metric(mesh_, cell),
                                                              subgrid_scale_.vreman_coefficient));
        }
    }
}

void CompressibleFiniteVolumeOperator::set_reference_state(PrimitiveState reference_state) {
    static_cast<void>(primitive_to_conservative(reference_state, gas_));
    reference_state_ = reference_state;
}

void CompressibleFiniteVolumeOperator::prepare_solution(
    const Field<compressible_component_count>& solution) {
    if (solution.size() != mesh_.cell_count()) {
        throw std::invalid_argument("taille de champ incompatible avec l'opérateur compressible");
    }
    reconstruction_.compute(solution, gas_);
    last_center_fallback_count_ = reconstruction_.center_fallback_count();
    update_cell_subgrid_viscosity();
}

void CompressibleFiniteVolumeOperator::update_cell_subgrid_viscosity() {
    last_subgrid_scale_diagnostics_ = {};
    if (subgrid_scale_.model != SubgridScaleModel::Vreman) {
        return;
    }
    std::exception_ptr cell_error;
    Index failed_cell = invalid_index;
    const Index cell_count = static_cast<Index>(mesh_.cell_count());
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (Index cell = 0; cell < cell_count; ++cell) {
        try {
            const VelocityGradient2d velocity_gradient{
                reconstruction_.gradient_x(1U, cell), reconstruction_.gradient_y(1U, cell),
                reconstruction_.gradient_x(2U, cell), reconstruction_.gradient_y(2U, cell)};
            const double kinematic_viscosity =
                vreman_eddy_kinematic_viscosity(velocity_gradient, cell_filter_metric(mesh_, cell),
                                                subgrid_scale_.vreman_coefficient);
            const double dynamic_viscosity =
                reconstruction_.cell_value(cell).density * kinematic_viscosity;
            cell_subgrid_kinematic_viscosity_[cell] = kinematic_viscosity;
            cell_subgrid_dynamic_viscosity_[cell] = dynamic_viscosity;
        } catch (...) {
#if PDE_HAS_OPENMP
#pragma omp critical(pde_subgrid_cell_error)
#endif
            {
                if (failed_cell == invalid_index || cell < failed_cell) {
                    failed_cell = cell;
                    cell_error = std::current_exception();
                }
            }
        }
    }
    if (cell_error) {
        std::rethrow_exception(cell_error);
    }

    double total_area = 0.0;
    double area_weighted_kinematic_viscosity = 0.0;
    for (Index cell = 0; cell < cell_count; ++cell) {
        const VelocityGradient2d velocity_gradient{
            reconstruction_.gradient_x(1U, cell), reconstruction_.gradient_y(1U, cell),
            reconstruction_.gradient_x(2U, cell), reconstruction_.gradient_y(2U, cell)};
        const double kinematic_viscosity = cell_subgrid_kinematic_viscosity_[cell];
        const double dynamic_viscosity = cell_subgrid_dynamic_viscosity_[cell];
        const double area = mesh_.cell_area[cell];
        total_area += area;
        area_weighted_kinematic_viscosity += area * kinematic_viscosity;
        if (kinematic_viscosity > 0.0) {
            ++last_subgrid_scale_diagnostics_.active_cell_count;
        }
        last_subgrid_scale_diagnostics_.maximum_kinematic_viscosity = std::max(
            last_subgrid_scale_diagnostics_.maximum_kinematic_viscosity, kinematic_viscosity);
        last_subgrid_scale_diagnostics_.maximum_dynamic_viscosity =
            std::max(last_subgrid_scale_diagnostics_.maximum_dynamic_viscosity, dynamic_viscosity);

        const double divergence = velocity_gradient.du_dx + velocity_gradient.dv_dy;
        const double deviatoric_xx = velocity_gradient.du_dx - divergence / 3.0;
        const double deviatoric_yy = velocity_gradient.dv_dy - divergence / 3.0;
        const double deviatoric_zz = -divergence / 3.0;
        const double strain_xy = 0.5 * (velocity_gradient.du_dy + velocity_gradient.dv_dx);
        const double deviatoric_contraction =
            deviatoric_xx * deviatoric_xx + deviatoric_yy * deviatoric_yy +
            deviatoric_zz * deviatoric_zz + 2.0 * strain_xy * strain_xy;
        last_subgrid_scale_diagnostics_.integrated_dissipation +=
            2.0 * dynamic_viscosity * deviatoric_contraction * area;
    }
    if (total_area > 0.0) {
        last_subgrid_scale_diagnostics_.area_weighted_mean_kinematic_viscosity =
            area_weighted_kinematic_viscosity / total_area;
    }
    if (transport_.dynamic_viscosity > 0.0) {
        last_subgrid_scale_diagnostics_.maximum_dynamic_to_molecular_viscosity_ratio =
            last_subgrid_scale_diagnostics_.maximum_dynamic_viscosity /
            transport_.dynamic_viscosity;
    } else if (last_subgrid_scale_diagnostics_.maximum_dynamic_viscosity > 0.0) {
        last_subgrid_scale_diagnostics_.maximum_dynamic_to_molecular_viscosity_ratio =
            std::numeric_limits<double>::infinity();
    }
}

CompressibleFiniteVolumeOperator::FaceFluxEvaluation
CompressibleFiniteVolumeOperator::evaluate_face_flux(Index face) const {
    const Index owner = mesh_.face_owner[face];
    const Index neighbour = mesh_.face_neighbour[face];
    const Vec2 face_center = mesh_.face_center(face);
    const Vec2 normal = mesh_.face_normal(face);
    const Vec2 owner_offset = face_center - mesh_.cell_center(owner);
    const PrimitiveState left_center_state = reconstruction_.cell_value(owner);
    PrimitiveState left = reconstruction_.reconstruct(owner, owner_offset);
    if (!is_physical(left)) {
        left = left_center_state;
    }

    PrimitiveState right{};
    PrimitiveState right_center_state{};
    Vec2 right_center{};
    BoundaryCondition boundary_condition = BoundaryCondition::Farfield;
    if (neighbour != invalid_index) {
        const Vec2 neighbour_offset = face_center - mesh_.cell_center(neighbour);
        right_center_state = reconstruction_.cell_value(neighbour);
        right = reconstruction_.reconstruct(neighbour, neighbour_offset);
        if (!is_physical(right)) {
            right = right_center_state;
        }
        right_center = mesh_.cell_center(neighbour);
    } else {
        boundary_condition = boundary_conditions_.at(mesh_.face_boundary_tag[face]);
        right = boundary_ghost_state(boundary_condition, left, reference_state_, normal, gas_);
        right_center_state = boundary_ghost_state(boundary_condition, left_center_state,
                                                  reference_state_, normal, gas_);
        right_center = face_center + owner_offset;
    }

    FaceFluxEvaluation evaluation;
    evaluation.wall_boundary = neighbour == invalid_index && is_wall_condition(boundary_condition);
    evaluation.inviscid_flux = evaluation.wall_boundary ? inviscid_wall_flux(left, normal)
                                                        : hllc_flux(left, right, normal, gas_);
    evaluation.total_flux = evaluation.inviscid_flux;
    if (transport_.dynamic_viscosity > 0.0 || subgrid_scale_.enabled()) {
        std::array<Vec2, compressible_component_count> left_gradients{};
        std::array<Vec2, compressible_component_count> right_gradients{};
        for (std::size_t component = 0; component < compressible_component_count; ++component) {
            left_gradients[component] = {reconstruction_.gradient_x(component, owner),
                                         reconstruction_.gradient_y(component, owner)};
            if (neighbour != invalid_index) {
                right_gradients[component] = {reconstruction_.gradient_x(component, neighbour),
                                              reconstruction_.gradient_y(component, neighbour)};
            } else {
                right_gradients[component] = left_gradients[component];
            }
        }
        const Vec2 center_delta = right_center - mesh_.cell_center(owner);
        const Vec2 velocity_x_gradient = corrected_face_gradient(
            left_gradients[1], right_gradients[1], left_center_state.velocity_x,
            right_center_state.velocity_x, center_delta);
        const Vec2 velocity_y_gradient = corrected_face_gradient(
            left_gradients[2], right_gradients[2], left_center_state.velocity_y,
            right_center_state.velocity_y, center_delta);

        const auto temperature_and_gradient = [&](const PrimitiveState& state,
                                                  const std::array<Vec2, 4>& gradients) {
            const double temperature = state.pressure / (state.density * gas_.gas_constant);
            const double denominator = gas_.gas_constant * state.density * state.density;
            const Vec2 gradient{
                (state.density * gradients[3].x - state.pressure * gradients[0].x) / denominator,
                (state.density * gradients[3].y - state.pressure * gradients[0].y) / denominator};
            return std::pair{temperature, gradient};
        };
        const auto [left_temperature, left_temperature_gradient] =
            temperature_and_gradient(left_center_state, left_gradients);
        const auto [right_temperature, right_temperature_gradient] =
            temperature_and_gradient(right_center_state, right_gradients);
        const Vec2 temperature_gradient =
            corrected_face_gradient(left_temperature_gradient, right_temperature_gradient,
                                    left_temperature, right_temperature, center_delta);

        double subgrid_dynamic_viscosity = 0.0;
        if (subgrid_scale_.model == SubgridScaleModel::Vreman) {
            if (neighbour != invalid_index) {
                subgrid_dynamic_viscosity = 0.5 * (cell_subgrid_dynamic_viscosity_[owner] +
                                                   cell_subgrid_dynamic_viscosity_[neighbour]);
            } else if (boundary_condition == BoundaryCondition::Extrapolation) {
                subgrid_dynamic_viscosity = cell_subgrid_dynamic_viscosity_[owner];
            }
        }
        const double viscosity = transport_.dynamic_viscosity + subgrid_dynamic_viscosity;
        const double divergence = velocity_x_gradient.x + velocity_y_gradient.y;
        const double tau_xx =
            2.0 * viscosity * velocity_x_gradient.x - (2.0 / 3.0) * viscosity * divergence;
        const double tau_yy =
            2.0 * viscosity * velocity_y_gradient.y - (2.0 / 3.0) * viscosity * divergence;
        const double tau_xy = viscosity * (velocity_x_gradient.y + velocity_y_gradient.x);
        const double traction_x = tau_xx * normal.x + tau_xy * normal.y;
        const double traction_y = tau_xy * normal.x + tau_yy * normal.y;
        const double heat_capacity_pressure =
            gas_.heat_capacity_ratio * gas_.gas_constant / (gas_.heat_capacity_ratio - 1.0);
        const double thermal_conductivity =
            transport_.dynamic_viscosity * heat_capacity_pressure / transport_.prandtl_number +
            subgrid_dynamic_viscosity * heat_capacity_pressure /
                subgrid_scale_.turbulent_prandtl_number;
        const double face_velocity_x = 0.5 * (left.velocity_x + right.velocity_x);
        const double face_velocity_y = 0.5 * (left.velocity_y + right.velocity_y);
        const double viscous_energy_flux = face_velocity_x * traction_x +
                                           face_velocity_y * traction_y +
                                           thermal_conductivity * dot(temperature_gradient, normal);
        evaluation.viscous_flux = {0.0, traction_x, traction_y, viscous_energy_flux};
        for (std::size_t component = 0; component < evaluation.total_flux.size(); ++component) {
            evaluation.total_flux[component] -= evaluation.viscous_flux[component];
        }
    }
    return evaluation;
}

void CompressibleFiniteVolumeOperator::compute(const Field<compressible_component_count>& solution,
                                               Field<compressible_component_count>& residual) {
    stable_time_step_prepared_solution_ = nullptr;
    compute_impl(solution, residual, false);
}

void CompressibleFiniteVolumeOperator::compute_after_stable_time_step(
    const Field<compressible_component_count>& solution,
    Field<compressible_component_count>& residual) {
    if (stable_time_step_prepared_solution_ != nullptr &&
        stable_time_step_prepared_solution_ != &solution) {
        stable_time_step_prepared_solution_ = nullptr;
        throw std::logic_error(
            "la reconstruction préparée ne correspond pas au champ fourni au résidu");
    }
    const bool reuse_preparation = stable_time_step_prepared_solution_ == &solution;
    stable_time_step_prepared_solution_ = nullptr;
    compute_impl(solution, residual, reuse_preparation);
}

void CompressibleFiniteVolumeOperator::compute_impl(
    const Field<compressible_component_count>& solution,
    Field<compressible_component_count>& residual, bool reuse_preparation) {
    if (solution.size() != mesh_.cell_count() || residual.size() != mesh_.cell_count()) {
        throw std::invalid_argument("taille de champ incompatible avec l'opérateur compressible");
    }
    if (!reuse_preparation) {
        prepare_solution(solution);
    }

    std::exception_ptr face_error;
    Index failed_face = invalid_index;
    const Index face_count = static_cast<Index>(mesh_.face_count());
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (Index face = 0; face < face_count; ++face) {
        try {
            const FaceFluxEvaluation evaluation = evaluate_face_flux(face);
            const double length = mesh_.face_length[face];
            for (std::size_t component = 0; component < compressible_component_count; ++component) {
                integrated_face_flux_(component, face) = evaluation.total_flux[component] * length;
            }
        } catch (...) {
#if PDE_HAS_OPENMP
#pragma omp critical(pde_face_flux_error)
#endif
            {
                if (failed_face == invalid_index || face < failed_face) {
                    failed_face = face;
                    face_error = std::current_exception();
                }
            }
        }
    }
    if (face_error) {
        std::rethrow_exception(face_error);
    }

#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256)
#endif
    for (Index cell = 0; cell < static_cast<Index>(mesh_.cell_count()); ++cell) {
        ConservativeState cell_residual{};
        for (const Index face : mesh_.faces_of_cell(cell)) {
            const double sign = mesh_.face_owner[face] == cell ? -1.0 : 1.0;
            for (std::size_t component = 0; component < compressible_component_count; ++component) {
                cell_residual[component] += sign * integrated_face_flux_(component, face);
            }
        }
        for (std::size_t component = 0; component < compressible_component_count; ++component) {
            residual(component, cell) = cell_residual[component];
        }
    }
}

AerodynamicLoads CompressibleFiniteVolumeOperator::compute_aerodynamic_loads(
    const Field<compressible_component_count>& solution, const AerodynamicReference& reference,
    std::span<const std::int32_t> boundary_tags) {
    reference.validate(gas_);
    const std::vector<WallFaceLoad> face_loads = compute_wall_face_loads(solution, boundary_tags);
    Vec2 pressure_force{};
    Vec2 viscous_force{};
    for (const WallFaceLoad& load : face_loads) {
        pressure_force = pressure_force + load.pressure_force;
        viscous_force = viscous_force + load.viscous_force;
    }
    return make_aerodynamic_loads(pressure_force, viscous_force, reference, gas_,
                                  face_loads.size());
}

bool CompressibleFiniteVolumeOperator::is_selected_wall_face(
    Index face, std::span<const std::int32_t> boundary_tags) const {
    if (mesh_.face_neighbour[face] != invalid_index) {
        return false;
    }
    const std::int32_t tag = mesh_.face_boundary_tag[face];
    return (boundary_tags.empty() ||
            std::find(boundary_tags.begin(), boundary_tags.end(), tag) != boundary_tags.end()) &&
           is_wall_condition(boundary_conditions_.at(tag));
}

std::vector<WallFaceLoad> CompressibleFiniteVolumeOperator::compute_wall_face_loads(
    const Field<compressible_component_count>& solution,
    std::span<const std::int32_t> boundary_tags) {
    prepare_solution(solution);

    std::vector<WallFaceLoad> loads;
    for (Index face = 0; face < mesh_.face_count(); ++face) {
        if (!is_selected_wall_face(face, boundary_tags)) {
            continue;
        }
        const std::int32_t tag = mesh_.face_boundary_tag[face];
        const FaceFluxEvaluation evaluation = evaluate_face_flux(face);

        const double length = mesh_.face_length[face];
        // Le flux total est F_inviscide - F_visqueux. Comme les normales
        // sortent du fluide, sa quantité de mouvement est la force exercée
        // par le fluide sur le solide.
        loads.push_back(
            {face,
             tag,
             {evaluation.inviscid_flux[1] * length, evaluation.inviscid_flux[2] * length},
             {-evaluation.viscous_flux[1] * length, -evaluation.viscous_flux[2] * length}});
    }
    if (loads.empty()) {
        throw std::invalid_argument("la sélection ne contient aucune face de paroi");
    }
    return loads;
}

std::vector<std::vector<Index>> CompressibleFiniteVolumeOperator::residual_state_stencil() const {
    std::vector<std::vector<Index>> reconstruction_stencils(mesh_.cell_count());
    for (Index cell = 0; cell < mesh_.cell_count(); ++cell) {
        reconstruction_stencils[cell] = reconstruction_.state_stencil(cell);
    }

    std::vector<std::vector<Index>> residual_stencils(mesh_.cell_count());
    for (Index cell = 0; cell < mesh_.cell_count(); ++cell) {
        auto& dependencies = residual_stencils[cell];
        dependencies = reconstruction_stencils[cell];
        // À une face intérieure, flux et corrections visqueuses utilisent
        // les deux reconstructions. À une frontière, l'état fantôme et la
        // viscosité SGS éventuelle dépendent seulement du côté propriétaire.
        for (const Index face : mesh_.faces_of_cell(cell)) {
            const Index owner = mesh_.face_owner[face];
            const Index other = owner == cell ? mesh_.face_neighbour[face] : owner;
            if (other != invalid_index) {
                const auto& stencil = reconstruction_stencils[other];
                dependencies.insert(dependencies.end(), stencil.begin(), stencil.end());
            }
        }
        std::sort(dependencies.begin(), dependencies.end());
        dependencies.erase(std::unique(dependencies.begin(), dependencies.end()),
                           dependencies.end());
    }
    return residual_stencils;
}

std::vector<std::vector<Index>> CompressibleFiniteVolumeOperator::aerodynamic_face_state_stencils(
    std::span<const std::int32_t> boundary_tags) const {
    std::vector<std::vector<Index>> stencils;
    for (Index face = 0; face < mesh_.face_count(); ++face) {
        if (is_selected_wall_face(face, boundary_tags)) {
            stencils.push_back(reconstruction_.state_stencil(mesh_.face_owner[face]));
        }
    }
    if (stencils.empty()) {
        throw std::invalid_argument("la sélection ne contient aucune face de paroi");
    }
    return stencils;
}

double CompressibleFiniteVolumeOperator::stable_time_step(
    const Field<compressible_component_count>& solution, double cfl) {
    stable_time_step_prepared_solution_ = nullptr;
    if (!(cfl > 0.0) || solution.size() != mesh_.cell_count()) {
        throw std::invalid_argument("CFL ou taille de champ invalide");
    }
    if (subgrid_scale_.enabled()) {
        reconstruction_.compute(solution, gas_);
        update_cell_subgrid_viscosity();
    }
    const Index cell_count = static_cast<Index>(mesh_.cell_count());
    double time_step = std::numeric_limits<double>::infinity();
    std::size_t invalid_denominator_count = 0U;
    std::exception_ptr cell_error;
    Index failed_cell = invalid_index;
#if PDE_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 256) reduction(min : time_step) \
    reduction(+ : invalid_denominator_count)
#endif
    for (Index cell = 0; cell < cell_count; ++cell) {
        try {
            const PrimitiveState state =
                subgrid_scale_.enabled() ? reconstruction_.cell_value(cell)
                                         : conservative_to_primitive(solution.value(cell), gas_);
            double denominator = 0.0;
            for (const Index face : mesh_.faces_of_cell(cell)) {
                const Vec2 normal = mesh_.face_normal(face);
                const double length = mesh_.face_length[face];
                const double normal_velocity =
                    std::abs(state.velocity_x * normal.x + state.velocity_y * normal.y);
                denominator += (normal_velocity + sound_speed(state, gas_)) * length;
                if (transport_.dynamic_viscosity > 0.0 || subgrid_scale_.enabled()) {
                    double diffusive_scale = transport_.dynamic_viscosity / state.density;
                    if (subgrid_scale_.enabled()) {
                        const double momentum_diffusivity =
                            (4.0 / 3.0) *
                            (transport_.dynamic_viscosity + cell_subgrid_dynamic_viscosity_[cell]) /
                            state.density;
                        const double thermal_diffusivity =
                            gas_.heat_capacity_ratio / state.density *
                            (transport_.dynamic_viscosity / transport_.prandtl_number +
                             cell_subgrid_dynamic_viscosity_[cell] /
                                 subgrid_scale_.turbulent_prandtl_number);
                        diffusive_scale = std::max(momentum_diffusivity, thermal_diffusivity);
                    }
                    denominator += 4.0 * diffusive_scale * length * length / mesh_.cell_area[cell];
                }
            }
            if (denominator > 0.0) {
                time_step = std::min(time_step, cfl * mesh_.cell_area[cell] / denominator);
            } else {
                ++invalid_denominator_count;
            }
        } catch (...) {
#if PDE_HAS_OPENMP
#pragma omp critical(pde_time_step_cell_error)
#endif
            {
                if (failed_cell == invalid_index || cell < failed_cell) {
                    failed_cell = cell;
                    cell_error = std::current_exception();
                }
            }
        }
    }
    if (cell_error) {
        std::rethrow_exception(cell_error);
    }
    if (invalid_denominator_count > 0U || !std::isfinite(time_step)) {
        throw std::runtime_error("cellule sans échelle temporelle stable");
    }
    if (subgrid_scale_.enabled()) {
        stable_time_step_prepared_solution_ = &solution;
    }
    return time_step;
}

}  // namespace pde
