#include "pde/numerics/subgrid_scale.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace pde {

void SubgridScaleProperties::validate() const {
    switch (model) {
        case SubgridScaleModel::None:
        case SubgridScaleModel::Vreman:
            break;
        default:
            throw std::invalid_argument("modèle sous-maille inconnu");
    }
    if (!(vreman_coefficient >= 0.0) || !std::isfinite(vreman_coefficient) ||
        !(turbulent_prandtl_number > 0.0) || !std::isfinite(turbulent_prandtl_number)) {
        throw std::invalid_argument("propriétés sous-maille invalides");
    }
    if (model == SubgridScaleModel::Vreman && !(vreman_coefficient > 0.0)) {
        throw std::invalid_argument("le coefficient de Vreman doit être strictement positif");
    }
}

double vreman_eddy_kinematic_viscosity(const VelocityGradient2d& gradient,
                                       const FilterMetric2d& filter_metric,
                                       double vreman_coefficient) {
    if (!std::isfinite(gradient.du_dx) || !std::isfinite(gradient.du_dy) ||
        !std::isfinite(gradient.dv_dx) || !std::isfinite(gradient.dv_dy) ||
        !std::isfinite(filter_metric.xx) || !std::isfinite(filter_metric.xy) ||
        !std::isfinite(filter_metric.yy) || !(filter_metric.xx > 0.0) ||
        !(filter_metric.yy > 0.0) || !(vreman_coefficient >= 0.0) ||
        !std::isfinite(vreman_coefficient)) {
        throw std::invalid_argument("gradient ou métrique de filtre Vreman invalide");
    }

    // Les invariants sont évalués après normalisation afin d'éviter les
    // débordements pour des unités ou des mailles très petites. La tolérance
    // relative refuse aussi les cellules numériquement dégénérées.
    const double metric_scale =
        std::max({filter_metric.xx, std::abs(filter_metric.xy), filter_metric.yy});
    const double normalized_metric_xx = filter_metric.xx / metric_scale;
    const double normalized_metric_xy = filter_metric.xy / metric_scale;
    const double normalized_metric_yy = filter_metric.yy / metric_scale;
    const double normalized_metric_determinant =
        normalized_metric_xx * normalized_metric_yy - normalized_metric_xy * normalized_metric_xy;
    constexpr double determinant_tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    if (!(normalized_metric_determinant > determinant_tolerance)) {
        throw std::invalid_argument("métrique de filtre Vreman non définie positive");
    }

    const double gradient_scale = std::max({std::abs(gradient.du_dx), std::abs(gradient.du_dy),
                                            std::abs(gradient.dv_dx), std::abs(gradient.dv_dy)});
    if (!(gradient_scale > std::numeric_limits<double>::min()) || vreman_coefficient == 0.0) {
        return 0.0;
    }
    const double a11 = gradient.du_dx / gradient_scale;
    const double a12 = gradient.du_dy / gradient_scale;
    const double a21 = gradient.dv_dx / gradient_scale;
    const double a22 = gradient.dv_dy / gradient_scale;
    const double normalized_denominator = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22;
    const double normalized_gradient_determinant = a11 * a22 - a12 * a21;
    const double square_root_metric_determinant =
        metric_scale * std::sqrt(normalized_metric_determinant);
    const double viscosity = vreman_coefficient * square_root_metric_determinant * gradient_scale *
                             std::abs(normalized_gradient_determinant) /
                             std::sqrt(normalized_denominator);
    if (!std::isfinite(viscosity)) {
        throw std::runtime_error("viscosité Vreman non finie");
    }
    return viscosity;
}

}  // namespace pde
