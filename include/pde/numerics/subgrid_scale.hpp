#pragma once

#include <cstddef>
#include <cstdint>

namespace pde {

enum class SubgridScaleModel : std::uint8_t { None, Vreman };

struct SubgridScaleProperties {
    SubgridScaleModel model{SubgridScaleModel::None};
    double vreman_coefficient{0.07};
    double turbulent_prandtl_number{0.7};

    void validate() const;
    [[nodiscard]] bool enabled() const noexcept { return model != SubgridScaleModel::None; }
};

struct VelocityGradient2d {
    double du_dx{0.0};
    double du_dy{0.0};
    double dv_dx{0.0};
    double dv_dy{0.0};
};

// Tenseur de filtre G en longueur au carré. Pour les moyennes top-hat de
// cellule, G = 12 M où M est le tenseur des seconds moments centraux.
struct FilterMetric2d {
    double xx{0.0};
    double xy{0.0};
    double yy{0.0};
};

struct SubgridScaleDiagnostics {
    std::size_t active_cell_count{0U};
    double maximum_kinematic_viscosity{0.0};
    double area_weighted_mean_kinematic_viscosity{0.0};
    double maximum_dynamic_viscosity{0.0};
    double maximum_dynamic_to_molecular_viscosity_ratio{0.0};
    double integrated_dissipation{0.0};
};

[[nodiscard]] double vreman_eddy_kinematic_viscosity(const VelocityGradient2d& gradient,
                                                     const FilterMetric2d& filter_metric,
                                                     double vreman_coefficient);

}  // namespace pde
