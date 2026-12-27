#pragma once

#include <cstddef>

#include "pde/core/types.hpp"
#include "pde/mesh/mesh.hpp"

namespace pde {

// Résumé déterministe d'une série de métriques. Les percentiles emploient une
// interpolation linéaire entre les valeurs triées.
struct MetricDistribution {
    std::size_t count{0U};
    double minimum{0.0};
    double percentile_01{0.0};
    double median{0.0};
    double percentile_95{0.0};
    double percentile_99{0.0};
    double maximum{0.0};
};

struct CellMetricLocation {
    bool valid{false};
    double value{0.0};
    Index cell{invalid_index};
    Vec2 position;
};

struct FaceMetricLocation {
    bool valid{false};
    double value{0.0};
    Index face{invalid_index};
    Index node_a{invalid_index};
    Index node_b{invalid_index};
    Index owner{invalid_index};
    Index neighbour{invalid_index};
    Vec2 position;
};

struct MeshQualityOptions {
    Vec2 flow_direction{1.0, 0.0};
    double chord_length{1.0};
    double wake_length_in_chords{2.0};
    double wake_half_height_in_chords{0.15};
    double anisotropy_threshold{1.5};

    void validate() const;
};

struct MeshQualityReport {
    std::size_t node_count{0U};
    std::size_t cell_count{0U};
    std::size_t face_count{0U};
    std::size_t triangle_count{0U};
    std::size_t quadrilateral_count{0U};
    std::size_t other_cell_count{0U};

    MetricDistribution triangle_native_quality;
    MetricDistribution quadrilateral_native_quality;
    MetricDistribution minimum_cell_angle_degrees;
    MetricDistribution maximum_cell_angle_degrees;
    MetricDistribution cell_aspect_ratio;
    CellMetricLocation minimum_triangle_native_quality_location;
    CellMetricLocation minimum_quadrilateral_native_quality_location;

    MetricDistribution internal_nonorthogonality_degrees;
    MetricDistribution internal_skewness;
    // Rapport max(A_owner, A_neighbour) / min(...). La face étant commune,
    // c'est aussi le rapport des épaisseurs effectives A / longueur_face.
    MetricDistribution internal_normal_expansion_ratio;
    FaceMetricLocation maximum_internal_nonorthogonality_location;
    FaceMetricLocation maximum_internal_skewness_location;
    FaceMetricLocation maximum_internal_normal_expansion_location;

    std::size_t wall_face_count{0U};
    MetricDistribution wall_nonorthogonality_degrees;
    MetricDistribution wall_principal_axis_alignment_degrees;
    MetricDistribution wall_tangential_spacing;
    MetricDistribution wall_normal_height;
    FaceMetricLocation maximum_wall_nonorthogonality_location;
    FaceMetricLocation maximum_wall_principal_axis_alignment_location;

    bool has_trailing_edge{false};
    Vec2 trailing_edge;
    std::size_t trailing_edge_incident_cell_count{0U};
    double trailing_edge_downstream_support{0.0};
    double trailing_edge_crossflow_support{0.0};
    MetricDistribution trailing_edge_wall_spacing;
    MetricDistribution trailing_edge_normal_height;

    std::size_t wake_cell_count{0U};
    std::size_t wake_quadrilateral_count{0U};
    std::size_t wake_anisotropic_cell_count{0U};
    MetricDistribution wake_aspect_ratio;
    MetricDistribution wake_principal_axis_alignment_degrees;
};

// Les frontières dont le nom contient Wall, Airfoil ou Paroi sont reconnues
// comme parois, selon la même convention provisoire que pde_solve.
[[nodiscard]] MeshQualityReport analyze_mesh_quality(const Mesh2d& mesh,
                                                     const MeshQualityOptions& options = {});

}  // namespace pde
