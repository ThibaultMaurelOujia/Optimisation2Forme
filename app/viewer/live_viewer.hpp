#pragma once

#include <SFML/Graphics/RenderWindow.hpp>
#include <SFML/Graphics/VertexArray.hpp>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "live_viewer_sampling.hpp"
#include "live_viewer_scalars.hpp"
#include "pde/core/field.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/flow_diagnostics.hpp"
#include "pde/physics/compressible_flow.hpp"
#include "structural_display.hpp"

namespace pde::app {

enum class LiveField {
    Density,
    Pressure,
    PressureCoefficient,
    Mach,
    Speed,
    Schlieren,
    SchlierenDark,
    Vorticity,
};

[[nodiscard]] LiveField parse_live_field(std::string_view name);
[[nodiscard]] std::string_view live_field_name(LiveField field) noexcept;

struct LiveViewerOptions {
    LiveField field{LiveField::Pressure};
    std::size_t update_interval{10U};
    unsigned int width{1200U};
    unsigned int height{800U};
    bool show_velocity_vectors{true};
    StructuralDisplayField structural_field{StructuralDisplayField::VonMises};

    void validate() const;
};

// Vue diagnostic séparée du solveur. Fermer la fenêtre désactive uniquement
// l'affichage : le calcul et la sortie finale continuent normalement.
class LiveViewer {
   public:
    LiveViewer(const Mesh2d& mesh, IdealGas gas, PrimitiveState reference_state,
               LiveViewerOptions options);
    LiveViewer(const Mesh2d& mesh, IdealGas gas, PrimitiveState reference_state,
               const Mesh2d& structural_mesh, LiveViewerOptions options);

    void update(std::size_t step, double time, const Field<compressible_component_count>& solution,
                bool force = false);
    void update(std::size_t step, double time, const Field<compressible_component_count>& solution,
                std::span<const double> structural_scalar, bool force = false);
    [[nodiscard]] bool wants_update(std::size_t step, bool force = false);
    void wait_until_closed();
    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] std::size_t displayed_frames() const noexcept { return displayed_frames_; }

   private:
    void build_surface_geometry();
    void build_structural_geometry();
    void configure_view(sf::Vector2u window_size);
    void rebuild_velocity_sampling(sf::Vector2u window_size);
    void process_events();
    void update_scalar_values(const Field<compressible_component_count>& solution);
    void update_surface_colors(double minimum, double maximum,
                               detail::VorticityDisplayScale vorticity_scale);
    detail::ScalarDisplayRange update_structural_colors(std::span<const double> structural_scalar);
    void update_velocity_vectors(const Field<compressible_component_count>& solution);
    void draw_frame();
    [[nodiscard]] sf::Vector2f screen_to_world(detail::ScreenPoint point) const;

    const Mesh2d& mesh_;
    const Mesh2d* structural_mesh_{nullptr};
    IdealGas gas_;
    double reference_pressure_{0.0};
    double reference_dynamic_pressure_{0.0};
    LiveViewerOptions options_;
    sf::RenderWindow window_;
    std::size_t displayed_frames_{0U};
    sf::VertexArray surface_{sf::PrimitiveType::Triangles};
    sf::VertexArray structural_surface_{sf::PrimitiveType::Triangles};
    sf::VertexArray boundary_edges_{sf::PrimitiveType::Lines};
    sf::VertexArray velocity_vector_outlines_{sf::PrimitiveType::Triangles};
    sf::VertexArray velocity_vectors_{sf::PrimitiveType::Triangles};
    std::vector<Index> surface_vertex_cells_;
    std::vector<Index> structural_surface_vertex_cells_;
    std::vector<double> scalar_values_;
    std::vector<double> sorted_scalar_values_;
    std::vector<double> sorted_structural_values_;
    detail::ScalarDisplayRange last_structural_range_{};
    std::optional<CompressibleFlowDiagnostics> flow_diagnostics_;
    detail::VelocitySamplingLayout velocity_sampling_;
    std::vector<double> sample_velocity_x_;
    std::vector<double> sample_velocity_y_;
    std::vector<double> sample_speeds_;
    std::vector<double> sorted_sample_speeds_;
    double domain_min_x_{0.0};
    double domain_max_x_{0.0};
    double domain_min_y_{0.0};
    double domain_max_y_{0.0};
};

}  // namespace pde::app
