#include "live_viewer.hpp"

#include <SFML/Graphics/Color.hpp>
#include <SFML/Graphics/View.hpp>
#include <SFML/System/String.hpp>
#include <SFML/Window/Event.hpp>
#include <SFML/Window/Keyboard.hpp>
#include <SFML/Window/VideoMode.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace pde::app {
namespace {

sf::VideoMode validated_video_mode(const LiveViewerOptions& options,
                                   double reference_dynamic_pressure) {
    options.validate();
    if (options.field == LiveField::PressureCoefficient && !(reference_dynamic_pressure > 0.0)) {
        throw std::invalid_argument(
            "--live-field cp exige une vitesse de référence strictement positive");
    }
    return sf::VideoMode({options.width, options.height});
}

double scalar_value(LiveField field, const PrimitiveState& state, const IdealGas& gas,
                    double reference_pressure, double reference_dynamic_pressure) {
    switch (field) {
        case LiveField::Density:
            return state.density;
        case LiveField::Pressure:
            return state.pressure;
        case LiveField::PressureCoefficient:
            return detail::pressure_coefficient(state.pressure, reference_pressure,
                                                reference_dynamic_pressure);
        case LiveField::Mach:
            return std::hypot(state.velocity_x, state.velocity_y) / sound_speed(state, gas);
        case LiveField::Speed:
            return std::hypot(state.velocity_x, state.velocity_y);
        case LiveField::Schlieren:
        case LiveField::SchlierenDark:
        case LiveField::Vorticity:
            break;
    }
    throw std::runtime_error("diagnostic P2 demandé sans son champ précalculé");
}

sf::Color interpolate_color(sf::Color left, sf::Color right, double fraction) {
    const auto channel = [fraction](std::uint8_t first, std::uint8_t second) {
        const double interpolated =
            static_cast<double>(first) + fraction * (static_cast<double>(second) - first);
        return static_cast<std::uint8_t>(std::clamp(std::lround(interpolated), 0L, 255L));
    };
    return {channel(left.r, right.r), channel(left.g, right.g), channel(left.b, right.b)};
}

sf::Color diagnostic_colormap(double normalized_value) {
    constexpr std::array<sf::Color, 5> colors{sf::Color{49, 54, 149}, sf::Color{69, 117, 180},
                                              sf::Color{116, 173, 105}, sf::Color{254, 224, 139},
                                              sf::Color{165, 0, 38}};
    const double scaled = std::clamp(normalized_value, 0.0, 1.0) * (colors.size() - 1U);
    const auto lower = static_cast<std::size_t>(scaled);
    const auto upper = std::min(lower + 1U, colors.size() - 1U);
    return interpolate_color(colors[lower], colors[upper], scaled - static_cast<double>(lower));
}

sf::Color vorticity_colormap(double normalized_value) {
    constexpr std::array<sf::Color, 3> colors{sf::Color{33, 102, 172}, sf::Color{247, 247, 247},
                                              sf::Color{178, 24, 43}};
    const double scaled = std::clamp(normalized_value, 0.0, 1.0) * (colors.size() - 1U);
    const auto lower = static_cast<std::size_t>(scaled);
    const auto upper = std::min(lower + 1U, colors.size() - 1U);
    return interpolate_color(colors[lower], colors[upper], scaled - static_cast<double>(lower));
}

sf::Color historical_schlieren_colormap(double normalized_gradient) {
    const auto color = detail::historical_schlieren_color(normalized_gradient);
    return {color.red, color.green, color.blue};
}

sf::Color dark_schlieren_colormap(double normalized_gradient) {
    const double intensity = detail::schlieren_grayscale_intensity(normalized_gradient);
    const auto channel =
        static_cast<std::uint8_t>(std::clamp(std::lround(255.0 * intensity), 0L, 255L));
    return {channel, channel, channel};
}

sf::Color structural_stress_colormap(double normalized_stress) {
    const detail::RgbColor color = detail::structural_stress_color(normalized_stress);
    return {color.red, color.green, color.blue};
}

sf::Color structural_signed_colormap(double normalized_value) {
    const detail::RgbColor color = detail::structural_signed_color(normalized_value);
    return {color.red, color.green, color.blue};
}

detail::ScalarDisplayPolicy display_policy(LiveField field) {
    switch (field) {
        case LiveField::PressureCoefficient:
            return detail::ScalarDisplayPolicy::FixedPressureCoefficient;
        case LiveField::Schlieren:
            return detail::ScalarDisplayPolicy::MaximumNonnegative;
        case LiveField::SchlierenDark:
            return detail::ScalarDisplayPolicy::RobustNonnegative;
        case LiveField::Density:
        case LiveField::Pressure:
        case LiveField::Mach:
        case LiveField::Speed:
            return detail::ScalarDisplayPolicy::RobustSequential;
        case LiveField::Vorticity:
            break;
    }
    throw std::logic_error("la vorticité possède une normalisation non linéaire dédiée");
}

sf::Vector2f display_position(const Mesh2d& mesh, Index node) {
    return {static_cast<float>(mesh.node_x[node]), static_cast<float>(-mesh.node_y[node])};
}

}  // namespace

LiveField parse_live_field(std::string_view name) {
    if (name == "density") {
        return LiveField::Density;
    }
    if (name == "pressure") {
        return LiveField::Pressure;
    }
    if (name == "cp") {
        return LiveField::PressureCoefficient;
    }
    if (name == "mach") {
        return LiveField::Mach;
    }
    if (name == "speed") {
        return LiveField::Speed;
    }
    if (name == "schlieren") {
        return LiveField::Schlieren;
    }
    if (name == "schlieren-dark") {
        return LiveField::SchlierenDark;
    }
    if (name == "vorticity") {
        return LiveField::Vorticity;
    }
    throw std::invalid_argument("champ temps réel inconnu : " + std::string(name) +
                                " (attendu : density, pressure, cp, mach, speed, schlieren, "
                                "schlieren-dark ou vorticity)");
}

std::string_view live_field_name(LiveField field) noexcept {
    switch (field) {
        case LiveField::Density:
            return "density";
        case LiveField::Pressure:
            return "pressure";
        case LiveField::PressureCoefficient:
            return "cp";
        case LiveField::Mach:
            return "mach";
        case LiveField::Speed:
            return "speed";
        case LiveField::Schlieren:
            return "schlieren";
        case LiveField::SchlierenDark:
            return "schlieren-dark";
        case LiveField::Vorticity:
            return "vorticity";
    }
    return "unknown";
}

void LiveViewerOptions::validate() const {
    if (update_interval == 0U) {
        throw std::invalid_argument("--live-every doit être strictement positif");
    }
    if (width < 320U || height < 240U) {
        throw std::invalid_argument("la fenêtre temps réel doit mesurer au moins 320x240 pixels");
    }
}

LiveViewer::LiveViewer(const Mesh2d& mesh, IdealGas gas, PrimitiveState reference_state,
                       LiveViewerOptions options)
    : mesh_(mesh),
      gas_(gas),
      reference_pressure_(reference_state.pressure),
      reference_dynamic_pressure_(detail::reference_dynamic_pressure(
          reference_state.density, reference_state.velocity_x, reference_state.velocity_y)),
      options_(options),
      window_(validated_video_mode(options, reference_dynamic_pressure_),
              "PDE - visualisation temps reel"),
      scalar_values_(mesh.cell_count()),
      sorted_scalar_values_(mesh.cell_count()) {
    gas_.validate();
    static_cast<void>(primitive_to_conservative(reference_state, gas_));
    if (mesh_.node_count() == 0U || mesh_.cell_count() == 0U) {
        throw std::invalid_argument("impossible de visualiser un maillage vide");
    }
    if (options_.field == LiveField::Schlieren || options_.field == LiveField::SchlierenDark ||
        options_.field == LiveField::Vorticity) {
        flow_diagnostics_.emplace(mesh_);
    }
    window_.setFramerateLimit(60U);
    build_surface_geometry();
    configure_view(window_.getSize());
}

LiveViewer::LiveViewer(const Mesh2d& mesh, IdealGas gas, PrimitiveState reference_state,
                       const Mesh2d& structural_mesh, LiveViewerOptions options)
    : LiveViewer(mesh, gas, reference_state, options) {
    if (structural_mesh.node_count() == 0U || structural_mesh.cell_count() == 0U) {
        throw std::invalid_argument("impossible de visualiser une structure vide");
    }
    structural_mesh_ = &structural_mesh;
    sorted_structural_values_.resize(structural_mesh.cell_count());
    build_structural_geometry();
}

void LiveViewer::build_surface_geometry() {
    const auto [minimum_x, maximum_x] =
        std::minmax_element(mesh_.node_x.begin(), mesh_.node_x.end());
    const auto [minimum_y, maximum_y] =
        std::minmax_element(mesh_.node_y.begin(), mesh_.node_y.end());
    domain_min_x_ = *minimum_x;
    domain_max_x_ = *maximum_x;
    domain_min_y_ = *minimum_y;
    domain_max_y_ = *maximum_y;
    if (!(domain_max_x_ > domain_min_x_) || !(domain_max_y_ > domain_min_y_)) {
        throw std::invalid_argument("boîte englobante du maillage dégénérée");
    }

    std::size_t triangle_count = 0U;
    for (Index cell = 0; cell < mesh_.cell_count(); ++cell) {
        triangle_count += mesh_.nodes_of_cell(cell).size() - 2U;
    }
    surface_.resize(3U * triangle_count);
    surface_vertex_cells_.resize(surface_.getVertexCount());
    std::size_t vertex_index = 0U;
    for (Index cell = 0; cell < mesh_.cell_count(); ++cell) {
        const auto nodes = mesh_.nodes_of_cell(cell);
        for (std::size_t local = 1U; local + 1U < nodes.size(); ++local) {
            const std::array<Index, 3> triangle{nodes[0], nodes[local], nodes[local + 1U]};
            for (const Index node : triangle) {
                surface_[vertex_index].position = display_position(mesh_, node);
                surface_vertex_cells_[vertex_index] = cell;
                ++vertex_index;
            }
        }
    }

    for (Index face = 0; face < mesh_.face_count(); ++face) {
        if (mesh_.face_neighbour[face] != invalid_index) {
            continue;
        }
        boundary_edges_.append(
            sf::Vertex{display_position(mesh_, mesh_.face_node_a[face]), sf::Color{25, 25, 25}});
        boundary_edges_.append(
            sf::Vertex{display_position(mesh_, mesh_.face_node_b[face]), sf::Color{25, 25, 25}});
    }
}

void LiveViewer::build_structural_geometry() {
    std::size_t triangle_count = 0U;
    for (Index cell = 0U; cell < structural_mesh_->cell_count(); ++cell) {
        const std::size_t node_count = structural_mesh_->nodes_of_cell(cell).size();
        if (node_count < 3U) {
            throw std::invalid_argument("cellule structurelle dégénérée dans le visualiseur");
        }
        triangle_count += node_count - 2U;
    }
    structural_surface_.resize(3U * triangle_count);
    structural_surface_vertex_cells_.resize(structural_surface_.getVertexCount());
    std::size_t vertex_index = 0U;
    for (Index cell = 0U; cell < structural_mesh_->cell_count(); ++cell) {
        const auto nodes = structural_mesh_->nodes_of_cell(cell);
        for (std::size_t local = 1U; local + 1U < nodes.size(); ++local) {
            const std::array<Index, 3U> triangle{nodes[0], nodes[local], nodes[local + 1U]};
            for (const Index node : triangle) {
                structural_surface_[vertex_index].position =
                    display_position(*structural_mesh_, node);
                structural_surface_vertex_cells_[vertex_index] = cell;
                ++vertex_index;
            }
        }
    }
}

void LiveViewer::configure_view(sf::Vector2u window_size) {
    if (window_size.x == 0U || window_size.y == 0U) {
        rebuild_velocity_sampling(window_size);
        return;
    }
    double width = 1.08 * (domain_max_x_ - domain_min_x_);
    double height = 1.08 * (domain_max_y_ - domain_min_y_);
    const double window_aspect =
        static_cast<double>(window_size.x) / static_cast<double>(window_size.y);
    if (width / height < window_aspect) {
        width = height * window_aspect;
    } else {
        height = width / window_aspect;
    }
    const sf::Vector2f center{static_cast<float>(0.5 * (domain_min_x_ + domain_max_x_)),
                              static_cast<float>(-0.5 * (domain_min_y_ + domain_max_y_))};
    window_.setView(sf::View(center, {static_cast<float>(width), static_cast<float>(height)}));
    rebuild_velocity_sampling(window_size);
}

void LiveViewer::rebuild_velocity_sampling(sf::Vector2u window_size) {
    velocity_sampling_ = {};
    sample_velocity_x_.clear();
    sample_velocity_y_.clear();
    sample_speeds_.clear();
    sorted_sample_speeds_.clear();
    if (!options_.show_velocity_vectors || window_size.x == 0U || window_size.y == 0U) {
        return;
    }

    const sf::View view = window_.getView();
    const sf::Vector2f center = view.getCenter();
    const sf::Vector2f size = view.getSize();
    const double left = static_cast<double>(center.x) - 0.5 * static_cast<double>(size.x);
    const double top = static_cast<double>(center.y) - 0.5 * static_cast<double>(size.y);
    const auto to_screen = [&](double physical_x, double physical_y) {
        return detail::ScreenPoint{
            (physical_x - left) / static_cast<double>(size.x) * static_cast<double>(window_size.x),
            (-physical_y - top) / static_cast<double>(size.y) * static_cast<double>(window_size.y),
        };
    };
    std::vector<detail::ScreenPoint> cell_centers(mesh_.cell_count());
    for (Index cell = 0U; cell < mesh_.cell_count(); ++cell) {
        cell_centers[cell] = to_screen(mesh_.cell_x[cell], mesh_.cell_y[cell]);
    }
    velocity_sampling_ =
        detail::build_velocity_sampling_layout(cell_centers, window_size.x, window_size.y);

    std::vector<detail::ScreenPoint> screen_nodes(mesh_.node_count());
    for (Index node = 0U; node < mesh_.node_count(); ++node) {
        screen_nodes[node] = to_screen(mesh_.node_x[node], mesh_.node_y[node]);
    }
    std::vector<bool> source_used(mesh_.cell_count(), false);
    std::vector<detail::ScreenPoint> polygon;
    std::vector<detail::VelocitySample> fluid_samples;
    fluid_samples.reserve(velocity_sampling_.samples.size());
    for (auto sample : velocity_sampling_.samples) {
        Index containing_cell = invalid_index;
        for (Index cell = 0U; cell < mesh_.cell_count(); ++cell) {
            if (source_used[cell]) {
                continue;
            }
            const auto nodes = mesh_.nodes_of_cell(cell);
            polygon.clear();
            polygon.reserve(nodes.size());
            for (const Index node : nodes) {
                polygon.push_back(screen_nodes[node]);
            }
            if (detail::point_in_polygon(sample.anchor, polygon)) {
                containing_cell = cell;
                break;
            }
        }
        if (containing_cell != invalid_index) {
            source_used[containing_cell] = true;
            sample.source_index = containing_cell;
            fluid_samples.push_back(sample);
        }
    }
    velocity_sampling_.samples = std::move(fluid_samples);
    const std::size_t sample_count = velocity_sampling_.samples.size();
    sample_velocity_x_.resize(sample_count);
    sample_velocity_y_.resize(sample_count);
    sample_speeds_.resize(sample_count);
    sorted_sample_speeds_.resize(sample_count);
}

sf::Vector2f LiveViewer::screen_to_world(detail::ScreenPoint point) const {
    const sf::Vector2u window_size = window_.getSize();
    const sf::View view = window_.getView();
    const sf::Vector2f center = view.getCenter();
    const sf::Vector2f size = view.getSize();
    const double normalized_x = point.x / static_cast<double>(window_size.x) - 0.5;
    const double normalized_y = point.y / static_cast<double>(window_size.y) - 0.5;
    return {
        static_cast<float>(static_cast<double>(center.x) + normalized_x * size.x),
        static_cast<float>(static_cast<double>(center.y) + normalized_y * size.y),
    };
}

void LiveViewer::process_events() {
    while (const auto event = window_.pollEvent()) {
        const auto* key = event->getIf<sf::Event::KeyPressed>();
        if (event->is<sf::Event::Closed>() ||
            (key != nullptr && key->code == sf::Keyboard::Key::Escape)) {
            window_.close();
        } else if (const auto* resized = event->getIf<sf::Event::Resized>()) {
            configure_view(resized->size);
        }
    }
}

void LiveViewer::update_scalar_values(const Field<compressible_component_count>& solution) {
    if (solution.size() != mesh_.cell_count()) {
        throw std::invalid_argument("taille de champ incompatible avec le visualiseur");
    }
    if (flow_diagnostics_.has_value()) {
        flow_diagnostics_->update(solution, gas_);
        const bool use_density_gradient =
            options_.field == LiveField::Schlieren || options_.field == LiveField::SchlierenDark;
        const std::span<const double> diagnostic =
            use_density_gradient ? flow_diagnostics_->density_gradient_magnitude()
                                 : flow_diagnostics_->vorticity();
        std::copy(diagnostic.begin(), diagnostic.end(), scalar_values_.begin());
    } else {
        for (Index cell = 0; cell < mesh_.cell_count(); ++cell) {
            const auto primitive = conservative_to_primitive(solution.value(cell), gas_);
            scalar_values_[cell] = scalar_value(options_.field, primitive, gas_,
                                                reference_pressure_, reference_dynamic_pressure_);
        }
    }
    if (options_.field == LiveField::Vorticity) {
        std::transform(scalar_values_.begin(), scalar_values_.end(), sorted_scalar_values_.begin(),
                       [](double value) {
                           if (!std::isfinite(value)) {
                               throw std::invalid_argument("vorticité non finie à afficher");
                           }
                           return std::abs(value);
                       });
    } else {
        sorted_scalar_values_ = scalar_values_;
    }
    std::sort(sorted_scalar_values_.begin(), sorted_scalar_values_.end());
}

void LiveViewer::update_surface_colors(double minimum, double maximum,
                                       detail::VorticityDisplayScale vorticity_scale) {
    const double range = maximum - minimum;
    for (std::size_t vertex = 0; vertex < surface_.getVertexCount(); ++vertex) {
        const double scalar = scalar_values_[surface_vertex_cells_[vertex]];
        const double normalized = options_.field == LiveField::Vorticity
                                      ? detail::normalized_vorticity(scalar, vorticity_scale)
                                      : (range > 0.0 ? (scalar - minimum) / range : 0.5);
        if (options_.field == LiveField::Schlieren) {
            surface_[vertex].color = historical_schlieren_colormap(range > 0.0 ? normalized : 0.0);
        } else if (options_.field == LiveField::SchlierenDark) {
            surface_[vertex].color = dark_schlieren_colormap(range > 0.0 ? normalized : 0.0);
        } else if (options_.field == LiveField::Vorticity) {
            surface_[vertex].color = vorticity_colormap(normalized);
        } else {
            surface_[vertex].color = diagnostic_colormap(normalized);
        }
    }
}

detail::ScalarDisplayRange LiveViewer::update_structural_colors(
    std::span<const double> structural_scalar) {
    if (structural_mesh_ == nullptr || structural_scalar.size() != structural_mesh_->cell_count()) {
        throw std::invalid_argument(
            "taille du champ scalaire incompatible avec la structure affichée");
    }
    const bool nonnegative = structural_display_field_is_nonnegative(options_.structural_field);
    for (const double value : structural_scalar) {
        if (!std::isfinite(value) || (nonnegative && value < 0.0)) {
            throw std::invalid_argument("champ structurel non fini ou hors de son domaine");
        }
    }
    std::transform(structural_scalar.begin(), structural_scalar.end(),
                   sorted_structural_values_.begin(),
                   [nonnegative](double value) { return nonnegative ? value : std::abs(value); });
    std::sort(sorted_structural_values_.begin(), sorted_structural_values_.end());
    const detail::ScalarDisplayRange magnitude_range = detail::scalar_display_range(
        sorted_structural_values_, detail::ScalarDisplayPolicy::RobustNonnegative);
    const detail::ScalarDisplayRange range =
        nonnegative ? magnitude_range
                    : detail::ScalarDisplayRange{-magnitude_range.maximum, magnitude_range.maximum};
    const double extent = range.maximum - range.minimum;
    for (std::size_t vertex = 0U; vertex < structural_surface_.getVertexCount(); ++vertex) {
        const double value = structural_scalar[structural_surface_vertex_cells_[vertex]];
        const double normalized =
            extent > 0.0 ? (value - range.minimum) / extent : (nonnegative ? 0.0 : 0.5);
        structural_surface_[vertex].color = nonnegative ? structural_stress_colormap(normalized)
                                                        : structural_signed_colormap(normalized);
    }
    last_structural_range_ = range;
    return range;
}

void LiveViewer::update_velocity_vectors(const Field<compressible_component_count>& solution) {
    velocity_vector_outlines_.clear();
    velocity_vectors_.clear();
    if (!options_.show_velocity_vectors || velocity_sampling_.samples.empty()) {
        return;
    }

    for (std::size_t sample_index = 0U; sample_index < velocity_sampling_.samples.size();
         ++sample_index) {
        const auto cell = static_cast<Index>(velocity_sampling_.samples[sample_index].source_index);
        const auto primitive = conservative_to_primitive(solution.value(cell), gas_);
        sample_velocity_x_[sample_index] = primitive.velocity_x;
        sample_velocity_y_[sample_index] = primitive.velocity_y;
        sample_speeds_[sample_index] = std::hypot(primitive.velocity_x, primitive.velocity_y);
    }
    sorted_sample_speeds_ = sample_speeds_;
    std::sort(sorted_sample_speeds_.begin(), sorted_sample_speeds_.end());
    const std::size_t scale_index =
        static_cast<std::size_t>(0.95 * static_cast<double>(sorted_sample_speeds_.size() - 1U));
    double speed_scale = sorted_sample_speeds_[scale_index];
    if (!(speed_scale > 0.0)) {
        speed_scale = sorted_sample_speeds_.back();
    }
    if (!(speed_scale > 0.0)) {
        return;
    }

    const double anchor_spacing = std::min(velocity_sampling_.step_x, velocity_sampling_.step_y);
    const auto append_triangle = [this](sf::VertexArray& vertices, detail::ScreenPoint first,
                                        detail::ScreenPoint second, detail::ScreenPoint third,
                                        sf::Color color) {
        vertices.append(sf::Vertex{screen_to_world(first), color});
        vertices.append(sf::Vertex{screen_to_world(second), color});
        vertices.append(sf::Vertex{screen_to_world(third), color});
    };
    const auto append_arrow =
        [&append_triangle](sf::VertexArray& vertices, detail::ScreenPoint anchor, double velocity_x,
                           double velocity_y, detail::ArrowDimensions dimensions, double outline,
                           sf::Color color) {
            const auto geometry = detail::build_velocity_arrow_geometry(
                anchor, velocity_x, velocity_y, dimensions, outline);
            append_triangle(vertices, geometry.tail_left, geometry.shaft_left, geometry.shaft_right,
                            color);
            append_triangle(vertices, geometry.tail_left, geometry.shaft_right, geometry.tail_right,
                            color);
            append_triangle(vertices, geometry.tip, geometry.head_left, geometry.head_right, color);
        };

    for (std::size_t sample_index = 0U; sample_index < velocity_sampling_.samples.size();
         ++sample_index) {
        const double relative_speed = sample_speeds_[sample_index] / speed_scale;
        const auto dimensions = detail::velocity_arrow_dimensions(relative_speed, anchor_spacing);
        if (!(dimensions.length > 0.0)) {
            continue;
        }
        const auto anchor = velocity_sampling_.samples[sample_index].anchor;
        append_arrow(velocity_vector_outlines_, anchor, sample_velocity_x_[sample_index],
                     sample_velocity_y_[sample_index], dimensions, 1.25,
                     sf::Color{15, 15, 15, 225});
        append_arrow(velocity_vectors_, anchor, sample_velocity_x_[sample_index],
                     sample_velocity_y_[sample_index], dimensions, 0.0,
                     sf::Color{248, 248, 248, 225});
    }
}

void LiveViewer::draw_frame() {
    if (!window_.isOpen()) {
        return;
    }
    const sf::Color background =
        options_.field == LiveField::Schlieren ? sf::Color::Black : sf::Color{238, 238, 238};
    window_.clear(background);
    window_.draw(surface_);
    window_.draw(structural_surface_);
    window_.draw(boundary_edges_);
    window_.draw(velocity_vector_outlines_);
    window_.draw(velocity_vectors_);
    window_.display();
    ++displayed_frames_;
}

void LiveViewer::update(std::size_t step, double time,
                        const Field<compressible_component_count>& solution, bool force) {
    update(step, time, solution, {}, force);
}

bool LiveViewer::wants_update(std::size_t step, bool force) {
    process_events();
    return window_.isOpen() && (force || step % options_.update_interval == 0U);
}

void LiveViewer::update(std::size_t step, double time,
                        const Field<compressible_component_count>& solution,
                        std::span<const double> structural_scalar, bool force) {
    if (!wants_update(step, force)) {
        return;
    }
    if ((structural_mesh_ == nullptr) != structural_scalar.empty()) {
        throw std::invalid_argument(
            structural_mesh_ == nullptr
                ? "un champ structurel a été fourni sans maillage structurel"
                : "le visualiseur couplé exige un champ structurel à chaque image");
    }
    update_scalar_values(solution);
    detail::VorticityDisplayScale vorticity_scale;
    detail::ScalarDisplayRange display_range;
    if (options_.field == LiveField::Vorticity) {
        vorticity_scale = detail::vorticity_display_scale(sorted_scalar_values_);
        const double magnitude = vorticity_scale.clipping_magnitude;
        display_range = magnitude > 0.0 ? detail::ScalarDisplayRange{-magnitude, magnitude}
                                        : detail::ScalarDisplayRange{0.0, 0.0};
    } else {
        display_range =
            detail::scalar_display_range(sorted_scalar_values_, display_policy(options_.field));
    }
    const double minimum = display_range.minimum;
    const double maximum = display_range.maximum;
    update_surface_colors(minimum, maximum, vorticity_scale);
    if (structural_mesh_ != nullptr) {
        static_cast<void>(update_structural_colors(structural_scalar));
    }
    update_velocity_vectors(solution);

    std::ostringstream title;
    title << "PDE | " << live_field_name(options_.field) << " | step=" << step
          << " | t=" << std::scientific << std::setprecision(3) << time << " | [" << minimum << ", "
          << maximum << "]";
    if (structural_mesh_ != nullptr) {
        title << " | solide " << structural_display_field_name(options_.structural_field) << "=["
              << last_structural_range_.minimum << ", " << last_structural_range_.maximum << "] "
              << structural_display_field_unit(options_.structural_field);
    }
    window_.setTitle(sf::String(title.str()));
    draw_frame();
}

void LiveViewer::wait_until_closed() {
    while (window_.isOpen()) {
        process_events();
        draw_frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
}

bool LiveViewer::is_open() const noexcept { return window_.isOpen(); }

}  // namespace pde::app
