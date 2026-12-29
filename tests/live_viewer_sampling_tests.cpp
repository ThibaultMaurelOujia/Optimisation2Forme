#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "../app/viewer/live_viewer_sampling.hpp"
#include "../app/viewer/live_viewer_scalars.hpp"
#include "../app/viewer/structural_display.hpp"

namespace {

using pde::app::detail::ScreenPoint;

pde::app::detail::VorticityDisplayScale vorticity_scale_from_values(
    std::span<const double> values) {
    std::vector<double> magnitudes(values.size());
    std::transform(values.begin(), values.end(), magnitudes.begin(),
                   [](double value) { return std::abs(value); });
    std::sort(magnitudes.begin(), magnitudes.end());
    return pde::app::detail::vorticity_display_scale(magnitudes);
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message);
    }
}

std::vector<ScreenPoint> regular_screen_points(unsigned int width, unsigned int height,
                                               unsigned int step) {
    std::vector<ScreenPoint> points;
    for (unsigned int y = step / 2U; y < height; y += step) {
        for (unsigned int x = step / 2U; x < width; x += step) {
            points.push_back({static_cast<double>(x), static_cast<double>(y)});
        }
    }
    return points;
}

void test_regular_deterministic_layout() {
    constexpr unsigned int width = 1200U;
    constexpr unsigned int height = 800U;
    const auto points = regular_screen_points(width, height, 10U);
    const auto first = pde::app::detail::build_velocity_sampling_layout(points, width, height);
    const auto second = pde::app::detail::build_velocity_sampling_layout(points, width, height);
    auto reversed_points = points;
    std::reverse(reversed_points.begin(), reversed_points.end());
    const auto reversed =
        pde::app::detail::build_velocity_sampling_layout(reversed_points, width, height);

    require(first.samples == second.samples, "l'échantillonnage n'est pas déterministe");
    require(first.samples.size() == reversed.samples.size(),
            "l'ordre des cellules modifie le nombre de flèches");
    require(first.samples.size() == first.column_count * first.row_count,
            "une grille dense doit renseigner chaque ancre");
    require(first.samples.size() <= pde::app::detail::maximum_velocity_sample_count,
            "la limite de densité n'est pas respectée");
    require(first.samples.size() >= 150U, "la grille 1200x800 est excessivement clairsemée");

    std::unordered_set<std::size_t> sources;
    for (std::size_t sample = 0U; sample < first.samples.size(); ++sample) {
        require(sources.insert(first.samples[sample].source_index).second,
                "une cellule alimente plusieurs flèches");
        const std::size_t row = sample / first.column_count;
        const std::size_t column = sample % first.column_count;
        require_near(first.samples[sample].anchor.x,
                     (static_cast<double>(column) + 0.5) * first.step_x, 1.0e-12,
                     "ancre horizontale irrégulière");
        require_near(first.samples[sample].anchor.y,
                     (static_cast<double>(row) + 0.5) * first.step_y, 1.0e-12,
                     "ancre verticale irrégulière");
        require(first.samples[sample].anchor == reversed.samples[sample].anchor,
                "l'ordre des cellules déplace une ancre écran");
    }

    const double minimum_spacing = std::min(first.step_x, first.step_y);
    require(minimum_spacing >= pde::app::detail::minimum_velocity_spacing_pixels,
            "espacement écran inférieur au contrat de lisibilité");
}

void test_adaptive_density() {
    const auto small_points = regular_screen_points(400U, 300U, 8U);
    const auto large_points = regular_screen_points(1200U, 800U, 8U);
    const auto small = pde::app::detail::build_velocity_sampling_layout(small_points, 400U, 300U);
    const auto large = pde::app::detail::build_velocity_sampling_layout(large_points, 1200U, 800U);
    require(large.samples.size() > small.samples.size(),
            "la densité ne s'adapte pas à la surface de la fenêtre");

    const std::vector<ScreenPoint> coarse_points{
        {100.0, 100.0}, {300.0, 100.0}, {500.0, 100.0}, {700.0, 100.0},
        {100.0, 300.0}, {300.0, 300.0}, {500.0, 300.0}, {700.0, 300.0},
        {100.0, 500.0}, {300.0, 500.0}, {500.0, 500.0}, {700.0, 500.0},
        {100.0, 700.0}, {300.0, 700.0}, {500.0, 700.0}, {700.0, 700.0}};
    const auto coarse = pde::app::detail::build_velocity_sampling_layout(coarse_points, 800U, 800U);
    require(!coarse.samples.empty(), "un maillage grossier perd tous ses vecteurs");
    require(coarse.samples.size() <= 2U, "un maillage grossier répète excessivement ses vitesses");

    const std::vector<ScreenPoint> sparse_wide_points{{1000.0, 120.0}, {3000.0, 120.0}};
    const auto sparse_wide =
        pde::app::detail::build_velocity_sampling_layout(sparse_wide_points, 4000U, 240U);
    require(sparse_wide.samples.size() == 1U,
            "une fenêtre très large contourne la limite imposée par le maillage");
}

void test_holes_are_not_filled_from_far_away() {
    std::vector<ScreenPoint> points;
    for (unsigned int y = 20U; y < 600U; y += 20U) {
        for (unsigned int x = 20U; x < 200U; x += 20U) {
            points.push_back({static_cast<double>(x), static_cast<double>(y)});
        }
    }
    const auto layout = pde::app::detail::build_velocity_sampling_layout(points, 1000U, 600U);
    require(!layout.samples.empty(), "la zone occupée n'est pas échantillonnée");
    for (const auto& sample : layout.samples) {
        const ScreenPoint source = points[sample.source_index];
        const double distance = std::hypot(source.x - sample.anchor.x, source.y - sample.anchor.y);
        require(distance <= layout.maximum_assignment_distance + 1.0e-12,
                "une flèche est alimentée au-delà du rayon autorisé");
        require(sample.anchor.x < 300.0, "une flèche est placée dans une grande zone vide");
    }
}

void test_ties_prefer_the_lowest_cell_index() {
    const std::vector<ScreenPoint> points{{40.0, 50.0}, {60.0, 50.0}};
    const auto layout = pde::app::detail::build_velocity_sampling_layout(points, 100U, 100U);
    require(layout.samples.size() == 1U, "le cas d'égalité doit produire une seule flèche");
    require(layout.samples.front().source_index == 0U,
            "le départage d'une égalité n'est pas stable");
}

void test_polygon_occupancy_excludes_solids_and_exterior() {
    const std::array<ScreenPoint, 4U> square{ScreenPoint{10.0, 10.0}, ScreenPoint{90.0, 10.0},
                                             ScreenPoint{90.0, 90.0}, ScreenPoint{10.0, 90.0}};
    require(pde::app::detail::point_in_polygon({50.0, 50.0}, square),
            "un point intérieur au fluide a été rejeté");
    require(pde::app::detail::point_in_polygon({10.0, 45.0}, square),
            "un point de frontière a été rejeté");
    require(!pde::app::detail::point_in_polygon({5.0, 50.0}, square),
            "une ancre extérieure a été conservée");

    const std::array<ScreenPoint, 4U> solid_hole{ScreenPoint{35.0, 35.0}, ScreenPoint{65.0, 35.0},
                                                 ScreenPoint{65.0, 65.0}, ScreenPoint{35.0, 65.0}};
    require(pde::app::detail::point_in_polygon({50.0, 50.0}, solid_hole),
            "le test ne détecte pas une ancre placée dans un solide");
}

void test_arrow_dimensions_remain_readable_and_non_overlapping() {
    constexpr double spacing = 60.0;
    const auto hidden = pde::app::detail::velocity_arrow_dimensions(0.0, spacing);
    const auto weak = pde::app::detail::velocity_arrow_dimensions(0.25, spacing);
    const auto strong = pde::app::detail::velocity_arrow_dimensions(1.0, spacing);
    require(hidden.length == 0.0, "une vitesse nulle produit une flèche");
    require(weak.length > 0.0 && strong.length > weak.length,
            "la longueur ne traduit pas la vitesse relative");
    require(strong.length <= 0.42 * spacing,
            "la flèche peut chevaucher excessivement l'ancre voisine");
    require(strong.head_length > 0.0 && strong.head_length < strong.length,
            "la pointe de flèche est illisible");
    require(strong.shaft_half_width > 0.0 && strong.head_half_width > strong.shaft_half_width,
            "les largeurs de flèche sont invalides");

    const ScreenPoint anchor{100.0, 80.0};
    const auto right = pde::app::detail::build_velocity_arrow_geometry(anchor, 3.0, 0.0, strong);
    require(right.tip.x > anchor.x, "une vitesse positive en x pointe vers la gauche");
    require_near(right.tip.y, anchor.y, 1.0e-12, "une vitesse horizontale incline la flèche");
    const auto upward = pde::app::detail::build_velocity_arrow_geometry(anchor, 0.0, 2.0, strong);
    require(upward.tip.y < anchor.y, "l'orientation verticale n'applique pas la convention écran");
}

void test_pressure_coefficient_uses_target_reference() {
    constexpr double density = 1.225;
    constexpr double velocity = 68.0;
    constexpr double reference_pressure = 101325.0;
    const double dynamic_pressure =
        pde::app::detail::reference_dynamic_pressure(density, velocity, 0.0);
    require_near(dynamic_pressure, 0.5 * density * velocity * velocity, 1.0e-12,
                 "la pression dynamique de référence est incorrecte");
    require_near(pde::app::detail::pressure_coefficient(reference_pressure + dynamic_pressure,
                                                        reference_pressure, dynamic_pressure),
                 1.0, 1.0e-14, "Cp=1 n'est pas reproduit");
    require_near(pde::app::detail::pressure_coefficient(reference_pressure - 0.5 * dynamic_pressure,
                                                        reference_pressure, dynamic_pressure),
                 -0.5, 1.0e-14, "un Cp négatif n'est pas reproduit");
}

void test_pressure_coefficient_has_a_fixed_comparable_scale() {
    const std::array<double, 5U> first_frame{-0.2, -0.1, 0.0, 0.4, 2.8};
    const std::array<double, 3U> second_frame{-8.0, 0.2, 0.3};
    const auto range = pde::app::detail::scalar_display_range(first_frame, true);
    const auto second_range = pde::app::detail::scalar_display_range(second_frame, true);
    require_near(range.minimum, -1.0, 0.0, "la borne basse Cp n'est pas fixe");
    require_near(range.maximum, 1.0, 0.0, "la borne haute Cp n'est pas fixe");
    require_near(second_range.minimum, range.minimum, 0.0,
                 "la borne basse Cp dépend de l'image courante");
    require_near(second_range.maximum, range.maximum, 0.0,
                 "la borne haute Cp dépend de l'image courante");

    bool zero_speed_rejected = false;
    try {
        static_cast<void>(pde::app::detail::pressure_coefficient(101325.0, 101325.0, 0.0));
    } catch (const std::invalid_argument&) {
        zero_speed_rejected = true;
    }
    require(zero_speed_rejected, "Cp accepte une pression dynamique de référence nulle");
}

void test_historical_schlieren_uses_the_global_maximum() {
    const std::array<double, 5U> gradients{0.0, 0.0, 0.25, 1.0, 100.0};
    const auto range = pde::app::detail::scalar_display_range(
        gradients, pde::app::detail::ScalarDisplayPolicy::MaximumNonnegative);
    require_near(range.minimum, 0.0, 0.0, "le Schlieren bleu ne part pas de zéro");
    require_near(range.maximum, 100.0, 0.0,
                 "le Schlieren bleu n'utilise pas le maximum global historique");
}

void test_dark_schlieren_uses_a_nonnegative_robust_scale() {
    const std::array<double, 5U> gradients{0.0, 0.0, 0.25, 1.0, 100.0};
    const auto range = pde::app::detail::scalar_display_range(
        gradients, pde::app::detail::ScalarDisplayPolicy::RobustNonnegative);
    require_near(range.minimum, 0.0, 0.0, "le Schlieren sombre ne part pas de zéro");
    require_near(range.maximum, 1.0, 0.0, "un gradient Schlieren isolé sature toute l'échelle");

    const std::array<double, 3U> uniform{0.0, 0.0, 0.0};
    const auto uniform_range = pde::app::detail::scalar_display_range(
        uniform, pde::app::detail::ScalarDisplayPolicy::RobustNonnegative);
    require_near(uniform_range.minimum, 0.0, 0.0, "borne basse Schlieren uniforme incorrecte");
    require_near(uniform_range.maximum, 0.0, 0.0, "borne haute Schlieren uniforme incorrecte");
}

void test_historical_schlieren_palette_matches_the_five_reference_colors() {
    using pde::app::detail::RgbColor;
    struct ReferenceColor {
        double normalized_gradient;
        RgbColor color;
    };
    constexpr std::array<ReferenceColor, 5U> references{
        ReferenceColor{0.0, {0U, 0U, 0U}},       ReferenceColor{0.1225, {0U, 0U, 128U}},
        ReferenceColor{0.49, {0U, 0U, 255U}},    ReferenceColor{0.7225, {128U, 128U, 255U}},
        ReferenceColor{1.0, {255U, 255U, 255U}},
    };
    for (const auto& reference : references) {
        const auto actual =
            pde::app::detail::historical_schlieren_color(reference.normalized_gradient);
        require(actual == reference.color,
                "la palette Schlieren bleue ne reproduit pas une couleur historique");
    }
}

void test_schlieren_grayscale_is_white_then_monotonically_darker() {
    const double uniform = pde::app::detail::schlieren_grayscale_intensity(0.0);
    const double moderate = pde::app::detail::schlieren_grayscale_intensity(0.5);
    const double strong = pde::app::detail::schlieren_grayscale_intensity(1.0);
    require_near(uniform, 1.0, 0.0, "un champ uniforme n'est pas blanc en Schlieren");
    require(uniform > moderate && moderate > strong,
            "le Schlieren ne s'assombrit pas avec le gradient de densité");
    require_near(pde::app::detail::schlieren_grayscale_intensity(4.0), strong, 0.0,
                 "la saturation Schlieren modifie la couleur au-delà de l'échelle");
}

void test_structural_stress_palette_is_distinct_and_sequential() {
    using pde::app::detail::RgbColor;
    const RgbColor minimum = pde::app::detail::structural_stress_color(0.0);
    const RgbColor middle = pde::app::detail::structural_stress_color(0.5);
    const RgbColor maximum = pde::app::detail::structural_stress_color(1.0);
    require(minimum == RgbColor{20U, 8U, 45U},
            "la palette structurelle ne part pas du violet sombre attendu");
    require(maximum == RgbColor{252U, 253U, 191U},
            "la palette structurelle ne termine pas au jaune pâle attendu");
    require(minimum != middle && middle != maximum,
            "la palette structurelle ne distingue pas trois niveaux de contrainte");
    require(pde::app::detail::structural_stress_color(-2.0) == minimum &&
                pde::app::detail::structural_stress_color(3.0) == maximum,
            "la palette structurelle ne sature pas dans [0,1]");
}

void test_structural_signed_palette_and_field_contract() {
    using pde::app::StructuralDisplayField;
    using pde::app::detail::RgbColor;
    require(pde::app::detail::structural_signed_color(0.0) == RgbColor{0U, 104U, 55U},
            "la palette structurelle signée ne part pas du vert attendu");
    require(pde::app::detail::structural_signed_color(0.5) == RgbColor{247U, 247U, 247U},
            "zéro n'est pas blanc dans la palette structurelle signée");
    require(pde::app::detail::structural_signed_color(1.0) == RgbColor{118U, 42U, 131U},
            "la palette structurelle signée ne termine pas au violet attendu");

    require(pde::app::parse_structural_display_field("shear-stress") ==
                StructuralDisplayField::ShearStress,
            "la contrainte de cisaillement n'est pas sélectionnable");
    require(pde::app::parse_structural_display_field("stress-xy") ==
                StructuralDisplayField::ShearStress,
            "l'alias stress-xy n'est pas sélectionnable");
    require(pde::app::parse_structural_display_field("shear-strain") ==
                StructuralDisplayField::ShearStrain,
            "la déformation de cisaillement n'est pas sélectionnable");
    require(
        pde::app::structural_display_field_unit(StructuralDisplayField::StressXx) == "Pa" &&
            pde::app::structural_display_field_unit(StructuralDisplayField::Displacement) == "m",
        "les unités structurelles d'affichage sont incorrectes");
    require(
        pde::app::structural_display_field_is_nonnegative(StructuralDisplayField::VonMises) &&
            !pde::app::structural_display_field_is_nonnegative(StructuralDisplayField::ShearStress),
        "le caractère signé des champs structurels est incorrect");

    bool unknown_rejected = false;
    try {
        static_cast<void>(pde::app::parse_structural_display_field("pressure"));
    } catch (const std::invalid_argument&) {
        unknown_rejected = true;
    }
    require(unknown_rejected, "un champ structurel inconnu a été accepté");
}

void test_vorticity_scale_uses_magnitude_percentiles() {
    std::array<double, 201U> magnitudes{};
    magnitudes[199U] = 256.0;
    magnitudes[200U] = 4096.0;
    const auto scale = pde::app::detail::vorticity_display_scale(magnitudes);
    require_near(scale.clipping_magnitude, 256.0, 0.0, "la vorticité n'utilise pas q99,5(|omega|)");
    require_near(scale.soft_magnitude, 1.0, 0.0,
                 "le plancher L/256 de l'échelle asinh n'est pas appliqué");

    const std::array<double, 4U> irrotational{0.0, 0.0, 0.0, 0.0};
    const auto zero_scale = pde::app::detail::vorticity_display_scale(irrotational);
    require_near(zero_scale.soft_magnitude, 0.0, 0.0,
                 "une vorticité nulle produit une échelle douce non nulle");
    require_near(zero_scale.clipping_magnitude, 0.0, 0.0,
                 "une vorticité nulle produit une saturation non nulle");
    require_near(pde::app::detail::normalized_vorticity(0.0, zero_scale), 0.5, 0.0,
                 "une vorticité nulle n'est pas au centre de la palette");
}

void test_vorticity_asinh_is_symmetric_monotone_and_saturating() {
    constexpr pde::app::detail::VorticityDisplayScale scale{1.0, 256.0};
    constexpr std::array<double, 9U> values{-1024.0, -256.0, -16.0, -1.0,  0.0,
                                            1.0,     16.0,   256.0, 1024.0};
    double previous = -1.0;
    for (const double value : values) {
        const double normalized = pde::app::detail::normalized_vorticity(value, scale);
        require(normalized >= previous, "la compression asinh de vorticité n'est pas monotone");
        previous = normalized;
    }
    require_near(pde::app::detail::normalized_vorticity(0.0, scale), 0.5, 0.0,
                 "zéro n'est pas blanc dans la palette divergente");
    for (const double magnitude : std::array<double, 4U>{0.25, 1.0, 16.0, 255.0}) {
        const double positive = pde::app::detail::normalized_vorticity(magnitude, scale);
        const double negative = pde::app::detail::normalized_vorticity(-magnitude, scale);
        require_near(negative, 1.0 - positive, 1.0e-15,
                     "les deux signes de vorticité ne sont pas symétriques");
    }
    require_near(pde::app::detail::normalized_vorticity(-1024.0, scale), 0.0, 0.0,
                 "la vorticité négative ne sature pas sous -L");
    require_near(pde::app::detail::normalized_vorticity(-256.0, scale), 0.0, 0.0,
                 "la vorticité négative ne rejoint pas la palette à -L");
    require_near(pde::app::detail::normalized_vorticity(256.0, scale), 1.0, 0.0,
                 "la vorticité positive ne rejoint pas la palette à L");
    require_near(pde::app::detail::normalized_vorticity(1024.0, scale), 1.0, 0.0,
                 "la vorticité positive ne sature pas au-dessus de L");
}

void test_vorticity_scale_is_invariant_to_order_and_sign() {
    const std::array<double, 11U> values{-80.0, -5.0, -0.25, -0.01, 0.0,  0.02,
                                         0.5,   3.0,  12.0,  48.0,  900.0};
    auto permuted = values;
    std::rotate(permuted.begin(), permuted.begin() + 4, permuted.end());
    auto inverted = permuted;
    std::transform(inverted.begin(), inverted.end(), inverted.begin(),
                   [](double value) { return -value; });

    const auto reference = vorticity_scale_from_values(values);
    require(vorticity_scale_from_values(permuted) == reference,
            "une permutation modifie l'échelle de vorticité");
    require(vorticity_scale_from_values(inverted) == reference,
            "l'inversion des signes modifie l'échelle de vorticité");
}

}  // namespace

int main() {
    try {
        test_regular_deterministic_layout();
        test_adaptive_density();
        test_holes_are_not_filled_from_far_away();
        test_ties_prefer_the_lowest_cell_index();
        test_polygon_occupancy_excludes_solids_and_exterior();
        test_arrow_dimensions_remain_readable_and_non_overlapping();
        test_pressure_coefficient_uses_target_reference();
        test_pressure_coefficient_has_a_fixed_comparable_scale();
        test_historical_schlieren_uses_the_global_maximum();
        test_dark_schlieren_uses_a_nonnegative_robust_scale();
        test_historical_schlieren_palette_matches_the_five_reference_colors();
        test_schlieren_grayscale_is_white_then_monotonically_darker();
        test_structural_stress_palette_is_distinct_and_sequential();
        test_structural_signed_palette_and_field_contract();
        test_vorticity_scale_uses_magnitude_percentiles();
        test_vorticity_asinh_is_symmetric_monotone_and_saturating();
        test_vorticity_scale_is_invariant_to_order_and_sign();
        std::cout << "Visualiseur temps réel : 17 tests réussis\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Échec du test d'échantillonnage : " << error.what() << '\n';
        return 1;
    }
}
