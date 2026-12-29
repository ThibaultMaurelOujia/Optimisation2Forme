#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace pde::app::detail {

struct ScalarDisplayRange {
    double minimum{0.0};
    double maximum{1.0};
};

enum class ScalarDisplayPolicy {
    RobustSequential,
    FixedPressureCoefficient,
    MaximumNonnegative,
    RobustNonnegative,
};

struct VorticityDisplayScale {
    double soft_magnitude{0.0};
    double clipping_magnitude{0.0};

    bool operator==(const VorticityDisplayScale&) const = default;
};

struct RgbColor {
    std::uint8_t red{0U};
    std::uint8_t green{0U};
    std::uint8_t blue{0U};

    bool operator==(const RgbColor&) const = default;
};

// Palette séquentielle réservée à la structure. Elle reste volontairement
// distincte de la palette bleu/vert/jaune/rouge des champs fluides.
[[nodiscard]] inline RgbColor structural_stress_color(double normalized_stress) {
    if (!std::isfinite(normalized_stress)) {
        throw std::invalid_argument("contrainte normalisée non finie");
    }
    constexpr std::array<RgbColor, 5U> colors{RgbColor{20U, 8U, 45U}, RgbColor{84U, 15U, 109U},
                                              RgbColor{187U, 55U, 84U}, RgbColor{249U, 142U, 8U},
                                              RgbColor{252U, 253U, 191U}};
    const double scaled =
        std::clamp(normalized_stress, 0.0, 1.0) * static_cast<double>(colors.size() - 1U);
    const auto lower = static_cast<std::size_t>(scaled);
    const auto upper = std::min(lower + 1U, colors.size() - 1U);
    const double fraction = scaled - static_cast<double>(lower);
    const auto channel = [fraction](std::uint8_t first, std::uint8_t second) {
        const double interpolated =
            static_cast<double>(first) + fraction * (static_cast<double>(second) - first);
        return static_cast<std::uint8_t>(std::clamp(std::lround(interpolated), 0L, 255L));
    };
    return {channel(colors[lower].red, colors[upper].red),
            channel(colors[lower].green, colors[upper].green),
            channel(colors[lower].blue, colors[upper].blue)};
}

// Les composantes signées utilisent une palette divergente vert-blanc-violet,
// distincte à la fois du fluide et de la palette séquentielle de von Mises.
[[nodiscard]] inline RgbColor structural_signed_color(double normalized_value) {
    if (!std::isfinite(normalized_value)) {
        throw std::invalid_argument("valeur structurelle normalisée non finie");
    }
    constexpr std::array<RgbColor, 3U> colors{RgbColor{0U, 104U, 55U}, RgbColor{247U, 247U, 247U},
                                              RgbColor{118U, 42U, 131U}};
    const double scaled = std::clamp(normalized_value, 0.0, 1.0) * 2.0;
    const auto lower = static_cast<std::size_t>(scaled);
    const auto upper = std::min(lower + 1U, colors.size() - 1U);
    const double fraction = scaled - static_cast<double>(lower);
    const auto channel = [fraction](std::uint8_t first, std::uint8_t second) {
        const double interpolated =
            static_cast<double>(first) + fraction * (static_cast<double>(second) - first);
        return static_cast<std::uint8_t>(std::clamp(std::lround(interpolated), 0L, 255L));
    };
    return {channel(colors[lower].red, colors[upper].red),
            channel(colors[lower].green, colors[upper].green),
            channel(colors[lower].blue, colors[upper].blue)};
}

// Cette échelle physique fixe rend deux images Cp directement comparables et
// évite qu'une surpression modérée devienne rouge uniquement parce qu'elle se
// trouve au percentile supérieur de l'image courante.
inline constexpr ScalarDisplayRange pressure_coefficient_display_range{-1.0, 1.0};

[[nodiscard]] inline double reference_dynamic_pressure(double density, double velocity_x,
                                                       double velocity_y) {
    if (!(density > 0.0) || !std::isfinite(density) || !std::isfinite(velocity_x) ||
        !std::isfinite(velocity_y)) {
        throw std::invalid_argument("état de référence invalide pour calculer Cp");
    }
    const double dynamic_pressure =
        0.5 * density * (velocity_x * velocity_x + velocity_y * velocity_y);
    if (!std::isfinite(dynamic_pressure)) {
        throw std::invalid_argument("pression dynamique de référence non finie pour Cp");
    }
    return dynamic_pressure;
}

[[nodiscard]] inline double pressure_coefficient(double pressure, double reference_pressure,
                                                 double dynamic_pressure) {
    if (!std::isfinite(pressure) || !std::isfinite(reference_pressure) ||
        !(dynamic_pressure > 0.0) || !std::isfinite(dynamic_pressure)) {
        throw std::invalid_argument("référence invalide pour calculer Cp");
    }
    const double coefficient = (pressure - reference_pressure) / dynamic_pressure;
    if (!std::isfinite(coefficient)) {
        throw std::invalid_argument("coefficient de pression non fini");
    }
    return coefficient;
}

// La distribution de |omega| est souvent extrêmement concentrée. Le percentile
// 90 fixe la zone quasi linéaire de la compression asinh et le percentile 99,5
// sa saturation. Le plancher L/256 borne le rapport des deux échelles, y compris
// lorsqu'au moins 90 % du domaine est exactement irrotationnel.
[[nodiscard]] inline VorticityDisplayScale vorticity_display_scale(
    std::span<const double> sorted_magnitudes) {
    if (sorted_magnitudes.empty()) {
        throw std::invalid_argument("aucune magnitude de vorticité à afficher");
    }
    for (std::size_t index = 0U; index < sorted_magnitudes.size(); ++index) {
        const double magnitude = sorted_magnitudes[index];
        if (!(magnitude >= 0.0) || !std::isfinite(magnitude) ||
            (index > 0U && magnitude < sorted_magnitudes[index - 1U])) {
            throw std::invalid_argument("magnitudes de vorticité invalides ou non triées");
        }
    }

    const auto percentile = [sorted_magnitudes](double fraction) {
        const double position = fraction * static_cast<double>(sorted_magnitudes.size() - 1U);
        const auto lower = static_cast<std::size_t>(std::floor(position));
        const auto upper = std::min(lower + 1U, sorted_magnitudes.size() - 1U);
        const double interpolation = position - static_cast<double>(lower);
        return sorted_magnitudes[lower] +
               interpolation * (sorted_magnitudes[upper] - sorted_magnitudes[lower]);
    };

    const double clipping_magnitude = percentile(0.995);
    if (!(clipping_magnitude > 0.0)) {
        return {};
    }
    const double soft_magnitude = std::max(percentile(0.90), clipping_magnitude / 256.0);
    return {soft_magnitude, clipping_magnitude};
}

// Retourne la coordonnée [0,1] de la palette divergente. Zéro reste exactement
// au centre, les deux signes sont traités symétriquement et seules les valeurs
// au-delà de L sont saturées. Le champ physique n'est jamais modifié.
[[nodiscard]] inline double normalized_vorticity(double value, VorticityDisplayScale scale) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("vorticité non finie à afficher");
    }
    if (!std::isfinite(scale.soft_magnitude) || !std::isfinite(scale.clipping_magnitude) ||
        scale.soft_magnitude < 0.0 || scale.clipping_magnitude < 0.0 ||
        (scale.clipping_magnitude > 0.0 &&
         (!(scale.soft_magnitude > 0.0) || scale.soft_magnitude > scale.clipping_magnitude))) {
        throw std::invalid_argument("échelle asinh de vorticité invalide");
    }
    if (!(scale.clipping_magnitude > 0.0)) {
        return 0.5;
    }

    const double clipped = std::clamp(value, -scale.clipping_magnitude, scale.clipping_magnitude);
    const double denominator = std::asinh(scale.clipping_magnitude / scale.soft_magnitude);
    const double signed_coordinate = std::asinh(clipped / scale.soft_magnitude) / denominator;
    return 0.5 * (signed_coordinate + 1.0);
}

[[nodiscard]] inline ScalarDisplayRange scalar_display_range(std::span<const double> sorted_values,
                                                             ScalarDisplayPolicy policy) {
    if (sorted_values.empty()) {
        throw std::invalid_argument("aucune valeur scalaire à afficher");
    }
    if (policy == ScalarDisplayPolicy::FixedPressureCoefficient) {
        return pressure_coefficient_display_range;
    }

    if (!std::isfinite(sorted_values.front()) || !std::isfinite(sorted_values.back())) {
        throw std::invalid_argument("échelle scalaire non finie");
    }

    const std::size_t last_index = sorted_values.size() - 1U;
    const double last_index_as_double = static_cast<double>(last_index);
    const std::size_t lower_index = static_cast<std::size_t>(0.02 * last_index_as_double);
    const std::size_t upper_index = static_cast<std::size_t>(0.98 * last_index_as_double);

    if (policy == ScalarDisplayPolicy::MaximumNonnegative ||
        policy == ScalarDisplayPolicy::RobustNonnegative) {
        if (sorted_values.front() < 0.0) {
            throw std::invalid_argument("un champ non négatif contient une valeur négative");
        }
        double maximum = policy == ScalarDisplayPolicy::MaximumNonnegative
                             ? sorted_values.back()
                             : sorted_values[upper_index];
        if (!(maximum > 0.0)) {
            maximum = sorted_values.back();
        }
        return {0.0, maximum};
    }

    ScalarDisplayRange range{sorted_values[lower_index], sorted_values[upper_index]};
    if (!(range.maximum > range.minimum)) {
        range = {sorted_values.front(), sorted_values.back()};
    }
    if (!std::isfinite(range.minimum) || !std::isfinite(range.maximum)) {
        throw std::invalid_argument("échelle scalaire non finie");
    }
    return range;
}

// Compatibilité de l'API pure utilisée par les tests et les futurs clients
// qui ne distinguent que Cp des champs séquentiels.
[[nodiscard]] inline ScalarDisplayRange scalar_display_range(std::span<const double> sorted_values,
                                                             bool use_pressure_coefficient_scale) {
    return scalar_display_range(sorted_values, use_pressure_coefficient_scale
                                                   ? ScalarDisplayPolicy::FixedPressureCoefficient
                                                   : ScalarDisplayPolicy::RobustSequential);
}

// Intensité d'un Schlieren synthétique : le fond uniforme reste blanc et
// les gradients forts deviennent noirs. La valeur reçue est déjà
// normalisée par l'échelle robuste de l'image.
[[nodiscard]] inline double schlieren_grayscale_intensity(double normalized_gradient) {
    if (!std::isfinite(normalized_gradient)) {
        throw std::invalid_argument("gradient Schlieren non fini");
    }
    constexpr double contrast = 4.0;
    return std::exp(-contrast * std::clamp(normalized_gradient, 0.0, 1.0));
}

// Palette historique du solveur structuré : le module du gradient est
// d'abord amplifié par une racine carrée, puis parcourt noir -> bleu pur ->
// blanc. L'entrée est le rapport |grad(rho)| / max(|grad(rho)|) de l'image.
[[nodiscard]] inline RgbColor historical_schlieren_color(double normalized_gradient) {
    if (!std::isfinite(normalized_gradient)) {
        throw std::invalid_argument("gradient Schlieren normalisé non fini");
    }
    const double transformed = std::sqrt(std::clamp(normalized_gradient, 0.0, 1.0));
    const auto to_channel = [](double value) {
        return static_cast<std::uint8_t>(std::clamp(value, 0.0, 255.0) + 0.5);
    };
    if (transformed < 0.7) {
        return {0U, 0U, to_channel(255.0 * transformed / 0.7)};
    }
    const auto red_green = to_channel(255.0 * (transformed - 0.7) / 0.3);
    return {red_green, red_green, 255U};
}

}  // namespace pde::app::detail
