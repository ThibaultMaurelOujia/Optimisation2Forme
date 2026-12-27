#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pde::app {

enum class StructuralDisplayField : std::uint8_t {
    VonMises,
    StressXx,
    StressYy,
    ShearStress,
    StrainXx,
    StrainYy,
    ShearStrain,
    Displacement,
};

[[nodiscard]] inline StructuralDisplayField parse_structural_display_field(std::string_view name) {
    if (name == "von-mises") {
        return StructuralDisplayField::VonMises;
    }
    if (name == "stress-xx") {
        return StructuralDisplayField::StressXx;
    }
    if (name == "stress-yy") {
        return StructuralDisplayField::StressYy;
    }
    if (name == "shear-stress" || name == "stress-xy") {
        return StructuralDisplayField::ShearStress;
    }
    if (name == "strain-xx") {
        return StructuralDisplayField::StrainXx;
    }
    if (name == "strain-yy") {
        return StructuralDisplayField::StrainYy;
    }
    if (name == "shear-strain" || name == "gamma-xy") {
        return StructuralDisplayField::ShearStrain;
    }
    if (name == "displacement") {
        return StructuralDisplayField::Displacement;
    }
    throw std::invalid_argument(
        "champ structurel temps réel inconnu : " + std::string(name) +
        " (attendu : von-mises, stress-xx, stress-yy, shear-stress, strain-xx, "
        "strain-yy, shear-strain ou displacement)");
}

[[nodiscard]] inline std::string_view structural_display_field_name(
    StructuralDisplayField field) noexcept {
    switch (field) {
        case StructuralDisplayField::VonMises:
            return "von-mises";
        case StructuralDisplayField::StressXx:
            return "stress-xx";
        case StructuralDisplayField::StressYy:
            return "stress-yy";
        case StructuralDisplayField::ShearStress:
            return "shear-stress";
        case StructuralDisplayField::StrainXx:
            return "strain-xx";
        case StructuralDisplayField::StrainYy:
            return "strain-yy";
        case StructuralDisplayField::ShearStrain:
            return "shear-strain";
        case StructuralDisplayField::Displacement:
            return "displacement";
    }
    return "unknown";
}

[[nodiscard]] inline std::string_view structural_display_field_unit(
    StructuralDisplayField field) noexcept {
    switch (field) {
        case StructuralDisplayField::VonMises:
        case StructuralDisplayField::StressXx:
        case StructuralDisplayField::StressYy:
        case StructuralDisplayField::ShearStress:
            return "Pa";
        case StructuralDisplayField::StrainXx:
        case StructuralDisplayField::StrainYy:
        case StructuralDisplayField::ShearStrain:
            return "1";
        case StructuralDisplayField::Displacement:
            return "m";
    }
    return "?";
}

[[nodiscard]] inline bool structural_display_field_is_nonnegative(
    StructuralDisplayField field) noexcept {
    return field == StructuralDisplayField::VonMises ||
           field == StructuralDisplayField::Displacement;
}

}  // namespace pde::app
