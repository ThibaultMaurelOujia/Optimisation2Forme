#include "acoustics3d/materials.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace acoustics3d {

void SurfaceMaterial::validate() const {
    if (name.empty() || !(specific_impedance > 0.0) ||
        (!std::isfinite(specific_impedance) &&
         specific_impedance != std::numeric_limits<double>::infinity())) {
        throw std::invalid_argument("matériau acoustique surfacique invalide");
    }
}

double SurfaceMaterial::admittance() const noexcept {
    return std::isinf(specific_impedance) ? 0.0 : 1.0 / specific_impedance;
}

SurfaceMaterial SurfaceMaterial::rigid(std::string name) {
    return {std::move(name), std::numeric_limits<double>::infinity()};
}

SurfaceMaterial SurfaceMaterial::from_normal_incidence_absorption(std::string name,
                                                                  double absorption,
                                                                  const AirProperties& air) {
    air.validate();
    if (!(absorption >= 0.0 && absorption <= 1.0) || !std::isfinite(absorption)) {
        throw std::invalid_argument("coefficient d'absorption hors de [0,1]");
    }
    if (absorption == 0.0) {
        return rigid(std::move(name));
    }
    const double reflection_magnitude = std::sqrt(1.0 - absorption);
    const double normalized_impedance = (1.0 + reflection_magnitude) / (1.0 - reflection_magnitude);
    SurfaceMaterial material{std::move(name),
                             normalized_impedance * air.characteristic_impedance()};
    material.validate();
    return material;
}

MaterialId MaterialLibrary::add(SurfaceMaterial material) {
    material.validate();
    if (materials_.size() >= static_cast<std::size_t>(std::numeric_limits<MaterialId>::max())) {
        throw std::overflow_error("trop de matériaux acoustiques");
    }
    for (const auto& existing : materials_) {
        if (existing.name == material.name) {
            throw std::invalid_argument("nom de matériau acoustique dupliqué");
        }
    }
    materials_.push_back(std::move(material));
    return static_cast<MaterialId>(materials_.size());
}

const SurfaceMaterial& MaterialLibrary::at(MaterialId id) const {
    if (id == air_material_id || id > materials_.size()) {
        throw std::out_of_range("identifiant de matériau acoustique invalide");
    }
    return materials_[static_cast<std::size_t>(id) - 1U];
}

MaterialId MaterialLibrary::find(std::string_view name) const {
    for (std::size_t index = 0U; index < materials_.size(); ++index) {
        if (materials_[index].name == name) {
            return static_cast<MaterialId>(index + 1U);
        }
    }
    throw std::out_of_range("matériau acoustique inconnu");
}

}  // namespace acoustics3d
