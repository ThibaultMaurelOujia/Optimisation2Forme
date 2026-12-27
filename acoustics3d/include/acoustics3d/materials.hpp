#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "acoustics3d/types.hpp"

namespace acoustics3d {

struct SurfaceMaterial {
    std::string name;
    // Impédance acoustique surfacique spécifique [Pa.s/m]. L'infini
    // représente une paroi rigide. Le jalon actif est purement résistif.
    double specific_impedance{0.0};

    void validate() const;
    [[nodiscard]] double admittance() const noexcept;
    [[nodiscard]] static SurfaceMaterial rigid(std::string name = "rigid");
    [[nodiscard]] static SurfaceMaterial from_normal_incidence_absorption(std::string name,
                                                                          double absorption,
                                                                          const AirProperties& air);
};

class MaterialLibrary {
   public:
    [[nodiscard]] MaterialId add(SurfaceMaterial material);
    [[nodiscard]] const SurfaceMaterial& at(MaterialId id) const;
    [[nodiscard]] MaterialId find(std::string_view name) const;
    [[nodiscard]] std::size_t size() const noexcept { return materials_.size(); }

   private:
    std::vector<SurfaceMaterial> materials_;
};

}  // namespace acoustics3d
