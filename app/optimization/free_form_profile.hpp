#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "pde/mesh/mesh.hpp"

namespace pde::app {

class FreeFormInfeasible : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// Profil de référence à corde horizontale, bord de fuite fini. Les N premières
// coordonnées pilotent l'extrados, les N suivantes l'intrados, du nez vers la
// fuite. 0,5 est neutre ; les déplacements positifs vont du solide vers le fluide.
class FreeFormProfile {
   public:
    FreeFormProfile(Mesh2d reference, std::size_t controls_per_side, double max_displacement);

    [[nodiscard]] Mesh2d deform(std::span<const double> normalized) const;

   private:
    struct WallMotion {
        Index node;
        std::size_t offset;
        Vec2 normal;
    };

    struct Extension {
        Index node;
        Index left;
        Index right;
        double weight_left;
        double weight_right;
    };

    Mesh2d reference_;
    std::size_t count_;
    std::vector<BoundaryEdge> boundaries_;
    std::vector<Index> upper_;
    std::vector<Index> lower_;
    std::vector<WallMotion> wall_;
    std::vector<double> basis_;
    std::vector<Extension> extension_;
};

}  // namespace pde::app
