#pragma once

#include <vector>

#include "kernels.hpp"

namespace pde::volume::detail {

// Copie hôte de la topologie invariante et des fonctions de base de la section.
// La couche C++20 la prépare une seule fois avant la boucle de calcul CUDA.
struct GeometryInput {
    struct Wall {
        Id node, offset;
        double nx, ny;
    };
    struct Station {
        Id left, right;
        double f;
    };
    std::vector<Station> display;
    struct Extension {
        Id node, a, b;
        double wa, wb;
    };

    Id controls_per_side{};
    std::vector<double> x, y;
    std::vector<Id> upper, lower;
    std::vector<Wall> wall;
    std::vector<double> basis;
    std::vector<double> roughness_matrix;
    std::vector<Extension> extension;
    std::vector<Id> quads, face_a, face_b;
    double min_quality{0.2};
    double max_nonorthogonality_degrees{75.0};
    double max_skewness{2.0};
    double max_expansion{3.0};
};

// Masque de refus, nul si la déformation et toutes ses cellules sont valides.
enum GeometryFailure : int {
    bad_controls = 1,
    bad_order = 2,
    bad_thickness = 4,
    bad_quad = 8,
    bad_distance = 16,
    bad_angle = 32,
    bad_skewness = 64,
    bad_expansion = 128
};

}  // namespace pde::volume::detail
