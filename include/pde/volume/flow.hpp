#pragma once

#include <span>
#include <unordered_map>
#include <vector>

#include "pde/mesh/extrusion.hpp"
#include "pde/volume/flux.hpp"

namespace pde::volume {

using Boundaries = std::unordered_map<std::int32_t, Boundary>;

// Les plans normaux à z sont des symétries. Pour les faces latérales sans nom,
// fournir explicitement la table des conditions à solve_cpu.
[[nodiscard]] Boundaries named_boundaries(const Mesh3d& mesh);

struct Settings {
    Gas gas{};
    Primitive reference{1.225, 100.0, 0.0, 0.0, 101325.0};
    double cfl{0.45};
    bool reconstruct{true};
};

struct Solution {
    std::vector<State> cells;
    double time{};
    double seconds{};        // Marche en temps seulement.
    double total_seconds{};  // Préparation, transferts éventuels et récupération compris.
};

// L'initialisation est entièrement explicite, y compris les variations en z.
[[nodiscard]] Solution solve_cpu(const Mesh3d&, const Boundaries&, const Settings&,
                                 std::span<const State> initial, Index steps);

#if PDE_HAS_CUDA
[[nodiscard]] Solution solve_cuda(const Mesh3d&, const Boundaries&, const Settings&,
                                  std::span<const State> initial, Index steps);
#endif

// Force du fluide sur les parois solides (hors plans de symétrie).
[[nodiscard]] Vec wall_force(const Mesh3d&, const Boundaries&, const Settings&,
                             std::span<const State> cells);

}  // namespace pde::volume
