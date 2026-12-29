#pragma once

#include <functional>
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
    // Zéro conserve le limiteur strict du solveur instationnaire. Une longueur
    // de référence positive active la régularisation pour les sections planes.
    double stationary_length{0.0};
};

struct Solution {
    std::vector<State> cells;
    double time{};
    double seconds{};        // Marche en temps seulement.
    double total_seconds{};  // Préparation, transferts éventuels et récupération compris.
};

// Appel synchrone après chaque multiple de sample_every et au dernier pas,
// après les deux étages SSP-RK2. La vue est valable le temps de l'appel.
// Renvoyer true termine le calcul sur l'état observé. Aucune mesure au pas 0.
using SampleObserver = std::function<bool(Index step, double time, std::span<const State> cells)>;

// L'initialisation est entièrement explicite, y compris les variations en z.
// Un observateur demande une période positive. Son coût entre dans seconds.
[[nodiscard]] Solution solve_cpu(const Mesh3d&, const Boundaries&, const Settings&,
                                 std::span<const State> initial, Index steps,
                                 Index sample_every = 0, const SampleObserver& observe = {});

#if PDE_HAS_CUDA
[[nodiscard]] Solution solve_cuda(const Mesh3d&, const Boundaries&, const Settings&,
                                  std::span<const State> initial, Index steps,
                                  Index sample_every = 0, const SampleObserver& observe = {});
#endif

// Force du fluide sur les parois solides (hors plans de symétrie).
[[nodiscard]] Vec wall_force(const Mesh3d&, const Boundaries&, const Settings&,
                             std::span<const State> cells);

}  // namespace pde::volume
