#pragma once
#include "resident_geometry.hpp"

namespace pde::volume::resident {
// Cas de référence libre, section monocouche de corde unité à incidence nulle.
struct Options {
    unsigned max_steps = 160000, iterations = 20, sample_every = 100;
    double tolerance = 1.e-6, smoothing_lambda = 0.;
    bool smooth_directions = false;
};
struct Sample {
    double residual, cl, cd, objective;
    int bad;
};
struct Record {
    unsigned evaluation{}, step{};
    int iteration = -1, geometry_error = 0;
    Sample sample{};
    double objective{}, roughness{}, penalty{};
    double cfd_seconds{}, assembly_seconds{}, linear_seconds{}, shape_seconds{}, elapsed{};
    double relative_residual{}, direction_error{}, state_step{}, projected_gradient{};
    unsigned shapes{}, calls{};
    bool accepted = false, converged = false;
};
struct Sink {
    void* context;
    void (*snapshot)(void*, const State*, unsigned);
    void (*shape)(void*, unsigned, const double*, const double*, unsigned);
    void (*progress)(void*, unsigned, unsigned, const Sample&);
    void (*record)(void*, const Record&, const double*);
};
// Le champ CFD reste sur GPU, sauf export initial facultatif de validation.
const char* optimize(detail::Grid host, detail::Parameters params,
                     const detail::GeometryInput& input, const Options& options, Sink sink);
}  // namespace pde::volume::resident
