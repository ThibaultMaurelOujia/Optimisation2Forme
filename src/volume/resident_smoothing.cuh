#pragma once

#include <cuda_runtime.h>

// Q est la matrice de la semi-norme H² sur les ordonnées déplacées.
// Ne jamais inclure ce coût dans les différences finies de la CFD.
namespace pde::volume::resident::smoothing {
struct Cost {
    double total, roughness, penalty;
};

// Au plus 200 coefficients. Une ligne par fil et somme dans un ordre fixe.
static __global__ void evaluate(const double* aerodynamic, const double* design,
                                const double* matrix, unsigned count, double weight,
                                double* gradient, Cost* cost) {
    __shared__ double partial[256];
    const unsigned i = threadIdx.x;
    double row = 0.;
    if (i < count) {
        for (unsigned j = 0; j < count; ++j) row += matrix[i * count + j] * (design[j] - .5);
        gradient[i] = 2. * weight * row;
        partial[i] = (design[i] - .5) * row;
    }
    __syncthreads();
    if (i == 0) {
        double roughness = 0.;
        for (unsigned j = 0; j < count; ++j) roughness += partial[j];
        const double penalty = weight * roughness;
        *cost = {*aerodynamic + penalty, roughness, penalty};
    }
}

static __global__ void add_gradient(double* gradient, const double* extra, unsigned count) {
    const unsigned i = threadIdx.x;
    if (i < count) gradient[i] += extra[i];
}
}  // namespace pde::volume::resident::smoothing
