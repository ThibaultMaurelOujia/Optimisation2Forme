#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "pde/core/parallel.hpp"
#include "pde/volume/flow.hpp"

namespace {
using namespace pde;
using namespace pde::volume;

void close(double a, double b) {
    if (!(std::abs(a - b) <= 1.e-9 * std::max({1.0, std::abs(a), std::abs(b)})))
        throw std::runtime_error("désaccord entre CPU et CUDA");
}
void compare(Index layers, bool reconstructed, double stationary_length = 0.0) {
    // Nombre de cellules non multiple de la taille du bloc CUDA.
    const auto mesh = extrude_mesh(make_unit_square_triangular_mesh(13, 9), layers, 0.4);
    const Boundaries bc{{1, Boundary::Farfield},         {2, Boundary::Extrapolation},
                        {3, Boundary::NoSlipWall},       {4, Boundary::Symmetry},
                        {z_min_tag, Boundary::Symmetry}, {z_max_tag, Boundary::Symmetry}};
    Settings params;
    params.reconstruct = reconstructed;
    params.stationary_length = stationary_length;
    params.gas.mu = 1.8e-5;
    std::vector<State> initial;
    for (Index i = 0; i < mesh.cell_count(); ++i) {
        auto q = params.reference;
        q.p += 100.0 * std::sin(mesh.cell_x[i] * 3 + mesh.cell_z[i]);
        q.v = mesh.cell_y[i] * 2.0;
        initial.push_back(conservative(q, params.gas));
    }
    const auto cpu = solve_cpu(mesh, bc, params, initial, 5);
    const auto gpu = solve_cuda(mesh, bc, params, initial, 5);
    close(cpu.time, gpu.time);
    for (Index i = 0; i < mesh.cell_count(); ++i) {
        const auto a = cpu.cells.at(i), b = gpu.cells.at(i);
        close(a.rho, b.rho);
        close(a.mx, b.mx);
        close(a.my, b.my);
        close(a.mz, b.mz);
        close(a.energy, b.energy);
        if (layers == 1) close(b.mz, 0);
    }
    const auto a = wall_force(mesh, bc, params, cpu.cells),
               b = wall_force(mesh, bc, params, gpu.cells);
    close(a.x, b.x);
    close(a.y, b.y);
    close(a.z, b.z);
}
}  // namespace
int main() {
    try {
        pde::configure_parallel_execution(1);
        compare(1, true);
        compare(1, true, 1.0);
        compare(3, true);
        compare(2, false);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
