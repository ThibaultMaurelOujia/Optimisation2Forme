#include <cmath>
#include <iostream>
#include <stdexcept>

#include "pde/core/parallel.hpp"
#include "pde/volume/flow.hpp"

namespace {
using namespace pde::volume;
void require(bool ok) {
    if (!ok) throw std::runtime_error("invariant CFD volumique violé");
}
bool near(double a, double b) { return std::abs(a - b) <= 1.e-11 * (1 + std::abs(a)); }
void exercise(pde::Index layers) {
    const auto mesh = pde::extrude_mesh(pde::make_unit_square_triangular_mesh(4, 4), layers, 0.8);
    Settings cfg;
    cfg.gas.mu = 1.8e-5;
    cfg.reference = {1.2, 0.0, 0.0, 0.0, 101325.0};
    Boundaries walls;
    for (auto& [tag, name] : mesh.boundary_names) {
        (void)name;
        walls[tag] = Boundary::Symmetry;
    }
    std::vector<State> s(mesh.cell_count(), conservative(cfg.reference, cfg.gas));
    const auto uniform = solve_cpu(mesh, walls, cfg, s, 3);
    for (const auto a : uniform.cells) {
        require(near(a.rho, s[0].rho) && near(a.energy, s[0].energy));
        require(near(a.mx, 0) && near(a.my, 0) && near(a.mz, 0));
    }
    s[0].energy *= 1.001;
    const auto out = solve_cpu(mesh, walls, cfg, s, 4);
    double mass = 0, e = 0, w = 0;
    for (pde::Index i = 0; i < s.size(); ++i) {
        const auto a = out.cells[i];
        require(valid(primitive(a, cfg.gas)));
        mass += (a.rho - s[i].rho) * mesh.cell_volume[i];
        e += (a.energy - s[i].energy) * mesh.cell_volume[i];
        w += std::abs(a.mz);
    }
    require(std::abs(mass) < 1e-12 && std::abs(e) < 1e-9);
    require(layers == 1 ? near(w, 0) : w > 1e-9);
    auto broken = walls;
    broken.erase(pde::z_min_tag);
    try {
        (void)solve_cpu(mesh, broken, cfg, s, 1);
        require(false);
    } catch (const std::invalid_argument&) {
    }
    s[0].energy = -1;
    try {
        (void)solve_cpu(mesh, walls, cfg, s, 1);
        require(false);
    } catch (const std::invalid_argument&) {
    }
}
}  // namespace
int main() {
    try {
        pde::configure_parallel_execution(1);
        exercise(1);
        exercise(3);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
