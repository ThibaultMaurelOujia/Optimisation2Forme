#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

#include "pde/core/parallel.hpp"
#include "pde/volume/flow.hpp"

namespace {
using namespace pde;
using namespace pde::volume;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void same_sample(const Solution& expected, double time, std::span<const State> cells) {
    // Même matériel et même intégrateur. L'observation ne doit modifier aucun calcul.
    check(time == expected.time, "temps de l'échantillon incorrect");
    check(cells.size() == expected.cells.size(), "nombre de cellules observées incorrect");
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const auto& a = cells[i];
        const auto& b = expected.cells[i];
        check(
            a.rho == b.rho && a.mx == b.mx && a.my == b.my && a.mz == b.mz && a.energy == b.energy,
            "état observé différent de la marche sans observation");
    }
}

void exercise(decltype(solve_cpu)& solve) {
    const auto mesh = extrude_mesh(make_unit_square_triangular_mesh(3, 2));
    const Boundaries bc{{1, Boundary::Farfield},         {2, Boundary::Extrapolation},
                        {3, Boundary::NoSlipWall},       {4, Boundary::Symmetry},
                        {z_min_tag, Boundary::Symmetry}, {z_max_tag, Boundary::Symmetry}};
    Settings cfg;
    cfg.gas.mu = 1.8e-5;
    std::vector<State> initial(mesh.cell_count(), conservative(cfg.reference, cfg.gas));
    initial.front().energy *= 1.001;
    const auto march = [&](Index steps, Index every = 0, const SampleObserver& observe = {}) {
        return solve(mesh, bc, cfg, initial, steps, every, observe);
    };
    const auto second = march(2);
    const auto fourth = march(4);
    const auto fifth = march(5);
    check(second.time < fourth.time && fourth.time < fifth.time, "temps non croissant");
    for (const bool stop : {false, true}) {
        std::vector<Index> steps;
        const auto result = march(5, 2, [&](Index step, double time, std::span<const State> cells) {
            steps.push_back(step);
            same_sample(step == 2 ? second : step == 4 ? fourth : fifth, time, cells);
            return stop && step == 4;
        });
        check(steps == (stop ? std::vector<Index>{2, 4} : std::vector<Index>{2, 4, 5}),
              "ordre ou nombre de mesures incorrect");
        same_sample(stop ? fourth : fifth, result.time, result.cells);
    }

    // Dernier pas déjà échantillonné ou budget plus court que la période.
    for (const Index period : {2U, 9U}) {
        Index count = 0;
        const auto result =
            march(2, period, [&](Index step, double time, std::span<const State> cells) {
                check(step == 2 && ++count == 1, "mesure terminale dupliquée ou prématurée");
                same_sample(second, time, cells);
                return false;
            });
        check(count == 1, "mesure terminale manquante");
        same_sample(second, result.time, result.cells);
    }
    try {
        (void)march(1, 0, [](Index, double, std::span<const State>) { return false; });
        throw std::runtime_error("période nulle acceptée");
    } catch (const std::invalid_argument&) {
    }
    struct ObservationError {};
    try {
        (void)march(
            2, 1, [](Index, double, std::span<const State>) -> bool { throw ObservationError{}; });
        throw std::runtime_error("erreur de l'observateur masquée");
    } catch (const ObservationError&) {
    }
}
}  // namespace

int main() {
    try {
        pde::configure_parallel_execution(1);
        exercise(pde::volume::solve_cpu);
#if PDE_HAS_CUDA
        exercise(pde::volume::solve_cuda);
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
