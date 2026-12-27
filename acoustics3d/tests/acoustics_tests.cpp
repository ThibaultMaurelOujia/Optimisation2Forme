#include <algorithm>
#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "acoustics3d/analysis.hpp"
#include "acoustics3d/cuda_solver.hpp"
#include "acoustics3d/materials.hpp"
#include "acoustics3d/scene.hpp"
#include "acoustics3d/solver.hpp"
#include "acoustics3d/source.hpp"
#include "acoustics3d/types.hpp"

namespace {

using TestFunction = std::function<void()>;
struct TestCase {
    std::string name;
    TestFunction function;
};

std::vector<TestCase>& tests() {
    static std::vector<TestCase> value;
    return value;
}

struct RegisterTest {
    RegisterTest(std::string name, TestFunction function) {
        tests().push_back({std::move(name), std::move(function)});
    }
};

#define ACOUSTICS_JOIN_IMPL(a, b) a##b
#define ACOUSTICS_JOIN(a, b) ACOUSTICS_JOIN_IMPL(a, b)
#define ACOUSTICS_TEST(name)                                                                     \
    void ACOUSTICS_JOIN(test_, __LINE__)();                                                      \
    const RegisterTest ACOUSTICS_JOIN(registration_, __LINE__){name,                             \
                                                               ACOUSTICS_JOIN(test_, __LINE__)}; \
    void ACOUSTICS_JOIN(test_, __LINE__)()

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + " attendu=" + std::to_string(expected) +
                                 " obtenu=" + std::to_string(actual));
    }
}

template <typename Function>
void require_throws(Function&& function, const std::string& message) {
    try {
        function();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

struct RigidScene {
    acoustics3d::MaterialLibrary materials;
    acoustics3d::MaterialId rigid{0U};
    acoustics3d::StructuredScene scene;

    explicit RigidScene(acoustics3d::Grid3d grid)
        : rigid(materials.add(acoustics3d::SurfaceMaterial::rigid())), scene(grid, rigid) {}
};

ACOUSTICS_TEST("la grille respecte exactement les dimensions demandées") {
    const auto grid = acoustics3d::Grid3d::from_extent({4.0, 3.0, 2.5}, 0.02);
    require(grid.nx == 200U && grid.ny == 150U && grid.nz == 125U, "comptes de voxels inattendus");
    require_near(grid.extent().x, 4.0, 1.0e-14, "longueur altérée");
    require(grid.cell_count() == 3'750'000U, "nombre de voxels inattendu");
}

ACOUSTICS_TEST("la conversion absorption impedance retrouve le coefficient normal") {
    const acoustics3d::AirProperties air;
    const auto material =
        acoustics3d::SurfaceMaterial::from_normal_incidence_absorption("test", 0.4, air);
    const double reflection = (material.specific_impedance - air.characteristic_impedance()) /
                              (material.specific_impedance + air.characteristic_impedance());
    require_near(1.0 - reflection * reflection, 0.4, 1.0e-14,
                 "coefficient d'absorption non reproduit");
}

ACOUSTICS_TEST("la voxelisation separe interieur et frontiere sans CSR volumique") {
    const auto grid = acoustics3d::Grid3d::from_extent({1.0, 1.0, 1.0}, 0.1);
    RigidScene fixture(grid);
    const auto soft =
        fixture.materials.add(acoustics3d::SurfaceMaterial::from_normal_incidence_absorption(
            "soft", 0.5, acoustics3d::AirProperties{}));
    const std::size_t solid_count =
        fixture.scene.add_solid_box({0.4, 0.4, 0.0}, {0.6, 0.6, 0.5}, soft);
    require(solid_count > 0U, "boîte non voxelisée");
    require_throws([&] { fixture.scene.add_solid_box({0.5, 0.5, 0.2}, {0.7, 0.7, 0.7}, soft); },
                   "un chevauchement de solides a été accepté");
    require_throws([&] { fixture.scene.fill_wall(static_cast<acoustics3d::Wall>(99U), soft); },
                   "un identifiant de mur invalide a été accepté");
    const auto topology = fixture.scene.build_topology(fixture.materials);
    require(topology.active_cell_count + solid_count == grid.cell_count(),
            "partition air/solide incohérente");
    require(!topology.interior_cells.empty() && !topology.boundary_cells.empty(),
            "classification volumique incomplète");
}

ACOUSTICS_TEST("la topologie refuse une cellule interieure mal classee") {
    const auto grid = acoustics3d::Grid3d::from_extent({0.5, 0.5, 0.5}, 0.1);
    RigidScene fixture(grid);
    auto topology = fixture.scene.build_topology(fixture.materials);
    const std::size_t center = grid.cell_index(2U, 2U, 2U);
    const auto center_position =
        std::find(topology.interior_cells.begin(), topology.interior_cells.end(), center);
    require(center_position != topology.interior_cells.end() && !topology.boundary_cells.empty(),
            "topologie de test inattendue");
    std::iter_swap(center_position, topology.boundary_cells.begin());
    require_throws([&] { topology.validate(); },
                   "une classification intérieure dangereuse a été acceptée");
}

ACOUSTICS_TEST("un champ uniforme reste bit a bit uniforme dans une boite rigide") {
    const auto grid = acoustics3d::Grid3d::from_extent({0.8, 0.7, 0.6}, 0.1);
    RigidScene fixture(grid);
    acoustics3d::CpuSolver solver(fixture.scene.build_topology(fixture.materials), {});
    std::vector<double> pressure(grid.cell_count(), 1.25);
    solver.set_initial_pressure(pressure);
    for (std::size_t step = 0U; step < 200U; ++step) {
        solver.advance();
    }
    require(std::all_of(solver.pressure().begin(), solver.pressure().end(),
                        [](double value) { return value == 1.25; }),
            "le champ uniforme a dérivé");
}

ACOUSTICS_TEST("le solveur refuse une fraction CFL superieure a un") {
    const auto grid = acoustics3d::Grid3d::from_extent({0.4, 0.4, 0.4}, 0.1);
    RigidScene fixture(grid);
    require_throws(
        [&] {
            acoustics3d::CpuSolver solver(fixture.scene.build_topology(fixture.materials), {},
                                          {1.0001});
            static_cast<void>(solver);
        },
        "CFL instable accepté");
}

ACOUSTICS_TEST("la frequence du mode axial suit la dispersion discrete") {
    const acoustics3d::Grid3d grid{48U, 8U, 6U, 0.05, 0.05, 0.05};
    RigidScene fixture(grid);
    const acoustics3d::AirProperties air;
    acoustics3d::CpuSolver solver(fixture.scene.build_topology(fixture.materials), air, {0.9});
    std::vector<double> initial(grid.cell_count(), 0.0);
    const double length = grid.extent().x;
    for (acoustics3d::Index k = 0U; k < grid.nz; ++k) {
        for (acoustics3d::Index j = 0U; j < grid.ny; ++j) {
            for (acoustics3d::Index i = 0U; i < grid.nx; ++i) {
                const double x = grid.cell_center(i, j, k).x;
                initial[grid.cell_index(i, j, k)] = std::cos(std::numbers::pi * x / length);
            }
        }
    }
    solver.set_initial_pressure(initial);
    const std::size_t receiver = grid.cell_index(0U, grid.ny / 2U, grid.nz / 2U);
    std::vector<double> zero_source(2'000U, 0.0);
    const auto trace =
        solver.run(zero_source, receiver, std::span<const std::size_t>(&receiver, 1U));
    std::vector<double> crossings;
    for (std::size_t sample = 1U; sample < trace.sample_count(); ++sample) {
        const double previous = trace.sample(sample - 1U, 0U);
        const double current = trace.sample(sample, 0U);
        if (previous <= 0.0 && current > 0.0) {
            const double fraction = -previous / (current - previous);
            crossings.push_back((static_cast<double>(sample - 1U) + fraction) * trace.time_step);
        }
    }
    require(crossings.size() >= 4U, "trop peu de traversées pour mesurer le mode");
    double period = 0.0;
    for (std::size_t crossing = 1U; crossing < crossings.size(); ++crossing) {
        period += crossings[crossing] - crossings[crossing - 1U];
    }
    period /= static_cast<double>(crossings.size() - 1U);
    const double discrete_argument =
        air.sound_speed * trace.time_step / grid.dx *
        std::sin(std::numbers::pi / (2.0 * static_cast<double>(grid.nx)));
    const double expected_frequency =
        std::asin(discrete_argument) / (std::numbers::pi * trace.time_step);
    require_near(1.0 / period, expected_frequency, 2.0e-3 * expected_frequency,
                 "fréquence modale discrète incorrecte");
}

ACOUSTICS_TEST("la frequence modale converge a l'ordre deux") {
    const auto measure_frequency = [](acoustics3d::Index nx) {
        constexpr double length = 1.0;
        const acoustics3d::Grid3d grid{nx, 2U, 2U, length / static_cast<double>(nx), 0.5, 0.5};
        RigidScene fixture(grid);
        const acoustics3d::AirProperties air;
        acoustics3d::CpuSolver solver(fixture.scene.build_topology(fixture.materials), air, {0.9});
        std::vector<double> initial(grid.cell_count(), 0.0);
        for (acoustics3d::Index k = 0U; k < grid.nz; ++k) {
            for (acoustics3d::Index j = 0U; j < grid.ny; ++j) {
                for (acoustics3d::Index i = 0U; i < grid.nx; ++i) {
                    initial[grid.cell_index(i, j, k)] =
                        std::cos(std::numbers::pi * grid.cell_center(i, j, k).x / length);
                }
            }
        }
        solver.set_initial_pressure(initial);
        const std::size_t receiver = grid.cell_index(0U, 0U, 0U);
        const double continuum_frequency = air.sound_speed / (2.0 * length);
        const std::size_t step_count =
            static_cast<std::size_t>(std::ceil(12.0 / (continuum_frequency * solver.time_step())));
        std::vector<double> zero_source(step_count, 0.0);
        const auto trace =
            solver.run(zero_source, receiver, std::span<const std::size_t>(&receiver, 1U));
        std::vector<double> crossings;
        for (std::size_t sample = 1U; sample < trace.sample_count(); ++sample) {
            const double previous = trace.sample(sample - 1U, 0U);
            const double current = trace.sample(sample, 0U);
            if (previous <= 0.0 && current > 0.0) {
                const double fraction = -previous / (current - previous);
                crossings.push_back((static_cast<double>(sample - 1U) + fraction) *
                                    trace.time_step);
            }
        }
        require(crossings.size() >= 8U, "mesure de convergence modale trop courte");
        const double elapsed = crossings.back() - crossings.front();
        return static_cast<double>(crossings.size() - 1U) / elapsed;
    };

    constexpr double exact_frequency = acoustics3d::AirProperties{}.sound_speed / 2.0;
    const double error_16 = std::abs(measure_frequency(16U) - exact_frequency);
    const double error_32 = std::abs(measure_frequency(32U) - exact_frequency);
    const double error_64 = std::abs(measure_frequency(64U) - exact_frequency);
    require(error_16 > error_32 && error_32 > error_64,
            "les erreurs modales ne diminuent pas sous raffinement");
    const double order_coarse = std::log2(error_16 / error_32);
    const double order_fine = std::log2(error_32 / error_64);
    require(order_coarse > 1.8 && order_fine > 1.8, "l'ordre modal observé est inférieur à deux");
}

ACOUSTICS_TEST("une boite rigide conserve l'energie discrete") {
    const acoustics3d::Grid3d grid{32U, 8U, 6U, 0.04, 0.05, 0.06};
    RigidScene fixture(grid);
    acoustics3d::CpuSolver solver(fixture.scene.build_topology(fixture.materials), {}, {0.9});
    std::vector<double> initial(grid.cell_count(), 0.0);
    for (acoustics3d::Index k = 0U; k < grid.nz; ++k) {
        for (acoustics3d::Index j = 0U; j < grid.ny; ++j) {
            for (acoustics3d::Index i = 0U; i < grid.nx; ++i) {
                const acoustics3d::Vec3 position = grid.cell_center(i, j, k);
                initial[grid.cell_index(i, j, k)] =
                    std::cos(std::numbers::pi * position.x / grid.extent().x) +
                    0.3 * std::cos(2.0 * std::numbers::pi * position.y / grid.extent().y);
            }
        }
    }
    solver.set_initial_pressure(initial);
    const double initial_energy = solver.discrete_energy();
    for (std::size_t step = 0U; step < 2'000U; ++step) {
        solver.advance();
    }
    const double relative_drift =
        std::abs(solver.discrete_energy() - initial_energy) / initial_energy;
    require(relative_drift < 5.0e-12, "la boîte rigide ne conserve pas l'énergie discrète");
}

ACOUSTICS_TEST("une frontiere resistive dissipe la reponse modale") {
    const acoustics3d::Grid3d grid{30U, 18U, 12U, 0.05, 0.05, 0.05};
    acoustics3d::MaterialLibrary materials;
    const auto absorbing =
        materials.add(acoustics3d::SurfaceMaterial::from_normal_incidence_absorption(
            "absorbing", 0.35, acoustics3d::AirProperties{}));
    acoustics3d::StructuredScene scene(grid, absorbing);
    acoustics3d::CpuSolver solver(scene.build_topology(materials), {}, {0.9});
    std::vector<double> initial(grid.cell_count(), 0.0);
    for (acoustics3d::Index k = 0U; k < grid.nz; ++k) {
        for (acoustics3d::Index j = 0U; j < grid.ny; ++j) {
            for (acoustics3d::Index i = 0U; i < grid.nx; ++i) {
                initial[grid.cell_index(i, j, k)] =
                    std::cos(std::numbers::pi * grid.cell_center(i, j, k).x / grid.extent().x);
            }
        }
    }
    solver.set_initial_pressure(initial);
    const double initial_energy = solver.discrete_energy();
    for (std::size_t step = 0U; step < 1'500U; ++step) {
        solver.advance();
    }
    require(solver.discrete_energy() < 0.1 * initial_energy,
            "la frontière passive ne dissipe pas l'onde");
}

ACOUSTICS_TEST("Schroeder retrouve le RT60 d'une exponentielle") {
    constexpr double sample_interval = 1.0e-3;
    constexpr double expected_rt60 = 1.6;
    const double decay_rate = 3.0 * std::log(10.0) / expected_rt60;
    std::vector<double> response(5'000U, 0.0);
    for (std::size_t sample = 0U; sample < response.size(); ++sample) {
        response[sample] = std::exp(-decay_rate * static_cast<double>(sample) * sample_interval);
    }
    const auto estimate = acoustics3d::estimate_reverberation_time(response, sample_interval);
    require_near(estimate.reverberation_time_60, expected_rt60, 0.01, "RT60 synthétique incorrect");
    require(estimate.r_squared > 0.9999, "ajustement de Schroeder non linéaire");
}

ACOUSTICS_TEST("le contrat CUDA est explicite ou reproduit l'oracle CPU") {
    if (!acoustics3d::cuda_backend_compiled()) {
        require(acoustics3d::available_cuda_devices().empty(),
                "le stub CUDA annonce un périphérique utilisable");
        return;
    }
    const auto devices = acoustics3d::available_cuda_devices();
    if (devices.empty()) {
        std::cout << "[INFO] backend CUDA compilé, test de parité ignoré faute de GPU\n";
        return;
    }

    const acoustics3d::Grid3d grid{12U, 9U, 7U, 0.04, 0.05, 0.06};
    acoustics3d::MaterialLibrary materials;
    const auto wall = materials.add(acoustics3d::SurfaceMaterial::from_normal_incidence_absorption(
        "cuda-test", 0.25, acoustics3d::AirProperties{}));
    acoustics3d::StructuredScene scene(grid, wall);
    auto topology = scene.build_topology(materials);
    acoustics3d::CpuSolver cpu_solver(topology, {}, {0.8});
    acoustics3d::CudaSolver cuda_solver(std::move(topology), {}, {0.8}, devices.front().device_id);
    std::vector<double> source(160U, 0.0);
    source[0U] = 1.0;
    source[1U] = -0.35;
    const std::size_t source_cell = grid.cell_index(3U, 4U, 3U);
    const std::vector<std::size_t> receivers{grid.cell_index(8U, 4U, 3U),
                                             grid.cell_index(6U, 2U, 5U)};
    const auto cpu_trace = cpu_solver.run(source, source_cell, receivers);
    const auto cuda_trace = cuda_solver.run(source, source_cell, receivers);
    require(cpu_trace.pressure.size() == cuda_trace.pressure.size(),
            "taille de trace CPU/CUDA différente");
    for (std::size_t sample = 0U; sample < cpu_trace.pressure.size(); ++sample) {
        const double scale = std::max(1.0, std::abs(cpu_trace.pressure[sample]));
        require(
            std::abs(cpu_trace.pressure[sample] - cuda_trace.pressure[sample]) <= 2.0e-11 * scale,
            "trace CUDA différente de l'oracle CPU");
    }
    const auto cuda_pressure = cuda_solver.download_pressure();
    require(cuda_pressure.size() == cpu_solver.pressure().size(),
            "taille de champ CPU/CUDA différente");
    for (std::size_t cell = 0U; cell < cuda_pressure.size(); ++cell) {
        const double scale = std::max(1.0, std::abs(cpu_solver.pressure()[cell]));
        require(std::abs(cpu_solver.pressure()[cell] - cuda_pressure[cell]) <= 2.0e-11 * scale,
                "champ CUDA différent de l'oracle CPU");
    }
}

}  // namespace

int main() {
    std::size_t failed = 0U;
    for (const auto& test : tests()) {
        try {
            test.function();
            std::cout << "[OK] " << test.name << '\n';
        } catch (const std::exception& error) {
            ++failed;
            std::cerr << "[ECHEC] " << test.name << " : " << error.what() << '\n';
        }
    }
    if (failed != 0U) {
        std::cerr << failed << " test(s) acoustique(s) en échec\n";
        return 1;
    }
    std::cout << tests().size() << " tests acoustiques passants\n";
    return 0;
}
