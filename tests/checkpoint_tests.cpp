#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "pde/io/checkpoint.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/numerics/compressible_solver.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Function>
void require_throws(Function&& function, const std::string& message) {
    bool rejected = false;
    try {
        std::forward<Function>(function)();
    } catch (const Exception&) {
        rejected = true;
    }
    require(rejected, message);
}

pde::BoundaryConditionMap all_farfield_boundaries(const pde::Mesh2d& mesh) {
    pde::BoundaryConditionMap boundaries;
    for (pde::Index face = 0U; face < mesh.face_count(); ++face) {
        if (mesh.face_neighbour[face] == pde::invalid_index) {
            boundaries.set(mesh.face_boundary_tag[face], pde::BoundaryCondition::Farfield);
        }
    }
    return boundaries;
}

pde::Field<pde::compressible_component_count> make_solution(const pde::Mesh2d& mesh,
                                                            const pde::IdealGas& gas) {
    pde::Field<pde::compressible_component_count> solution(mesh.cell_count());
    for (pde::Index cell = 0U; cell < mesh.cell_count(); ++cell) {
        const double x = mesh.cell_x[cell];
        const double y = mesh.cell_y[cell];
        const pde::PrimitiveState primitive{1.1 + 0.03 * x - 0.01 * y, 18.0 + 0.4 * y,
                                            -0.3 + 0.2 * x, 100000.0 + 120.0 * x + 40.0 * y};
        solution.set_value(cell, pde::primitive_to_conservative(primitive, gas));
    }
    return solution;
}

void require_solution_bits_equal(const pde::Field<pde::compressible_component_count>& actual,
                                 const pde::Field<pde::compressible_component_count>& expected,
                                 const std::string& message) {
    require(actual.size() == expected.size(), message + " : tailles différentes");
    for (std::size_t component = 0U; component < pde::compressible_component_count; ++component) {
        for (std::size_t cell = 0U; cell < actual.size(); ++cell) {
            require(std::bit_cast<std::uint64_t>(actual(component, cell)) ==
                        std::bit_cast<std::uint64_t>(expected(component, cell)),
                    message + " : composante " + std::to_string(component) + ", cellule " +
                        std::to_string(cell));
        }
    }
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(input), "impossible de relire le checkpoint de test");
    const auto end = input.tellg();
    require(end > std::streampos{0}, "checkpoint de test vide");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    require(static_cast<bool>(input), "lecture binaire du checkpoint de test incomplète");
    return bytes;
}

void write_bytes(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(output), "impossible de créer le checkpoint altéré de test");
    output.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    require(static_cast<bool>(output), "écriture du checkpoint altéré de test incomplète");
}

void require_no_unique_temporary(const std::filesystem::path& target) {
    const std::string prefix = target.filename().string() + ".partial.";
    for (const auto& entry : std::filesystem::directory_iterator(target.parent_path())) {
        require(!entry.path().filename().string().starts_with(prefix),
                "un temporaire unique subsiste : " + entry.path().string());
    }
}

void remove_test_file(const std::filesystem::path& path);

void test_round_trip_and_compatibility(const std::filesystem::path& path) {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(5U, 4U);
    const pde::IdealGas gas{};
    const auto solution = make_solution(mesh, gas);
    constexpr std::string_view configuration =
        "equation=compressible2d\nnumerics=hllc-muscl-p2-ssprk2-v1\ncfl=0x1.999999999999ap-3\n";

    require(pde::checkpoint_fingerprint_hex(
                pde::checkpoint_configuration_fingerprint(gas, "sha256-reference")) ==
                "106399ea096babe9d402bff1ca376c9abd0e4ad9dd5dfd03f9dacf5942a6905a",
            "l'implémentation SHA-256 ne correspond pas au vecteur indépendant");

    pde::write_compressible_checkpoint_atomic(path, mesh, solution, gas, 37U, 1.25e-3,
                                              configuration);
    const auto checkpoint = pde::read_compressible_checkpoint(path);
    require(checkpoint.accepted_step_count == 37U, "numéro de pas checkpoint altéré");
    require(std::bit_cast<std::uint64_t>(checkpoint.time) == std::bit_cast<std::uint64_t>(1.25e-3),
            "temps checkpoint altéré");
    require(checkpoint.configuration == configuration, "configuration checkpoint altérée");
    require(checkpoint.mesh_fingerprint == pde::checkpoint_mesh_fingerprint(mesh),
            "empreinte de maillage checkpoint incorrecte");
    require(checkpoint.configuration_fingerprint ==
                pde::checkpoint_configuration_fingerprint(gas, configuration),
            "empreinte de configuration checkpoint incorrecte");
    require_solution_bits_equal(checkpoint.solution, solution,
                                "le round-trip checkpoint n'est pas exact");
    pde::validate_compressible_checkpoint_compatibility(checkpoint, mesh, gas, configuration);

    pde::Mesh2d changed_mesh = mesh;
    changed_mesh.node_x[0] += 1.0e-6;
    require_throws<std::invalid_argument>(
        [&] {
            pde::validate_compressible_checkpoint_compatibility(checkpoint, changed_mesh, gas,
                                                                configuration);
        },
        "un maillage différent a été accepté pour un restart strict");
    require_throws<std::invalid_argument>(
        [&] {
            pde::validate_compressible_checkpoint_compatibility(
                checkpoint, mesh, gas, "equation=compressible2d\ncfl=0.3\n");
        },
        "une configuration différente a été acceptée pour un restart strict");

    const pde::IdealGas changed_gas{1.3, gas.gas_constant};
    require_throws<std::invalid_argument>(
        [&] {
            pde::validate_compressible_checkpoint_compatibility(checkpoint, mesh, changed_gas,
                                                                configuration);
        },
        "un gaz différent a été accepté pour un restart strict");

    constexpr std::string_view replacement_configuration =
        "equation=compressible2d\nnumerics=hllc-muscl-p2-ssprk2-v1\ncfl=0.25\n";
    pde::write_compressible_checkpoint_atomic(path, mesh, solution, gas, 38U, 1.5e-3,
                                              replacement_configuration);
    const auto replacement = pde::read_compressible_checkpoint(path);
    require(replacement.accepted_step_count == 38U &&
                replacement.configuration == replacement_configuration,
            "le remplacement atomique n'a pas installé le nouveau checkpoint");
}

void test_rejects_invalid_and_corrupt_files(const std::filesystem::path& valid_path,
                                            const std::filesystem::path& corrupt_path,
                                            const std::filesystem::path& truncated_path) {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(4U, 4U);
    const pde::IdealGas gas{};
    auto solution = make_solution(mesh, gas);
    constexpr std::string_view configuration = "equation=compressible2d\nrevision=1\n";
    pde::write_compressible_checkpoint_atomic(valid_path, mesh, solution, gas, 4U, 2.0e-4,
                                              configuration);

    auto corrupt = read_bytes(valid_path);
    corrupt.back() ^= 0x01U;
    write_bytes(corrupt_path, corrupt);
    require_throws<std::runtime_error>(
        [&] { static_cast<void>(pde::read_compressible_checkpoint(corrupt_path)); },
        "un checkpoint corrompu a été accepté");

    corrupt.resize(corrupt.size() / 2U);
    write_bytes(truncated_path, corrupt);
    require_throws<std::runtime_error>(
        [&] { static_cast<void>(pde::read_compressible_checkpoint(truncated_path)); },
        "un checkpoint tronqué a été accepté");

    solution.set_value(0U, {-1.0, 0.0, 0.0, 1.0});
    require_throws<std::invalid_argument>(
        [&] {
            pde::write_compressible_checkpoint_atomic(valid_path, mesh, solution, gas, 4U, 2.0e-4,
                                                      configuration);
        },
        "un état conservatif non physique a été écrit");
    solution.set_value(0U, {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 1.0});
    require_throws<std::invalid_argument>(
        [&] {
            pde::write_compressible_checkpoint_atomic(valid_path, mesh, solution, gas, 4U, 2.0e-4,
                                                      configuration);
        },
        "un état conservatif non fini a été écrit");
    const auto preserved = pde::read_compressible_checkpoint(valid_path);
    require(preserved.accepted_step_count == 4U,
            "un échec d'écriture a remplacé le dernier checkpoint valide");
    require_no_unique_temporary(valid_path);
}

void test_exclusive_temporary_and_exact_cleanup(const std::filesystem::path& target_path,
                                                const std::filesystem::path& blocked_target) {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(3U, 3U);
    const pde::IdealGas gas{};
    const auto solution = make_solution(mesh, gas);
    constexpr std::string_view configuration = "equation=compressible2d\nrevision=atomic-v2\n";

    std::filesystem::path hostile_partial = target_path;
    hostile_partial += ".partial";
    const std::vector<std::uint8_t> sentinel{'n', 'e', '-', 'p', 'a', 's', '-',
                                             't', 'o', 'u', 'c', 'h', 'e', 'r'};
    write_bytes(hostile_partial, sentinel);
    pde::write_compressible_checkpoint_atomic(target_path, mesh, solution, gas, 8U, 4.0e-4,
                                              configuration);
    require(read_bytes(hostile_partial) == sentinel,
            "un ancien .partial préexistant a été tronqué ou supprimé");
    require(pde::read_compressible_checkpoint(target_path).accepted_step_count == 8U,
            "le checkpoint n'a pas été installé en présence du .partial hostile");
    require_no_unique_temporary(target_path);

    std::filesystem::create_directory(blocked_target);
    require_throws<std::runtime_error>(
        [&] {
            pde::write_compressible_checkpoint_atomic(blocked_target, mesh, solution, gas, 9U,
                                                      5.0e-4, configuration);
        },
        "l'installation sur un répertoire cible aurait dû échouer");
    require_no_unique_temporary(blocked_target);

    remove_test_file(hostile_partial);
    remove_test_file(blocked_target);
}

void test_two_concurrent_writers(const std::filesystem::path& target_path) {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(18U, 16U);
    const pde::IdealGas gas{};
    const auto solution_a = make_solution(mesh, gas);
    auto solution_b = solution_a;
    solution_b.set_value(0U, pde::primitive_to_conservative({1.23, 21.0, -0.7, 100750.0}, gas));
    constexpr std::string_view configuration_a =
        "equation=compressible2d\nwriter=A\nreference_length=0.8\n";
    constexpr std::string_view configuration_b =
        "equation=compressible2d\nwriter=B\nreference_length=1.7\n";

    std::atomic<unsigned int> ready{0U};
    std::atomic<bool> start{false};
    std::array<std::exception_ptr, 2U> errors{};
    const auto wait_for_common_start = [&] {
        ready.fetch_add(1U, std::memory_order_release);
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    };
    std::thread writer_a([&] {
        wait_for_common_start();
        try {
            pde::write_compressible_checkpoint_atomic(target_path, mesh, solution_a, gas, 101U,
                                                      1.01e-3, configuration_a);
        } catch (...) {
            errors[0] = std::current_exception();
        }
    });
    std::thread writer_b([&] {
        wait_for_common_start();
        try {
            pde::write_compressible_checkpoint_atomic(target_path, mesh, solution_b, gas, 202U,
                                                      2.02e-3, configuration_b);
        } catch (...) {
            errors[1] = std::current_exception();
        }
    });
    while (ready.load(std::memory_order_acquire) != 2U) {
        std::this_thread::yield();
    }
    start.store(true, std::memory_order_release);
    writer_a.join();
    writer_b.join();
    require(errors[0] == nullptr && errors[1] == nullptr,
            "au moins un écrivain concurrent a échoué");

    const auto checkpoint = pde::read_compressible_checkpoint(target_path);
    if (checkpoint.accepted_step_count == 101U) {
        require(checkpoint.configuration == configuration_a,
                "le checkpoint final mélange le pas A et la configuration B");
        require_solution_bits_equal(checkpoint.solution, solution_a,
                                    "le checkpoint final A contient un champ hybride");
    } else if (checkpoint.accepted_step_count == 202U) {
        require(checkpoint.configuration == configuration_b,
                "le checkpoint final mélange le pas B et la configuration A");
        require_solution_bits_equal(checkpoint.solution, solution_b,
                                    "le checkpoint final B contient un champ hybride");
    } else {
        throw std::runtime_error("le checkpoint concurrent final ne correspond à aucun écrivain");
    }
    require_no_unique_temporary(target_path);
}

void test_monotone_checkpoint_record(const std::filesystem::path& record_path,
                                     const std::filesystem::path& concurrent_record_path) {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(8U, 6U);
    const pde::IdealGas gas{};
    const auto solution = make_solution(mesh, gas);
    constexpr std::string_view configuration = "equation=compressible2d\nrevision=record-v1\n";

    require(pde::write_compressible_checkpoint_record_atomic(record_path, mesh, solution, gas, 20U,
                                                             2.0e-3, configuration),
            "le premier checkpoint record n'a pas été installé");
    const auto initial_record_bytes = read_bytes(record_path);
    require(!pde::write_compressible_checkpoint_record_atomic(record_path, mesh, solution, gas,
                                                              999U, 1.0e-3, configuration),
            "un temps antérieur a remplacé le checkpoint record");
    require(read_bytes(record_path) == initial_record_bytes,
            "le checkpoint record a changé pour un temps antérieur");

    require(pde::write_compressible_checkpoint_record_atomic(record_path, mesh, solution, gas, 21U,
                                                             2.0e-3, configuration),
            "un pas supérieur au même temps n'a pas avancé le record");
    require(pde::write_compressible_checkpoint_record_atomic(record_path, mesh, solution, gas, 22U,
                                                             3.0e-3, configuration),
            "un temps supérieur n'a pas avancé le record");
    const auto advanced_record = pde::read_compressible_checkpoint(record_path);
    require(advanced_record.accepted_step_count == 22U && advanced_record.time == 3.0e-3,
            "le checkpoint record ne contient pas l'état le plus avancé");

    require_throws<std::invalid_argument>(
        [&] {
            static_cast<void>(pde::write_compressible_checkpoint_record_atomic(
                record_path, mesh, solution, gas, 23U, 4.0e-3,
                "equation=compressible2d\nrevision=incompatible\n"));
        },
        "un record incompatible a été remplacé");
    require(pde::read_compressible_checkpoint(record_path).accepted_step_count == 22U,
            "le rejet d'un record incompatible n'a pas préservé la cible");

    auto corrupt_record_bytes = read_bytes(record_path);
    corrupt_record_bytes.back() ^= 0x01U;
    write_bytes(record_path, corrupt_record_bytes);
    require_throws<std::runtime_error>(
        [&] {
            static_cast<void>(pde::write_compressible_checkpoint_record_atomic(
                record_path, mesh, solution, gas, 24U, 5.0e-3, configuration));
        },
        "un checkpoint record corrompu a été écrasé silencieusement");
    require(read_bytes(record_path) == corrupt_record_bytes,
            "le checkpoint record corrompu n'a pas été préservé pour diagnostic");

    std::array<std::exception_ptr, 2U> errors{};
    std::thread earlier_writer([&] {
        try {
            static_cast<void>(pde::write_compressible_checkpoint_record_atomic(
                concurrent_record_path, mesh, solution, gas, 100U, 1.0e-2, configuration));
        } catch (...) {
            errors[0] = std::current_exception();
        }
    });
    std::thread later_writer([&] {
        try {
            static_cast<void>(pde::write_compressible_checkpoint_record_atomic(
                concurrent_record_path, mesh, solution, gas, 200U, 2.0e-2, configuration));
        } catch (...) {
            errors[1] = std::current_exception();
        }
    });
    earlier_writer.join();
    later_writer.join();
    require(errors[0] == nullptr && errors[1] == nullptr,
            "au moins un écrivain du record monotone a échoué");
    const auto concurrent_record = pde::read_compressible_checkpoint(concurrent_record_path);
    require(concurrent_record.accepted_step_count == 200U && concurrent_record.time == 2.0e-2,
            "deux écrivains concurrents ont fait régresser le checkpoint record");
}

void test_continuous_restart(const std::filesystem::path& path) {
    const pde::Mesh2d mesh = pde::make_unit_square_triangular_mesh(6U, 5U);
    const pde::IdealGas gas{};
    const pde::PrimitiveState initial_reference{1.15, 16.0, -0.2, 100500.0};
    constexpr double final_time = 5.0e-4;
    constexpr double cfl = 0.2;
    constexpr std::string_view configuration =
        "equation=compressible2d\nnumerics=hllc-muscl-p2-ssprk2-v1\ncfl=0.2\nschedule=test-v1\n";
    const auto schedule = [initial_reference](double time) {
        auto state = initial_reference;
        state.velocity_x += 400.0 * time;
        state.velocity_y -= 100.0 * time;
        return state;
    };

    pde::CompressibleFiniteVolumeOperator full_operator(
        mesh, gas, {0.0, 0.72}, all_farfield_boundaries(mesh), initial_reference);
    pde::CompressibleSolver full_solver(mesh, std::move(full_operator), gas);
    full_solver.initialize([&](pde::Vec2 point) {
        auto state = initial_reference;
        const double radius_squared =
            (point.x - 0.37) * (point.x - 0.37) + (point.y - 0.52) * (point.y - 0.52);
        state.density *= 1.0 + 0.004 * std::exp(-radius_squared / 0.02);
        return state;
    });

    bool checkpoint_written = false;
    const auto full_statistics = full_solver.run(
        {cfl, final_time, 100U},
        [&](std::uint64_t step, double time,
            const pde::Field<pde::compressible_component_count>& solution) {
            if (step == 2U) {
                pde::write_compressible_checkpoint_atomic(path, mesh, solution, gas, step, time,
                                                          configuration);
                checkpoint_written = true;
            }
        },
        schedule);
    require(checkpoint_written, "le cas de continuité n'a pas atteint le pas de checkpoint");
    require(full_statistics.final_step_count > 2U,
            "le calcul continu ne dépasse pas le checkpoint intermédiaire");

    const auto checkpoint = pde::read_compressible_checkpoint(path);
    pde::validate_compressible_checkpoint_compatibility(checkpoint, mesh, gas, configuration);
    pde::CompressibleFiniteVolumeOperator restarted_operator(
        checkpoint.mesh, gas, {0.0, 0.72}, all_farfield_boundaries(checkpoint.mesh),
        initial_reference);
    pde::CompressibleSolver restarted_solver(checkpoint.mesh, std::move(restarted_operator), gas);
    restarted_solver.restore(checkpoint.solution,
                             {checkpoint.accepted_step_count, checkpoint.time});
    const auto restarted_statistics = restarted_solver.run({cfl, final_time, 100U}, {}, schedule);

    require(restarted_statistics.initial_step_count == checkpoint.accepted_step_count,
            "le restart a perdu le numéro de pas initial");
    require(std::bit_cast<std::uint64_t>(restarted_statistics.initial_time) ==
                std::bit_cast<std::uint64_t>(checkpoint.time),
            "le restart a perdu le temps initial");
    require(restarted_statistics.final_step_count == full_statistics.final_step_count,
            "le restart n'atteint pas le même numéro de pas final");
    require(std::bit_cast<std::uint64_t>(restarted_statistics.final_time) ==
                std::bit_cast<std::uint64_t>(full_statistics.final_time),
            "le restart n'atteint pas exactement le même temps final");
    require_solution_bits_equal(restarted_solver.solution(), full_solver.solution(),
                                "la reprise continue diverge du calcul non interrompu");
}

void remove_test_file(const std::filesystem::path& path) {
    std::error_code error;
    std::filesystem::remove(path, error);
    if (error) {
        throw std::runtime_error("nettoyage du fichier de test impossible : " + error.message());
    }
}

}  // namespace

int main() {
    const auto directory = std::filesystem::temp_directory_path();
    const auto round_trip_path = directory / "pde-checkpoint-round-trip.pdechk";
    const auto invalid_path = directory / "pde-checkpoint-invalid-state.pdechk";
    const auto corrupt_path = directory / "pde-checkpoint-corrupt.pdechk";
    const auto truncated_path = directory / "pde-checkpoint-truncated.pdechk";
    const auto continuous_path = directory / "pde-checkpoint-continuous.pdechk";
    const auto exclusive_path = directory / "pde-checkpoint-exclusive.pdechk";
    const auto blocked_target = directory / "pde-checkpoint-blocked-target";
    const auto concurrent_path = directory / "pde-checkpoint-concurrent.pdechk";
    const auto record_path = directory / "pde-checkpoint-record.pdechk";
    const auto concurrent_record_path = directory / "pde-checkpoint-record-concurrent.pdechk";
    try {
        for (const auto& path : {round_trip_path, invalid_path, corrupt_path, truncated_path,
                                 continuous_path, exclusive_path, blocked_target, concurrent_path,
                                 record_path, concurrent_record_path}) {
            std::error_code error;
            std::filesystem::remove(path, error);
            std::filesystem::path lock_path = path;
            lock_path += ".record.lock";
            std::filesystem::remove(lock_path, error);
        }
        test_round_trip_and_compatibility(round_trip_path);
        std::cout << "[OK] Round-trip exact, empreintes et remplacement atomique\n";
        test_rejects_invalid_and_corrupt_files(invalid_path, corrupt_path, truncated_path);
        std::cout << "[OK] Rejet des états, fichiers corrompus et tronqués\n";
        test_exclusive_temporary_and_exact_cleanup(exclusive_path, blocked_target);
        std::cout << "[OK] Temporaire exclusif, .partial hostile préservé et nettoyage exact\n";
        test_two_concurrent_writers(concurrent_path);
        std::cout << "[OK] Deux écritures concurrentes produisent un checkpoint entier\n";
        test_monotone_checkpoint_record(record_path, concurrent_record_path);
        std::cout << "[OK] Checkpoint record monotone, compatible et concurrent\n";
        test_continuous_restart(continuous_path);
        std::cout << "[OK] Continuité bit-à-bit après un pas accepté\n";
        for (const auto& path : {round_trip_path, invalid_path, corrupt_path, truncated_path,
                                 continuous_path, exclusive_path, blocked_target, concurrent_path,
                                 record_path, concurrent_record_path}) {
            remove_test_file(path);
            std::filesystem::path lock_path = path;
            lock_path += ".record.lock";
            remove_test_file(lock_path);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[ECHEC] " << error.what() << '\n';
        return 1;
    }
}
