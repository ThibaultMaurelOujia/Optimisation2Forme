#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "acoustics3d/cuda_solver.hpp"
#include "acoustics3d/io.hpp"
#include "acoustics3d/materials.hpp"
#include "acoustics3d/scene.hpp"
#include "acoustics3d/solver.hpp"
#include "acoustics3d/source.hpp"
#include "acoustics3d/types.hpp"

namespace {

using acoustics3d::AcousticTopology;
using acoustics3d::AirProperties;
using acoustics3d::CpuSolver;
using acoustics3d::CudaDeviceInfo;
using acoustics3d::CudaSolver;
using acoustics3d::Grid3d;
using acoustics3d::SimulationTrace;
using acoustics3d::SolverOptions;
using acoustics3d::Vec3;

enum class Backend { Auto, Cpu, Cuda };

struct Configuration {
    // Ce petit domaine rend l'exécution sans argument adaptée à une vérification
    // rapide. Une vraie chambre doit être décrite explicitement sur la ligne de
    // commande.
    Vec3 room{1.2, 1.0, 0.8};
    double spacing{0.02};
    double duration{0.03};
    double center_frequency{1'000.0};
    double source_amplitude{1.0};
    Vec3 source{0.3, 0.5, 0.4};
    std::vector<Vec3> receivers{{0.9, 0.5, 0.4}};
    double wall_absorption{0.15};
    double cfl_fraction{0.90};
    Backend backend{Backend::Auto};
    int cuda_device{0};
    bool cuda_device_was_set{false};
    std::filesystem::path csv_path{"acoustics_trace.csv"};
    std::filesystem::path vtk_path{"acoustics_pressure.vtk"};
    bool write_vtk{true};
};

[[nodiscard]] std::string_view trim(std::string_view text) noexcept {
    constexpr std::string_view whitespace{" \t\r\n"};
    const std::size_t first = text.find_first_not_of(whitespace);
    if (first == std::string_view::npos) {
        return {};
    }
    return text.substr(first, text.find_last_not_of(whitespace) - first + 1U);
}

[[nodiscard]] double parse_double(std::string_view text, std::string_view option_name) {
    text = trim(text);
    double value = 0.0;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const auto [position, error] = std::from_chars(begin, end, value);
    if (text.empty() || error != std::errc{} || position != end || !std::isfinite(value)) {
        throw std::invalid_argument("valeur numérique invalide pour " + std::string(option_name) +
                                    " : " + std::string(text));
    }
    return value;
}

[[nodiscard]] int parse_nonnegative_integer(std::string_view text, std::string_view option_name) {
    text = trim(text);
    int value = 0;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const auto [position, error] = std::from_chars(begin, end, value);
    if (text.empty() || error != std::errc{} || position != end || value < 0) {
        throw std::invalid_argument("entier positif ou nul attendu pour " +
                                    std::string(option_name) + " : " + std::string(text));
    }
    return value;
}

[[nodiscard]] Vec3 parse_vec3(std::string_view text, std::string_view option_name) {
    const std::size_t first_comma = text.find(',');
    const std::size_t second_comma = first_comma == std::string_view::npos
                                         ? std::string_view::npos
                                         : text.find(',', first_comma + 1U);
    if (first_comma == std::string_view::npos || second_comma == std::string_view::npos ||
        text.find(',', second_comma + 1U) != std::string_view::npos) {
        throw std::invalid_argument(std::string(option_name) +
                                    " attend trois valeurs séparées par des virgules");
    }
    return {
        parse_double(text.substr(0U, first_comma), option_name),
        parse_double(text.substr(first_comma + 1U, second_comma - first_comma - 1U), option_name),
        parse_double(text.substr(second_comma + 1U), option_name)};
}

[[nodiscard]] std::string_view require_value(int& argument_index, int argument_count,
                                             char** argument_values, std::string_view option_name) {
    if (argument_index + 1 >= argument_count) {
        throw std::invalid_argument("valeur manquante après " + std::string(option_name));
    }
    ++argument_index;
    return argument_values[argument_index];
}

void print_help(std::ostream& output, std::string_view program_name) {
    output << "Usage : " << program_name << " [options]\n\n"
           << "Simule une impulsion acoustique dans une pièce rectangulaire sur une grille\n"
              "structurée 3D. Les unités sont le mètre, la seconde, le hertz et le pascal.\n\n"
           << "Géométrie et discrétisation :\n"
           << "  --room L,W,H              dimensions de la pièce (défaut 1.2,1.0,0.8)\n"
           << "  --length L                longueur suivant x\n"
           << "  --width W                 largeur suivant y\n"
           << "  --height H                hauteur suivant z\n"
           << "  --spacing H               pas cible uniforme (défaut 0.02)\n"
           << "  --duration T              durée simulée (défaut 0.03)\n"
           << "  --cfl C                   fraction de la limite CFL, ]0,1] (défaut 0.90)\n\n"
           << "Excitation et mesure :\n"
           << "  --frequency F             fréquence centrale de Ricker (défaut 1000)\n"
           << "  --source X,Y,Z            position de la source (défaut 0.3,0.5,0.4)\n"
           << "  --source-amplitude P      incrément maximal de pression (défaut 1)\n"
           << "  --receiver X,Y,Z          microphone ; option répétable\n"
           << "  --wall-absorption A       absorption normale uniforme [0,1] (défaut 0.15)\n\n"
           << "Exécution et sorties :\n"
           << "  --backend auto|cpu|cuda   backend demandé (défaut auto)\n"
           << "  --cuda-device N           identifiant CUDA (défaut 0)\n"
           << "  --csv PATH                trace des microphones (défaut acoustics_trace.csv)\n"
           << "  --vtk PATH                pression finale (défaut acoustics_pressure.vtk)\n"
           << "  --no-vtk                  désactive la sortie VTK finale\n"
           << "  -h, --help                affiche cette aide\n\n"
           << "Exemple de chambre :\n"
           << "  " << program_name
           << " --room 4,3,2.5 --spacing 0.01 --duration 2.0 --frequency 2000 \\\n"
           << "    --source 1,1.5,1.2 --receiver 3,1.5,1.2 --backend auto\n";
}

[[nodiscard]] Backend parse_backend(std::string_view text) {
    if (text == "auto") {
        return Backend::Auto;
    }
    if (text == "cpu") {
        return Backend::Cpu;
    }
    if (text == "cuda") {
        return Backend::Cuda;
    }
    throw std::invalid_argument("--backend doit valoir auto, cpu ou cuda");
}

[[nodiscard]] Configuration parse_arguments(int argument_count, char** argument_values,
                                            bool& help_requested) {
    Configuration configuration;
    bool custom_receiver = false;
    for (int argument_index = 1; argument_index < argument_count; ++argument_index) {
        const std::string_view option = argument_values[argument_index];
        if (option == "-h" || option == "--help") {
            help_requested = true;
            continue;
        }
        if (option == "--room") {
            configuration.room = parse_vec3(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--length") {
            configuration.room.x = parse_double(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--width") {
            configuration.room.y = parse_double(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--height") {
            configuration.room.z = parse_double(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--spacing") {
            configuration.spacing = parse_double(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--duration") {
            configuration.duration = parse_double(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--frequency") {
            configuration.center_frequency = parse_double(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--source-amplitude") {
            configuration.source_amplitude = parse_double(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--source") {
            configuration.source = parse_vec3(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--receiver") {
            if (!custom_receiver) {
                configuration.receivers.clear();
                custom_receiver = true;
            }
            configuration.receivers.push_back(parse_vec3(
                require_value(argument_index, argument_count, argument_values, option), option));
        } else if (option == "--wall-absorption") {
            configuration.wall_absorption = parse_double(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--cfl") {
            configuration.cfl_fraction = parse_double(
                require_value(argument_index, argument_count, argument_values, option), option);
        } else if (option == "--backend") {
            configuration.backend = parse_backend(
                require_value(argument_index, argument_count, argument_values, option));
        } else if (option == "--cuda-device") {
            configuration.cuda_device = parse_nonnegative_integer(
                require_value(argument_index, argument_count, argument_values, option), option);
            configuration.cuda_device_was_set = true;
        } else if (option == "--csv") {
            configuration.csv_path = std::filesystem::path(
                require_value(argument_index, argument_count, argument_values, option));
        } else if (option == "--vtk") {
            configuration.vtk_path = std::filesystem::path(
                require_value(argument_index, argument_count, argument_values, option));
            configuration.write_vtk = true;
        } else if (option == "--no-vtk") {
            configuration.write_vtk = false;
        } else {
            throw std::invalid_argument("option inconnue : " + std::string(option));
        }
    }
    return configuration;
}

void validate_position(Vec3 position, Vec3 extent, std::string_view name) {
    if (!(position.x >= 0.0 && position.x < extent.x && position.y >= 0.0 &&
          position.y < extent.y && position.z >= 0.0 && position.z < extent.z) ||
        !std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z)) {
        throw std::invalid_argument(std::string(name) +
                                    " hors de la pièce (les bornes supérieures sont exclues)");
    }
}

void validate_configuration(const Configuration& configuration) {
    if (!(configuration.room.x > 0.0 && configuration.room.y > 0.0 && configuration.room.z > 0.0)) {
        throw std::invalid_argument("les trois dimensions de la pièce doivent être positives");
    }
    if (!(configuration.spacing > 0.0) || !(configuration.duration > 0.0) ||
        !(configuration.center_frequency > 0.0) || !std::isfinite(configuration.source_amplitude)) {
        throw std::invalid_argument("pas, durée ou paramètres de source invalides");
    }
    if (!(configuration.wall_absorption >= 0.0 && configuration.wall_absorption <= 1.0)) {
        throw std::invalid_argument("--wall-absorption doit appartenir à [0,1]");
    }
    SolverOptions{configuration.cfl_fraction}.validate();
    validate_position(configuration.source, configuration.room, "source");
    if (configuration.receivers.empty()) {
        throw std::invalid_argument("au moins un microphone est requis");
    }
    for (const Vec3 receiver : configuration.receivers) {
        validate_position(receiver, configuration.room, "microphone");
    }
    if (configuration.csv_path.empty() || configuration.csv_path.filename().empty()) {
        throw std::invalid_argument("le chemin CSV est vide");
    }
    if (configuration.write_vtk &&
        (configuration.vtk_path.empty() || configuration.vtk_path.filename().empty())) {
        throw std::invalid_argument("le chemin VTK est vide");
    }
    if (configuration.write_vtk &&
        configuration.csv_path.lexically_normal() == configuration.vtk_path.lexically_normal()) {
        throw std::invalid_argument(
            "les sorties CSV et VTK ne peuvent pas partager le même chemin");
    }
    if (configuration.backend == Backend::Cpu && configuration.cuda_device_was_set) {
        throw std::invalid_argument("--cuda-device est incompatible avec --backend cpu");
    }
}

[[nodiscard]] std::size_t checked_step_count(double duration, double time_step) {
    const double value = std::ceil(duration / time_step);
    if (!(value >= 1.0) ||
        value > static_cast<double>(std::numeric_limits<std::size_t>::max() - 1U)) {
        throw std::overflow_error("nombre de pas de temps acoustiques hors limites");
    }
    return static_cast<std::size_t>(value);
}

[[nodiscard]] std::string format_bytes(long double byte_count) {
    constexpr long double kibibyte = 1'024.0L;
    constexpr long double mebibyte = kibibyte * 1'024.0L;
    constexpr long double gibibyte = mebibyte * 1'024.0L;
    std::ostringstream output;
    output << std::fixed << std::setprecision(2);
    if (byte_count >= gibibyte) {
        output << byte_count / gibibyte << " GiB";
    } else if (byte_count >= mebibyte) {
        output << byte_count / mebibyte << " MiB";
    } else {
        output << byte_count / kibibyte << " KiB";
    }
    return output.str();
}

void print_discretization_report(const Configuration& configuration, const Grid3d& grid,
                                 const AirProperties& air, double time_step,
                                 std::size_t step_count) {
    const Vec3 actual_extent = grid.extent();
    const double wavelength = air.sound_speed / configuration.center_frequency;
    const double largest_spacing = std::max({grid.dx, grid.dy, grid.dz});
    const double points_per_wavelength = wavelength / largest_spacing;
    const long double cell_count = static_cast<long double>(grid.cell_count());
    const long double sample_count = static_cast<long double>(step_count) + 1.0L;
    const long double receiver_count = static_cast<long double>(configuration.receivers.size());
    // Minimum utile : deux champs de pression, masque actif et, au pire, un
    // indice intérieur par cellule. Les données de bord en O(surface), les
    // allocations temporaires et le pilote GPU ne sont pas inclus.
    const long double field_and_topology_bytes =
        cell_count * static_cast<long double>(2U * sizeof(double) + sizeof(std::uint8_t) +
                                              sizeof(acoustics3d::Index));
    const long double trace_bytes = sample_count * receiver_count * sizeof(double);

    std::cout << std::setprecision(9) << "Grille structurée : " << grid.nx << " x " << grid.ny
              << " x " << grid.nz << " = " << grid.cell_count() << " voxels\n"
              << "Domaine effectif  : " << actual_extent.x << " x " << actual_extent.y << " x "
              << actual_extent.z << " m\n"
              << "Pas effectifs     : " << grid.dx << ", " << grid.dy << ", " << grid.dz << " m\n"
              << "CFL / dt          : " << configuration.cfl_fraction << " / " << time_step
              << " s\n"
              << "Pas de temps      : " << step_count << " (durée effective "
              << static_cast<double>(step_count) * time_step << " s)\n"
              << "Résolution à " << configuration.center_frequency
              << " Hz : " << points_per_wavelength << " points/longueur d'onde\n"
              << "Mémoire minimale  : " << format_bytes(field_and_topology_bytes + trace_bytes)
              << " (champs, topologie et microphones ; hors sorties)\n";
    if (points_per_wavelength < 10.0) {
        std::cerr << "Avertissement : moins de 10 points par longueur d'onde à la fréquence "
                     "centrale ; la dispersion numérique peut être importante.\n";
    }
    if (configuration.duration < 1.0) {
        std::cout << "Note : cette durée est adaptée à un essai court, pas à l'étude de "
                     "décroissances de l'ordre de 1 à 2 s.\n";
    }
}

[[nodiscard]] AcousticTopology make_room_topology(const Grid3d& grid, const AirProperties& air,
                                                  double wall_absorption) {
    acoustics3d::MaterialLibrary materials;
    const acoustics3d::MaterialId wall =
        materials.add(acoustics3d::SurfaceMaterial::from_normal_incidence_absorption(
            "parois_uniformes", wall_absorption, air));
    const acoustics3d::StructuredScene scene(grid, wall);
    return scene.build_topology(materials);
}

void prepare_output_parent(const std::filesystem::path& path) {
    const std::filesystem::path parent = path.parent_path();
    if (parent.empty()) {
        return;
    }
    std::error_code error;
    std::filesystem::create_directories(parent, error);
    if (error) {
        throw std::runtime_error("impossible de créer le dossier de sortie " + parent.string() +
                                 " : " + error.message());
    }
}

void write_final_pressure(const Configuration& configuration, const CpuSolver& solver) {
    if (configuration.write_vtk) {
        acoustics3d::write_pressure_vtk(configuration.vtk_path, solver.topology(),
                                        solver.pressure());
    }
}

void write_final_pressure(const Configuration& configuration, const CudaSolver& solver) {
    if (configuration.write_vtk) {
        const std::vector<double> pressure = solver.download_pressure();
        acoustics3d::write_pressure_vtk(configuration.vtk_path, solver.topology(), pressure);
    }
}

template <typename Solver>
void execute_solver(Solver& solver, const Configuration& configuration,
                    std::span<const double> source_increments,
                    std::span<const std::size_t> receiver_cells) {
    const std::size_t source_cell = solver.grid().locate_cell(configuration.source);
    const auto start = std::chrono::steady_clock::now();
    const SimulationTrace trace = solver.run(source_increments, source_cell, receiver_cells);
    const auto finish = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(finish - start).count();

    acoustics3d::write_trace_csv(configuration.csv_path, trace);
    write_final_pressure(configuration, solver);

    const long double updates = static_cast<long double>(source_increments.size()) *
                                static_cast<long double>(solver.topology().active_cell_count);
    const long double rate = elapsed > 0.0 ? updates / static_cast<long double>(elapsed) : 0.0L;
    std::cout << "Simulation terminée en " << elapsed << " s ("
              << static_cast<double>(rate / 1'000'000.0L) << " Mvoxels-pas/s).\n"
              << "Trace CSV : " << std::filesystem::absolute(configuration.csv_path).string()
              << '\n';
    if (configuration.write_vtk) {
        std::cout << "Champ VTK : " << std::filesystem::absolute(configuration.vtk_path).string()
                  << '\n';
    }
}

struct SelectedBackend {
    Backend backend{Backend::Cpu};
    int cuda_device{0};
    std::string cuda_name;
};

[[nodiscard]] SelectedBackend select_backend(const Configuration& configuration) {
    if (configuration.backend == Backend::Cpu) {
        return {};
    }
    if (!acoustics3d::cuda_backend_compiled()) {
        if (configuration.backend == Backend::Cuda || configuration.cuda_device_was_set) {
            throw std::runtime_error(
                "backend CUDA demandé, mais cet exécutable a été compilé sans CUDA");
        }
        return {};
    }
    const std::vector<CudaDeviceInfo> devices = acoustics3d::available_cuda_devices();
    if (devices.empty()) {
        if (configuration.backend == Backend::Cuda || configuration.cuda_device_was_set) {
            throw std::runtime_error(
                "backend CUDA demandé, mais aucun périphérique CUDA utilisable n'est détecté");
        }
        return {};
    }
    int selected_device = devices.front().device_id;
    if (configuration.cuda_device_was_set || configuration.backend == Backend::Cuda) {
        selected_device = configuration.cuda_device;
    }
    const auto selected = std::find_if(devices.begin(), devices.end(),
                                       [selected_device](const CudaDeviceInfo& device) {
                                           return device.device_id == selected_device;
                                       });
    if (selected == devices.end()) {
        throw std::runtime_error("périphérique CUDA " + std::to_string(selected_device) +
                                 " absent ou inutilisable");
    }
    return {Backend::Cuda, selected_device, selected->name};
}

int run(int argument_count, char** argument_values) {
    bool help_requested = false;
    Configuration configuration = parse_arguments(argument_count, argument_values, help_requested);
    if (help_requested) {
        print_help(std::cout, argument_values[0]);
        return 0;
    }
    validate_configuration(configuration);

    const AirProperties air;
    const Grid3d grid = Grid3d::from_extent(configuration.room, configuration.spacing);
    const double time_step =
        configuration.cfl_fraction * acoustics3d::maximum_stable_time_step(grid, air);
    const std::size_t step_count = checked_step_count(configuration.duration, time_step);
    const double nyquist_frequency = 0.5 / time_step;
    if (configuration.center_frequency >= nyquist_frequency) {
        throw std::invalid_argument("la fréquence de la source atteint ou dépasse Nyquist (" +
                                    std::to_string(nyquist_frequency) + " Hz)");
    }
    print_discretization_report(configuration, grid, air, time_step, step_count);
    const SelectedBackend selected = select_backend(configuration);
    if (selected.backend == Backend::Cuda) {
        std::cout << "Backend           : CUDA, périphérique " << selected.cuda_device << " ("
                  << selected.cuda_name << ")\n";
    } else {
        std::cout << "Backend           : CPU"
#if ACOUSTICS_HAS_OPENMP
                  << " avec OpenMP (nombre de threads contrôlé par OMP_NUM_THREADS)"
#endif
                  << '\n';
    }
    std::cout.flush();

    prepare_output_parent(configuration.csv_path);
    if (configuration.write_vtk) {
        prepare_output_parent(configuration.vtk_path);
    }
    AcousticTopology topology = make_room_topology(grid, air, configuration.wall_absorption);
    std::vector<std::size_t> receiver_cells;
    receiver_cells.reserve(configuration.receivers.size());
    for (const Vec3 receiver : configuration.receivers) {
        receiver_cells.push_back(grid.locate_cell(receiver));
    }
    const std::vector<double> source_increments = acoustics3d::make_ricker_source(
        time_step, configuration.duration, configuration.center_frequency,
        configuration.source_amplitude);

    const SolverOptions options{configuration.cfl_fraction};
    if (selected.backend == Backend::Cuda) {
        CudaSolver solver(std::move(topology), air, options, selected.cuda_device);
        execute_solver(solver, configuration, source_increments, receiver_cells);
    } else {
        CpuSolver solver(std::move(topology), air, options);
        execute_solver(solver, configuration, source_increments, receiver_cells);
    }
    return 0;
}

}  // namespace

int main(int argument_count, char** argument_values) {
    try {
        return run(argument_count, argument_values);
    } catch (const std::bad_alloc&) {
        std::cerr << "Erreur : mémoire insuffisante. Augmenter le pas, réduire la pièce ou "
                     "raccourcir la trace.\n";
    } catch (const std::exception& error) {
        std::cerr << "Erreur : " << error.what() << '\n';
    }
    return 1;
}
