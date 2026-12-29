#include "gmsh_naca_runner.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "pde/io/gmsh_reader.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#elif defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

namespace pde::app {
namespace {

bool in_closed_interval(double value, double lower, double upper) noexcept {
    return std::isfinite(value) && value >= lower && value <= upper;
}

std::string format_number(double value) {
    std::array<char, 64U> buffer{};
    const auto result =
        std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                      std::chars_format::general, std::numeric_limits<double>::max_digits10);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("conversion d'un paramètre Gmsh impossible");
    }
    return {buffer.data(), result.ptr};
}

void append_number(std::vector<std::string>& arguments, std::string name, double value) {
    arguments.emplace_back("-setnumber");
    arguments.push_back(std::move(name));
    arguments.push_back(format_number(value));
}

void validate_execution_paths(const GmshNacaMeshRequest& request) {
    namespace fs = std::filesystem;
    if (!fs::exists(request.geometry_path) || !fs::is_regular_file(request.geometry_path)) {
        throw std::invalid_argument("source géométrique Gmsh absente ou non régulière");
    }
    if (request.gmsh_executable.has_parent_path() &&
        (!fs::exists(request.gmsh_executable) || !fs::is_regular_file(request.gmsh_executable))) {
        throw std::invalid_argument("exécutable Gmsh explicite absent ou non régulier");
    }
    if (fs::exists(request.output_path)) {
        throw std::invalid_argument("la sortie Gmsh existe déjà et ne sera pas écrasée");
    }
    const fs::path parent = request.output_path.parent_path();
    if (!parent.empty() && (!fs::exists(parent) || !fs::is_directory(parent))) {
        throw std::invalid_argument("dossier de sortie Gmsh absent ou non régulier");
    }
}

void remove_partial_output(const std::filesystem::path& path) noexcept {
    std::error_code error;
    static_cast<void>(std::filesystem::remove(path, error));
}

#if defined(__unix__) || defined(__APPLE__)
[[noreturn]] void throw_execution_system_error(int error, const std::string& context) {
    const std::error_code code(error, std::generic_category());
    throw GmshExecutionError(context + " : " + code.message());
}
#endif

void run_without_shell(std::vector<std::string> arguments) {
#if defined(__unix__) || defined(__APPLE__)
    std::vector<char*> native_arguments;
    native_arguments.reserve(arguments.size() + 1U);
    for (std::string& argument : arguments) {
        native_arguments.push_back(argument.data());
    }
    native_arguments.push_back(nullptr);

    pid_t process_id{};
    const std::filesystem::path executable = arguments.front();
    const int spawn_error = executable.has_parent_path()
                                ? posix_spawn(&process_id, executable.c_str(), nullptr, nullptr,
                                              native_arguments.data(), environ)
                                : posix_spawnp(&process_id, executable.c_str(), nullptr, nullptr,
                                               native_arguments.data(), environ);
    if (spawn_error != 0) {
        throw_execution_system_error(spawn_error, "lancement de Gmsh impossible");
    }

    int process_status = 0;
    pid_t wait_result = -1;
    do {
        wait_result = waitpid(process_id, &process_status, 0);
    } while (wait_result == -1 && errno == EINTR);
    if (wait_result == -1) {
        throw_execution_system_error(errno, "attente de Gmsh impossible");
    }
    if (WIFEXITED(process_status) != 0 && WEXITSTATUS(process_status) == 0) {
        return;
    }
    if (WIFEXITED(process_status) != 0) {
        throw GmshExecutionError("Gmsh a terminé avec le code " +
                                 std::to_string(WEXITSTATUS(process_status)));
    }
    if (WIFSIGNALED(process_status) != 0) {
        throw GmshExecutionError("Gmsh a été interrompu par le signal " +
                                 std::to_string(WTERMSIG(process_status)));
    }
    throw GmshExecutionError("Gmsh a terminé dans un état inconnu");
#elif defined(_WIN32)
    // Arguments limités à des noms de fichiers et nombres. Les guillemets ne
    // sont pas autorisés dans un nom Windows. Aucun shell n'est invoqué.
    std::wstring command;
    for (const auto& argument : arguments) {
        if (argument.find('"') != std::string::npos || argument.ends_with('\\')) {
            throw GmshExecutionError("argument Gmsh Windows invalide");
        }
        if (!command.empty()) {
            command += L' ';
        }
        command += L'"' + std::filesystem::path(argument).wstring() + L'"';
    }
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                        nullptr, &startup, &process)) {
        const auto error = GetLastError();
        throw GmshExecutionError("lancement de Gmsh impossible, erreur Windows " +
                                 std::to_string(error));
    }
    CloseHandle(process.hThread);
    DWORD status{};
    const bool finished = WaitForSingleObject(process.hProcess, INFINITE) == WAIT_OBJECT_0 &&
                          GetExitCodeProcess(process.hProcess, &status);
    CloseHandle(process.hProcess);
    if (!finished) {
        throw GmshExecutionError("attente de Gmsh impossible");
    }
    if (status != 0) {
        throw GmshExecutionError("Gmsh a terminé avec le code " + std::to_string(status));
    }
#else
    static_cast<void>(arguments);
    throw GmshExecutionError("le runner Gmsh exige une plateforme POSIX");
#endif
}

}  // namespace

void NacaMultiblockParameters::validate() const {
    if (wall_resolution_factor != 0.0 &&
        (!in_closed_interval(wall_resolution_factor, resolution_factor, 4.) ||
         2.0 * wall_resolution_factor != std::round(2.0 * wall_resolution_factor)))
        throw std::invalid_argument("résolution tangentielle invalide");
    const double doubled_resolution = 2.0 * resolution_factor;
    const double nearest_half_step = std::round(doubled_resolution);
    const double step_tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(doubled_resolution));
    if (!in_closed_interval(maximum_camber, 0.0, 0.06) ||
        !in_closed_interval(camber_position, 0.2, 0.7) ||
        !in_closed_interval(thickness_ratio, 0.08, 0.18) ||
        !in_closed_interval(angle_degrees, -20.0, 20.0) ||
        !in_closed_interval(resolution_factor, 0.5, 4.0) ||
        !in_closed_interval(global_rotation_degrees, -45.0, 45.0) ||
        std::abs(doubled_resolution - nearest_half_step) > step_tolerance) {
        throw std::invalid_argument("paramètres de la famille NACA multibloc invalides");
    }
}

void GmshNacaMeshRequest::validate() const {
    parameters.validate();
    if (gmsh_executable.empty() || geometry_path.empty() || output_path.empty()) {
        throw std::invalid_argument("chemins du runner Gmsh incomplets");
    }
    if (geometry_path.lexically_normal() == output_path.lexically_normal()) {
        throw std::invalid_argument("la source et la sortie Gmsh doivent être distinctes");
    }
}

std::vector<std::string> build_gmsh_naca_arguments(const GmshNacaMeshRequest& request) {
    request.validate();
    std::vector<std::string> arguments;
    arguments.reserve(30U);
    arguments.push_back(request.gmsh_executable.string());
    arguments.emplace_back("-2");
    arguments.push_back(request.geometry_path.string());
    arguments.emplace_back("-v");
    arguments.emplace_back("2");
    append_number(arguments, "maximum_camber", request.parameters.maximum_camber);
    append_number(arguments, "camber_position", request.parameters.camber_position);
    append_number(arguments, "thickness_ratio", request.parameters.thickness_ratio);
    append_number(arguments, "angle_degrees", request.parameters.angle_degrees);
    append_number(arguments, "resolution_factor", request.parameters.resolution_factor);
    if (request.parameters.wall_resolution_factor > 0.)
        append_number(arguments, "wall_resolution_factor",
                      request.parameters.wall_resolution_factor);
    append_number(arguments, "global_rotation_degrees", request.parameters.global_rotation_degrees);
    append_number(arguments, "Mesh.Binary", 0.0);
    arguments.emplace_back("-nt");
    arguments.emplace_back("1");
    arguments.emplace_back("-format");
    arguments.emplace_back("msh41");
    arguments.emplace_back("-o");
    arguments.push_back(request.output_path.string());
    arguments.emplace_back("-nopopup");
    return arguments;
}

Mesh2d generate_naca_multiblock_mesh(const GmshNacaMeshRequest& request) {
    request.validate();
    validate_execution_paths(request);
    try {
        run_without_shell(build_gmsh_naca_arguments(request));
    } catch (...) {
        remove_partial_output(request.output_path);
        throw;
    }

    if (!std::filesystem::exists(request.output_path) ||
        !std::filesystem::is_regular_file(request.output_path) ||
        std::filesystem::file_size(request.output_path) == 0U) {
        remove_partial_output(request.output_path);
        throw GmshExecutionError("Gmsh n'a pas produit la sortie demandée");
    }

    try {
        Mesh2d mesh = GmshReader::read(request.output_path);
        mesh.validate();
        for (Index cell = 0; cell < mesh.cell_count(); ++cell) {
            if (mesh.nodes_of_cell(cell).size() != 4U) {
                throw NacaMeshValidationError(
                    "la famille NACA multibloc a produit une cellule non quad");
            }
        }
        return mesh;
    } catch (const NacaMeshValidationError&) {
        throw;
    } catch (const std::invalid_argument& error) {
        throw NacaMeshValidationError("sortie Gmsh importée invalide : " +
                                      std::string{error.what()});
    } catch (const std::runtime_error& error) {
        throw NacaMeshValidationError("sortie Gmsh importée invalide : " +
                                      std::string{error.what()});
    }
}

}  // namespace pde::app
