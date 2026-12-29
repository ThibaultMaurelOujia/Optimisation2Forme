#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pde::app {

struct PdeSolveFilePaths {
    std::filesystem::path mesh;
    std::filesystem::path restart;
    std::filesystem::path warm_start;
    std::filesystem::path checkpoint;
    std::filesystem::path checkpoint_record;
    std::filesystem::path output;
    std::filesystem::path live_solid_mesh;
    std::filesystem::path live_solid_output;
};

inline std::filesystem::path default_checkpoint_record_path(
    const std::filesystem::path& checkpoint) {
    if (checkpoint.empty() || checkpoint.filename().empty()) {
        return {};
    }
    return checkpoint.parent_path() /
           (checkpoint.stem().string() + "-furthest" + checkpoint.extension().string());
}

inline std::filesystem::path normalized_path_identity(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, error);
    if (error) {
        throw std::invalid_argument("normalisation de chemin impossible : " + path.string());
    }
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(absolute, error);
    if (error) {
        throw std::invalid_argument("résolution de chemin impossible : " + path.string());
    }
    return canonical.lexically_normal();
}

inline void require_distinct_paths(const std::filesystem::path& first,
                                   std::string_view first_option,
                                   const std::filesystem::path& second,
                                   std::string_view second_option) {
    if (!first.empty() && !second.empty() &&
        normalized_path_identity(first) == normalized_path_identity(second)) {
        throw std::invalid_argument(std::string(first_option) + " et " +
                                    std::string(second_option) +
                                    " doivent désigner des fichiers distincts");
    }
}

// Un restart strict peut réécrire son propre checkpoint après l'avoir chargé.
// Toutes les autres collisions avec une sortie sont refusées avant toute
// lecture ou écriture afin de ne jamais tronquer un maillage ou un checkpoint.
inline void validate_pde_solve_file_paths(const PdeSolveFilePaths& paths) {
    require_distinct_paths(paths.output, "--output", paths.mesh, "--mesh");
    require_distinct_paths(paths.output, "--output", paths.restart, "--restart");
    require_distinct_paths(paths.output, "--output", paths.warm_start, "--warm-start");
    require_distinct_paths(paths.output, "--output", paths.checkpoint, "--checkpoint");
    require_distinct_paths(paths.output, "--output", paths.checkpoint_record,
                           "--checkpoint-record");
    require_distinct_paths(paths.checkpoint, "--checkpoint", paths.mesh, "--mesh");
    require_distinct_paths(paths.checkpoint, "--checkpoint", paths.warm_start, "--warm-start");
    require_distinct_paths(paths.checkpoint_record, "--checkpoint-record", paths.checkpoint,
                           "--checkpoint");
    require_distinct_paths(paths.checkpoint_record, "--checkpoint-record", paths.mesh, "--mesh");
    require_distinct_paths(paths.checkpoint_record, "--checkpoint-record", paths.warm_start,
                           "--warm-start");
    require_distinct_paths(paths.live_solid_mesh, "--live-solid-mesh", paths.mesh, "--mesh");
    require_distinct_paths(paths.output, "--output", paths.live_solid_mesh, "--live-solid-mesh");
    require_distinct_paths(paths.checkpoint, "--checkpoint", paths.live_solid_mesh,
                           "--live-solid-mesh");
    require_distinct_paths(paths.checkpoint_record, "--checkpoint-record", paths.live_solid_mesh,
                           "--live-solid-mesh");
    require_distinct_paths(paths.live_solid_output, "--live-solid-output", paths.mesh, "--mesh");
    require_distinct_paths(paths.live_solid_output, "--live-solid-output", paths.restart,
                           "--restart");
    require_distinct_paths(paths.live_solid_output, "--live-solid-output", paths.warm_start,
                           "--warm-start");
    require_distinct_paths(paths.live_solid_output, "--live-solid-output", paths.checkpoint,
                           "--checkpoint");
    require_distinct_paths(paths.live_solid_output, "--live-solid-output", paths.checkpoint_record,
                           "--checkpoint-record");
    require_distinct_paths(paths.live_solid_output, "--live-solid-output", paths.output,
                           "--output");
    require_distinct_paths(paths.live_solid_output, "--live-solid-output", paths.live_solid_mesh,
                           "--live-solid-mesh");
}

}  // namespace pde::app
