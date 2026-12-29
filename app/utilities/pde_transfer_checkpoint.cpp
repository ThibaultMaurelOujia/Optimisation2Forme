#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "pde/io/checkpoint.hpp"
#include "pde/io/gmsh_reader.hpp"
#include "pde/numerics/solution_transfer.hpp"

namespace {

struct CommandLine {
    std::filesystem::path input_checkpoint;
    std::filesystem::path target_mesh;
    std::filesystem::path output_checkpoint;
};

void print_help() {
    std::cout
        << "Usage : pde_transfer_checkpoint --input grossier.pdechk --mesh fin.msh "
           "--output fin.pdechk\n"
        << "\nTransfère un état CFD conservatif vers un autre maillage, conserve le manifest, "
           "le temps et le nombre de pas, puis écrit un checkpoint autonome.\n";
}

CommandLine parse_command_line(int argc, char** argv) {
    CommandLine command_line;
    for (int index = 1; index < argc; ++index) {
        const std::string_view option = argv[index];
        if (option == "--help" || option == "-h") {
            print_help();
            std::exit(0);
        }
        if (index + 1 >= argc) {
            throw std::invalid_argument("valeur absente après " + std::string(option));
        }
        const std::filesystem::path value = argv[++index];
        if (option == "--input") {
            command_line.input_checkpoint = value;
        } else if (option == "--mesh") {
            command_line.target_mesh = value;
        } else if (option == "--output") {
            command_line.output_checkpoint = value;
        } else {
            throw std::invalid_argument("option inconnue : " + std::string(option));
        }
    }
    if (command_line.input_checkpoint.empty() || command_line.target_mesh.empty() ||
        command_line.output_checkpoint.empty()) {
        throw std::invalid_argument("--input, --mesh et --output sont obligatoires");
    }
    return command_line;
}

void validate_paths(const CommandLine& command_line) {
    if (!std::filesystem::is_regular_file(command_line.input_checkpoint)) {
        throw std::invalid_argument("checkpoint source absent : " +
                                    command_line.input_checkpoint.string());
    }
    if (!std::filesystem::is_regular_file(command_line.target_mesh)) {
        throw std::invalid_argument("maillage cible absent : " + command_line.target_mesh.string());
    }
    if (std::filesystem::exists(command_line.output_checkpoint) &&
        !std::filesystem::is_regular_file(command_line.output_checkpoint)) {
        throw std::invalid_argument("la sortie checkpoint n'est pas un fichier régulier");
    }
    const std::filesystem::path output_parent = command_line.output_checkpoint.has_parent_path()
                                                    ? command_line.output_checkpoint.parent_path()
                                                    : std::filesystem::current_path();
    if (!std::filesystem::is_directory(output_parent)) {
        throw std::invalid_argument("dossier de sortie checkpoint absent");
    }
    if (std::filesystem::weakly_canonical(command_line.input_checkpoint) ==
        std::filesystem::weakly_canonical(command_line.output_checkpoint)) {
        throw std::invalid_argument("la sortie ne peut pas écraser le checkpoint grossier");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CommandLine command_line = parse_command_line(argc, argv);
        validate_paths(command_line);
        const pde::CompressibleCheckpoint source =
            pde::read_compressible_checkpoint(command_line.input_checkpoint);
        const pde::Mesh2d target_mesh = pde::GmshReader::read(command_line.target_mesh);
        const pde::ConservativeSolutionTransferResult transfer =
            pde::transfer_conservative_solution(source.mesh, source.solution, target_mesh,
                                                source.gas);
        pde::write_compressible_checkpoint_atomic(
            command_line.output_checkpoint, target_mesh, transfer.solution, source.gas,
            source.accepted_step_count, source.time, source.configuration);

        const auto& statistics = transfer.statistics;
        std::cout << "Checkpoint prolongé :\n"
                  << "  cellules : " << source.mesh.cell_count() << " -> "
                  << target_mesh.cell_count() << '\n'
                  << "  aire : " << statistics.source_area << " -> " << statistics.target_area
                  << '\n'
                  << "  donneurs contenant le centroïde : " << statistics.containing_donor_count
                  << '\n'
                  << "  replis géométriques : " << statistics.nearest_donor_fallback_count
                  << ", replis physiques : " << statistics.nonphysical_reconstruction_fallback_count
                  << '\n'
                  << "  facteur de positivité : " << statistics.positivity_rescaling_factor << '\n'
                  << "  erreur relative maximale des moyennes conservatives : "
                  << statistics.maximum_relative_mean_error << '\n'
                  << "  horloge conservée : pas=" << source.accepted_step_count
                  << ", t=" << source.time << " s\n"
                  << "  sortie : " << command_line.output_checkpoint << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Erreur : " << error.what() << '\n';
        return 1;
    }
}
