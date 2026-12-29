#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "pde/mesh/mesh.hpp"

namespace pde::app {

// Échec du processus Gmsh ou absence de sa sortie attendue. Cette erreur est
// fatale pour une optimisation : elle ne décrit pas une forme infaisable.
class GmshExecutionError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// Gmsh a produit un fichier, mais celui-ci ne définit pas un maillage NACA
// importable, valide et entièrement quadrangulaire. Le candidat peut alors
// être rejeté sans interrompre toute l'optimisation.
class NacaMeshValidationError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

struct NacaMultiblockParameters {
    double maximum_camber{0.02};
    double camber_position{0.4};
    double thickness_ratio{0.12};
    double angle_degrees{-2.5};
    double resolution_factor{1.0};
    double global_rotation_degrees{0.0};
    double wall_resolution_factor{0.0};  // Zéro conserve la résolution commune.

    void validate() const;
};

struct GmshNacaMeshRequest {
    std::filesystem::path gmsh_executable{"gmsh"};
    std::filesystem::path geometry_path;
    std::filesystem::path output_path;
    NacaMultiblockParameters parameters{};

    void validate() const;
};

// Construit argv, y compris argv[0], sans concaténation de commande shell.
// Cette fonction pure est l'oracle du contrat passé à Gmsh.
[[nodiscard]] std::vector<std::string> build_gmsh_naca_arguments(
    const GmshNacaMeshRequest& request);

// Génère une sortie nouvelle, l'importe avec GmshReader puis vérifie la
// géométrie Mesh2d et le caractère entièrement quadrangulaire de la famille.
// Un fichier de sortie existant n'est jamais écrasé.
[[nodiscard]] Mesh2d generate_naca_multiblock_mesh(const GmshNacaMeshRequest& request);

}  // namespace pde::app
