#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

#include "pde/core/field.hpp"
#include "pde/mesh/mesh.hpp"
#include "pde/physics/compressible_flow.hpp"

namespace pde {

using CheckpointFingerprint = std::array<std::uint8_t, 32U>;

// État autonome lu depuis un checkpoint. Le maillage embarqué correspond
// exactement à l'ordre compact employé par le champ conservatif.
struct CompressibleCheckpoint {
    Mesh2d mesh;
    Field<compressible_component_count> solution;
    IdealGas gas;
    std::uint64_t accepted_step_count{0U};
    double time{0.0};
    std::string configuration;
    CheckpointFingerprint mesh_fingerprint{};
    CheckpointFingerprint configuration_fingerprint{};
};

[[nodiscard]] CheckpointFingerprint checkpoint_mesh_fingerprint(const Mesh2d& mesh);
[[nodiscard]] CheckpointFingerprint checkpoint_configuration_fingerprint(
    const IdealGas& gas, std::string_view configuration);
[[nodiscard]] std::string checkpoint_fingerprint_hex(const CheckpointFingerprint& fingerprint);

// Écrit d'abord un temporaire unique créé exclusivement dans le même dossier,
// le synchronise, puis le renomme. La cible n'est remplacée qu'après une
// sérialisation complète et deux écrivains ne partagent jamais un temporaire.
void write_compressible_checkpoint_atomic(const std::filesystem::path& path, const Mesh2d& mesh,
                                          const Field<compressible_component_count>& solution,
                                          const IdealGas& gas, std::uint64_t accepted_step_count,
                                          double time, std::string_view configuration);

// Maintient un checkpoint record monotone. La cible est remplacée seulement
// si le temps physique proposé est supérieur, ou à temps égal si davantage de
// pas ont été acceptés. Un verrou interprocessus empêche deux écrivains de
// faire régresser le record. Un record existant incompatible ou corrompu est
// refusé et préservé. Retourne vrai lorsque la cible a été installée.
[[nodiscard]] bool write_compressible_checkpoint_record_atomic(
    const std::filesystem::path& path, const Mesh2d& mesh,
    const Field<compressible_component_count>& solution, const IdealGas& gas,
    std::uint64_t accepted_step_count, double time, std::string_view configuration);

// Vérifie format, empreinte globale, maillage embarqué, configuration et état
// thermodynamique avant de retourner quoi que ce soit à l'appelant.
[[nodiscard]] CompressibleCheckpoint read_compressible_checkpoint(
    const std::filesystem::path& path);

// Contrôle strict destiné à un vrai restart. Un warm start volontaire peut
// lire le fichier, puis appliquer sa propre politique de compatibilité.
void validate_compressible_checkpoint_compatibility(const CompressibleCheckpoint& checkpoint,
                                                    const Mesh2d& expected_mesh,
                                                    const IdealGas& expected_gas,
                                                    std::string_view expected_configuration);

}  // namespace pde
