#pragma once

#include <filesystem>
#include <span>

#include "pde/mesh/mesh.hpp"

namespace pde::app {

// MSH 2.2 ASCII, dans l'ordre des nœuds et des cellules du Mesh2d.
// Les fonctions refusent d'écraser une sortie déjà présente.
void write_free_form_mesh(const Mesh2d& mesh, const std::filesystem::path& path);

// CSV x,y en coordonnées du maillage. Le nez (x minimal) est répété à la fin
// du parcours horaire nez → extrados → bord de fuite → intrados → nez.
void write_free_form_contour(const Mesh2d& mesh, const std::filesystem::path& path);

// CSV x,y dans l'ordre des paramètres, extrados puis intrados.
void write_free_form_controls(std::span<const Vec2> points, const std::filesystem::path& path);

}  // namespace pde::app
