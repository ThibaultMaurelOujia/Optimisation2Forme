#!/usr/bin/env bash
set -euo pipefail

case_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${case_directory}/../.." && pwd)"
fsi_solver="${project_root}/build/release/pde_fsi"

variant="${1:-}"
fluid_checkpoint="${2:-}"
resolution="${3:-1}"

case "${variant}" in
  base|high-angle) ;;
  *)
    echo "Usage : $0 base|high-angle checkpoint.pdechk [resolution] [sortie.vtk]" >&2
    exit 2
    ;;
esac

if [[ -z "${fluid_checkpoint}" || ! -f "${fluid_checkpoint}" ]]; then
  echo "Le deuxième argument doit être un checkpoint CFD existant." >&2
  exit 2
fi
if [[ ! -x "${fsi_solver}" ]]; then
  echo "Compilez d'abord le preset Release : cmake --preset release && cmake --build --preset release" >&2
  exit 1
fi

solid_mesh="/private/tmp/pde-naca2412-solid-${variant}-r${resolution}.msh"
output="${4:-/private/tmp/pde-naca2412-solid-${variant}-r${resolution}-coupled.vtk}"
fluid_mesh="${PDE_FLUID_MESH:-${fluid_checkpoint%.pdechk}.msh}"

if [[ ! -f "${fluid_mesh}" ]]; then
  echo "Le maillage fluide d'origine est requis pour reprendre exactement son contour Airfoil : ${fluid_mesh}" >&2
  echo "Placez-le à côté du checkpoint avec le même préfixe, ou définissez PDE_FLUID_MESH." >&2
  exit 2
fi

"${case_directory}/generate_mesh.sh" \
  "${variant}" "${resolution}" "${solid_mesh}" "${fluid_mesh}"
"${fsi_solver}" \
  --fluid-checkpoint "${fluid_checkpoint}" \
  --solid-mesh "${solid_mesh}" \
  --output "${output}"

echo "Résultat structurel : ${output}"
echo "Ouvrir avec : paraview ${output}"
