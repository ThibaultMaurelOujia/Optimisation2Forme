#!/usr/bin/env bash
set -euo pipefail

case_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${case_directory}/../.." && pwd)"
gmsh_executable="${PDE_GMSH:-gmsh}"
python_executable="${PDE_PYTHON:-python3}"
generator="${project_root}/verification/naca_structure/generate_conformal_solid.py"
validator="${project_root}/verification/naca_structure/validate_solid_interface.py"
interior_size="${PDE_SOLID_INTERIOR_SIZE:-0.02}"

variant="${1:-}"
resolution="${2:-1}"

case "${variant}" in
  base)
    angle_degrees=-2.5
    fluid_geometry="${project_root}/meshes/naca2412_multiblock.geo"
    default_output="/private/tmp/pde-naca2412-solid-base-r${resolution}.msh"
    ;;
  high-angle)
    # Le cas autonome reste horizontal. Le lanceur décroché fournit -alpha
    # quand son MSH fluide a reçu la rotation rigide finale correspondante.
    angle_degrees="${PDE_SOLID_ANGLE_DEGREES:-0}"
    fluid_geometry="${project_root}/meshes/naca2412_high_angle_multiblock.geo"
    default_output="/private/tmp/pde-naca2412-solid-high-angle-r${resolution}.msh"
    ;;
  *)
    echo "Usage : $0 base|high-angle [resolution] [sortie.msh] [fluide.msh]" >&2
    exit 2
    ;;
esac

output="${3:-${default_output}}"
fluid_input="${4:-}"

if ! command -v "${gmsh_executable}" >/dev/null 2>&1; then
  echo "Gmsh est introuvable : ${gmsh_executable}" >&2
  exit 1
fi
if ! command -v "${python_executable}" >/dev/null 2>&1; then
  echo "Python est introuvable : ${python_executable}" >&2
  exit 1
fi

temporary_directory=""
cleanup() {
  if [[ -n "${temporary_directory}" ]]; then
    rm -rf -- "${temporary_directory}"
  fi
}
trap cleanup EXIT

if [[ -n "${fluid_input}" ]]; then
  if [[ ! -f "${fluid_input}" ]]; then
    echo "Maillage fluide introuvable : ${fluid_input}" >&2
    exit 1
  fi
  fluid_mesh="${fluid_input}"
else
  temporary_directory="$(mktemp -d /private/tmp/pde-naca-structure.XXXXXX)"
  fluid_mesh="${temporary_directory}/fluid-${variant}-r${resolution}.msh"
  "${gmsh_executable}" -2 "${fluid_geometry}" \
    -setnumber resolution_factor "${resolution}" \
    -setnumber angle_degrees "${angle_degrees}" \
    -format msh41 -o "${fluid_mesh}" -nt 1 -v 2
fi

"${python_executable}" -B "${generator}" \
  --fluid "${fluid_mesh}" \
  --output "${output}" \
  --gmsh "${gmsh_executable}" \
  --angle-degrees "${angle_degrees}" \
  --resolution-factor "${resolution}" \
  --interior-size "${interior_size}"

"${gmsh_executable}" -check "${output}"
"${python_executable}" -B "${validator}" \
  --fluid "${fluid_mesh}" --solid "${output}" --tolerance 0

echo "Maillage structurel ${variant} généré : ${output}"
echo "Contour repris exactement depuis : ${fluid_mesh}"
echo "Groupes physiques : Structure, Interface, Clamp"
