#!/usr/bin/env bash
set -euo pipefail

verification_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${verification_directory}/../.." && pwd)"
gmsh_executable="${PDE_GMSH:-gmsh}"
python_executable="${PDE_PYTHON:-python3}"
conformal_generator="${verification_directory}/generate_conformal_solid.py"
temporary_root="${TMPDIR:-/tmp}"
temporary_directory="$(mktemp -d "${temporary_root%/}/pde-naca-structure-validation.XXXXXX")"

cleanup() {
  rm -rf -- "${temporary_directory}"
}
trap cleanup EXIT

if ! command -v "${gmsh_executable}" >/dev/null 2>&1; then
  echo "Gmsh est introuvable : ${gmsh_executable}" >&2
  exit 1
fi
if ! command -v "${python_executable}" >/dev/null 2>&1; then
  echo "Python est introuvable : ${python_executable}" >&2
  exit 1
fi

"${python_executable}" -B \
  "${verification_directory}/test_validate_solid_interface.py"

validate_case() {
  local variant="$1"
  local fluid_geometry="$2"
  local angle_degrees="$3"
  local resolution="$4"
  local fluid_mesh="${temporary_directory}/fluid-${variant}-r${resolution}.msh"
  local independent_solid_mesh="${temporary_directory}/solid-independent-${variant}-r${resolution}.msh"
  local conformal_solid_mesh="${temporary_directory}/solid-conformal-${variant}-r${resolution}.msh"

  "${gmsh_executable}" -2 "${fluid_geometry}" \
    -setnumber resolution_factor "${resolution}" \
    -setnumber angle_degrees "${angle_degrees}" \
    -format msh41 -o "${fluid_mesh}" -nt 1 -v 2
  "${gmsh_executable}" -2 "${project_root}/meshes/naca2412_solid.geo" \
    -setnumber resolution_factor "${resolution}" \
    -setnumber angle_degrees "${angle_degrees}" \
    -format msh41 -o "${independent_solid_mesh}" -nt 1 -v 2
  "${python_executable}" -B "${conformal_generator}" \
    --fluid "${fluid_mesh}" \
    --output "${conformal_solid_mesh}" \
    --gmsh "${gmsh_executable}" \
    --angle-degrees "${angle_degrees}" \
    --resolution-factor "${resolution}"

  "${gmsh_executable}" -check "${fluid_mesh}"
  "${gmsh_executable}" -check "${independent_solid_mesh}"
  "${gmsh_executable}" -check "${conformal_solid_mesh}"
  echo "Validation source commune ${variant} r${resolution} :"
  "${python_executable}" -B \
    "${verification_directory}/validate_solid_interface.py" \
    --fluid "${fluid_mesh}" --solid "${independent_solid_mesh}"
  echo "Validation conforme exacte ${variant} r${resolution} :"
  "${python_executable}" -B \
    "${verification_directory}/validate_solid_interface.py" \
    --fluid "${fluid_mesh}" --solid "${conformal_solid_mesh}" --tolerance 0
}

for resolution in 1 2; do
  validate_case \
    base "${project_root}/meshes/naca2412_multiblock.geo" -2.5 "${resolution}"
  validate_case \
    high-angle "${project_root}/meshes/naca2412_high_angle_multiblock.geo" 0 \
    "${resolution}"
done

for variant in base high-angle; do
  echo "Audit de résolution relative ${variant} r1/r2 :"
  "${python_executable}" -B \
    "${verification_directory}/analyze_relative_resolution.py" \
    --coarse-fluid "${temporary_directory}/fluid-${variant}-r1.msh" \
    --coarse-solid "${temporary_directory}/solid-conformal-${variant}-r1.msh" \
    --fine-fluid "${temporary_directory}/fluid-${variant}-r2.msh" \
    --fine-solid "${temporary_directory}/solid-conformal-${variant}-r2.msh"
done
