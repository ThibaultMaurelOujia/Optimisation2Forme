#!/usr/bin/env bash
set -euo pipefail

case_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${case_directory}/../.." && pwd)"
gmsh_executable="${PDE_GMSH:-gmsh}"
python_executable="${PDE_PYTHON:-python3}"
output_directory="${PDE_MULTILEVEL_DIRECTORY:-/private/tmp}"
variant="${1:-base}"
angle_of_attack="${2:-25}"

if [[ ! -d "${output_directory}" ]]; then
  echo "Dossier de sortie absent : ${output_directory}" >&2
  exit 1
fi
if ! command -v "${gmsh_executable}" >/dev/null 2>&1; then
  echo "Gmsh est introuvable : ${gmsh_executable}" >&2
  exit 1
fi
if ! command -v "${python_executable}" >/dev/null 2>&1; then
  echo "Python est introuvable : ${python_executable}" >&2
  exit 1
fi

quality_tool="${project_root}/build/release/pde_mesh_quality"
if [[ ! -x "${quality_tool}" ]]; then
  quality_tool="${project_root}/build/debug/pde_mesh_quality"
fi
if [[ ! -x "${quality_tool}" ]]; then
  echo "Compilez pde_mesh_quality avec un preset Debug ou Release." >&2
  exit 1
fi

case "${variant}" in
  base)
    geometry="${project_root}/meshes/naca2412_multiblock.geo"
    case_prefix="${output_directory}/pde-naca-multilevel-base"
    solid_variant="base"
    solid_angle=-2.5
    gmsh_case_arguments=(-setnumber angle_degrees -2.5)
    ;;
  high-angle)
    if [[ "${angle_of_attack}" != "20" && "${angle_of_attack}" != "25" &&
          "${angle_of_attack}" != "30" ]]; then
      echo "Le cas forte incidence est audité pour 20, 25 ou 30 degrés." >&2
      exit 1
    fi
    case "${angle_of_attack}" in
      20) audited_transition_fraction=0.7 ;;
      25) audited_transition_fraction=0.6 ;;
      30) audited_transition_fraction=0.5 ;;
    esac
    wake_transition_fraction="${PDE_WAKE_TRANSITION_FRACTION:-${audited_transition_fraction}}"
    farfield_half_height="${PDE_FARFIELD_HALF_HEIGHT:-1.1}"
    outlet_x="${PDE_OUTLET_X:-3.0}"
    wake_half_height="${PDE_WAKE_HALF_HEIGHT:-0.006}"
    angle_slug="${angle_of_attack//./p}"
    case_prefix="${output_directory}/pde-naca-multilevel-high-angle-a${angle_slug}"
    geometry="${project_root}/meshes/naca2412_high_angle_multiblock.geo"
    solid_variant="high-angle"
    solid_angle="-${angle_of_attack}"
    gmsh_case_arguments=(
      -setnumber angle_degrees 0
      -setnumber wake_angle_offset_degrees "${angle_of_attack}"
      -setnumber global_rotation_degrees "-${angle_of_attack}"
      -setnumber farfield_half_height "${farfield_half_height}"
      -setnumber outlet_x "${outlet_x}"
      -setnumber wake_half_height "${wake_half_height}"
      -setnumber wake_transition_fraction "${wake_transition_fraction}"
    )
    ;;
  *)
    echo "Usage : $0 base|high-angle [angle]" >&2
    exit 2
    ;;
esac

generate_level() {
  local level_name="$1"
  local resolution_factor="$2"
  local fluid_mesh="${case_prefix}-${level_name}-r${resolution_factor}-fluid.msh"
  local solid_mesh="${case_prefix}-${level_name}-r${resolution_factor}-solid.msh"

  if [[ ! -f "${fluid_mesh}" || "${PDE_REGENERATE_MESH:-0}" == "1" ]]; then
    "${gmsh_executable}" -2 "${geometry}" \
      -setnumber resolution_factor "${resolution_factor}" \
      "${gmsh_case_arguments[@]}" \
      -format msh41 -o "${fluid_mesh}" -nt 1 -v 2
  fi
  "${gmsh_executable}" "${fluid_mesh}" -check -v 2
  "${quality_tool}" --mesh "${fluid_mesh}" --chord 1 --flow-angle 0 \
    --wake-half-height "${PDE_WAKE_ANALYSIS_HALF_HEIGHT:-0.01}"

  if [[ ! -f "${solid_mesh}" || "${PDE_REGENERATE_MESH:-0}" == "1" ]]; then
    PDE_SOLID_ANGLE_DEGREES="${solid_angle}" \
      "${project_root}/cases/naca_structure/generate_mesh.sh" \
      "${solid_variant}" "${resolution_factor}" "${solid_mesh}" "${fluid_mesh}"
  else
    "${python_executable}" -B \
      "${project_root}/verification/naca_structure/validate_solid_interface.py" \
      --fluid "${fluid_mesh}" --solid "${solid_mesh}" --tolerance 0
  fi
}

generate_level coarse 1
generate_level fine 2

coarse_fluid="${case_prefix}-coarse-r1-fluid.msh"
coarse_solid="${case_prefix}-coarse-r1-solid.msh"
fine_fluid="${case_prefix}-fine-r2-fluid.msh"
fine_solid="${case_prefix}-fine-r2-solid.msh"

"${python_executable}" -B \
  "${project_root}/verification/naca_structure/analyze_relative_resolution.py" \
  --coarse-fluid "${coarse_fluid}" --coarse-solid "${coarse_solid}" \
  --fine-fluid "${fine_fluid}" --fine-solid "${fine_solid}"

echo "Maillages prêts :"
echo "  fluide grossier : ${coarse_fluid}"
echo "  solide grossier : ${coarse_solid}"
echo "  fluide fin      : ${fine_fluid}"
echo "  solide fin      : ${fine_solid}"
