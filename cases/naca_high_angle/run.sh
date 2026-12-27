#!/usr/bin/env bash
set -euo pipefail

pde_naca_high_angle_live_fields=(
  pressure
  cp
  density
  mach
  speed
  schlieren
  schlieren-dark
  vorticity
)

pde_naca_high_angle_solid_fields=(
  von-mises
  stress-xx
  stress-yy
  shear-stress
  strain-xx
  strain-yy
  shear-strain
  displacement
)

pde_naca_high_angle_live_field_is_supported() {
  local candidate="${1:-}"
  local supported_field
  for supported_field in "${pde_naca_high_angle_live_fields[@]}"; do
    if [[ "${candidate}" == "${supported_field}" ]]; then
      return 0
    fi
  done
  return 1
}

pde_naca_high_angle_live_fields_text() {
  local separator=""
  local supported_field
  for supported_field in "${pde_naca_high_angle_live_fields[@]}"; do
    printf '%s%s' "${separator}" "${supported_field}"
    separator=", "
  done
}

pde_naca_high_angle_solid_field_is_supported() {
  local candidate="${1:-}"
  local supported_field
  for supported_field in "${pde_naca_high_angle_solid_fields[@]}"; do
    if [[ "${candidate}" == "${supported_field}" ]]; then
      return 0
    fi
  done
  return 1
}

pde_naca_high_angle_solid_fields_text() {
  local separator=""
  local supported_field
  for supported_field in "${pde_naca_high_angle_solid_fields[@]}"; do
    printf '%s%s' "${separator}" "${supported_field}"
    separator=", "
  done
}

# Permet au test de contrat de charger la liste sans lancer Gmsh ni le solveur.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

case_directory="$(cd "$(dirname "$0")" && pwd)"
project_directory="$(cd "${case_directory}/../.." && pwd)"

angle_of_attack="${1:-25}"
final_time="${2:-0.06}"
live_field="${3:-vorticity}"
reynolds="${PDE_REYNOLDS:-20000}"
mach="${PDE_MACH:-0.15}"
resolution_factor="${PDE_RESOLUTION_FACTOR:-1}"
startup_time="${PDE_STARTUP_TIME:-0}"
sgs_model="${PDE_SGS_MODEL:-none}"
live_enabled="${PDE_LIVE:-1}"
live_structure="${PDE_LIVE_STRUCTURE:-0}"
live_vectors="${PDE_LIVE_VECTORS:-0}"
live_hold="${PDE_LIVE_HOLD:-1}"
live_every="${PDE_LIVE_EVERY:-100}"
fresh_start="${PDE_FRESH_START:-0}"
checkpoint_every="${PDE_CHECKPOINT_EVERY:-500}"
farfield_half_height="${PDE_FARFIELD_HALF_HEIGHT:-1.1}"
outlet_x="${PDE_OUTLET_X:-3.0}"
wake_half_height="${PDE_WAKE_HALF_HEIGHT:-0.006}"
wake_analysis_half_height="${PDE_WAKE_ANALYSIS_HALF_HEIGHT:-0.01}"
solid_young_modulus="${PDE_SOLID_YOUNG_MODULUS:-70e9}"
solid_poisson_ratio="${PDE_SOLID_POISSON_RATIO:-0.33}"
solid_thickness="${PDE_SOLID_THICKNESS:-1}"
solid_plane_model="${PDE_SOLID_PLANE_MODEL:-stress}"
solid_live_field="${PDE_LIVE_SOLID_FIELD:-von-mises}"

solver="${project_directory}/build/release/pde_solve"
quality_tool="${project_directory}/build/release/pde_mesh_quality"
geometry="${project_directory}/meshes/naca2412_high_angle_multiblock.geo"

if ! pde_naca_high_angle_live_field_is_supported "${live_field}"; then
  echo "Champ temps réel inconnu : ${live_field} (attendu : $(pde_naca_high_angle_live_fields_text))." >&2
  exit 1
fi
if [[ "${live_structure}" == "1" ]] &&
   ! pde_naca_high_angle_solid_field_is_supported "${solid_live_field}"; then
  echo "Champ structurel temps réel inconnu : ${solid_live_field} (attendu : $(pde_naca_high_angle_solid_fields_text))." >&2
  exit 1
fi
if [[ ! -x "${solver}" || ! -x "${quality_tool}" ]]; then
  echo "Compilez d'abord le preset Release : cmake --preset release && cmake --build --preset release" >&2
  exit 1
fi
if ! command -v gmsh >/dev/null 2>&1; then
  echo "Gmsh est requis pour générer le maillage multibloc." >&2
  exit 1
fi
if [[ "${sgs_model}" != "none" && "${sgs_model}" != "vreman" ]]; then
  echo "PDE_SGS_MODEL doit être none ou vreman." >&2
  exit 1
fi
for boolean_value in \
  "${live_enabled}" "${live_structure}" "${live_vectors}" "${live_hold}" "${fresh_start}"; do
  if [[ "${boolean_value}" != "0" && "${boolean_value}" != "1" ]]; then
    echo "PDE_LIVE, PDE_LIVE_STRUCTURE, PDE_LIVE_VECTORS, PDE_LIVE_HOLD et PDE_FRESH_START valent 0 ou 1." >&2
    exit 1
  fi
done
if [[ "${live_structure}" == "1" && "${live_enabled}" != "1" ]]; then
  echo "PDE_LIVE_STRUCTURE=1 exige PDE_LIVE=1." >&2
  exit 1
fi
if [[ "${solid_plane_model}" != "stress" && "${solid_plane_model}" != "strain" ]]; then
  echo "PDE_SOLID_PLANE_MODEL doit valoir stress ou strain." >&2
  exit 1
fi
if [[ "${angle_of_attack}" != "20" && "${angle_of_attack}" != "25" && "${angle_of_attack}" != "30" ]]; then
  echo "Ce cas n'est audité que pour les incidences 20, 25 et 30 degrés." >&2
  exit 1
fi

case "${angle_of_attack}" in
  20) audited_transition_fraction="0.7" ;;
  25) audited_transition_fraction="0.6" ;;
  30) audited_transition_fraction="0.5" ;;
esac
wake_transition_fraction="${PDE_WAKE_TRANSITION_FRACTION:-${audited_transition_fraction}}"

angle_slug="${angle_of_attack//./p}"
reynolds_slug="${reynolds//./p}"
resolution_slug="${resolution_factor//./p}"
mach_slug="${mach//./p}"
startup_slug="${startup_time//./p}"
farfield_slug="${farfield_half_height//./p}"
outlet_slug="${outlet_x//./p}"
wake_slug="${wake_half_height//./p}"
transition_slug="${wake_transition_fraction//./p}"
case_prefix="/private/tmp/pde-naca-high-angle-cfgv4-rotated-a${angle_slug}-re${reynolds_slug}-m${mach_slug}-r${resolution_slug}-s${startup_slug}-h${farfield_slug}-x${outlet_slug}-w${wake_slug}-f${transition_slug}-sgs${sgs_model}"
mesh_path="${case_prefix}.msh"
checkpoint_path="${case_prefix}.pdechk"
vtk_path="${case_prefix}-latest.vtk"
solid_mesh_path="${case_prefix}-solid.msh"
solid_vtk_path="${case_prefix}-solid-latest.vtk"
global_rotation_degrees="-${angle_of_attack}"

if [[ ! -f "${mesh_path}" || "${PDE_REGENERATE_MESH:-0}" == "1" ]]; then
  gmsh -2 "${geometry}" \
    -setnumber resolution_factor "${resolution_factor}" \
    -setnumber angle_degrees 0 \
    -setnumber wake_angle_offset_degrees "${angle_of_attack}" \
    -setnumber global_rotation_degrees "${global_rotation_degrees}" \
    -setnumber farfield_half_height "${farfield_half_height}" \
    -setnumber outlet_x "${outlet_x}" \
    -setnumber wake_half_height "${wake_half_height}" \
    -setnumber wake_transition_fraction "${wake_transition_fraction}" \
    -format msh41 \
    -o "${mesh_path}"
fi

gmsh "${mesh_path}" -check -v 4

"${quality_tool}" \
  --mesh "${mesh_path}" \
  --chord 1 \
  --flow-angle 0 \
  --wake-half-height "${wake_analysis_half_height}"

if [[ "${live_structure}" == "1" ]]; then
  PDE_SOLID_ANGLE_DEGREES="${global_rotation_degrees}" \
    "${project_directory}/cases/naca_structure/generate_mesh.sh" \
    high-angle "${resolution_factor}" "${solid_mesh_path}" "${mesh_path}"
fi

solver_arguments=(
  --mesh "${mesh_path}"
  --time "${final_time}"
  --maximum-steps 500000
  --checkpoint "${checkpoint_path}"
  --checkpoint-every "${checkpoint_every}"
  --report-forces
  --output "${vtk_path}"
)

if [[ -f "${checkpoint_path}" && "${fresh_start}" != "1" ]]; then
  solver_arguments+=(--restart "${checkpoint_path}")
else
  solver_arguments+=(
    --mach "${mach}"
    --flow-angle 0
    --reynolds "${reynolds}"
    --reference-length 1
    --startup-time "${startup_time}"
    --cfl 0.35
    --sgs-model "${sgs_model}"
  )
fi
if [[ "${live_enabled}" == "1" ]]; then
  solver_arguments+=(
    --live
    --live-field "${live_field}"
    --live-every "${live_every}"
  )
  if [[ "${live_vectors}" != "1" ]]; then
    solver_arguments+=(--live-no-vectors)
  fi
  if [[ "${live_hold}" != "1" ]]; then
    solver_arguments+=(--live-no-hold)
  fi
  if [[ "${live_structure}" == "1" ]]; then
    solver_arguments+=(
      --live-solid-mesh "${solid_mesh_path}"
      --live-solid-output "${solid_vtk_path}"
      --live-solid-young-modulus "${solid_young_modulus}"
      --live-solid-poisson-ratio "${solid_poisson_ratio}"
      --live-solid-thickness "${solid_thickness}"
      --live-solid-field "${solid_live_field}"
    )
    if [[ "${solid_plane_model}" == "strain" ]]; then
      solver_arguments+=(--live-solid-plane-strain)
    else
      solver_arguments+=(--live-solid-plane-stress)
    fi
  fi
fi

echo "Géométrie : rotation rigide finale ${global_rotation_degrees} degrés autour du quart de corde."
echo "Flux : horizontal, de gauche à droite ; incidence relative +${angle_of_attack} degrés."

"${solver}" "${solver_arguments[@]}"

echo "VTK : ${vtk_path}"
echo "Checkpoint : ${checkpoint_path}"
if [[ "${live_structure}" == "1" ]]; then
  echo "VTK structure : ${solid_vtk_path}"
fi
echo "Couplage structurel : ./cases/naca_structure/run_coupled.sh high-angle ${checkpoint_path} ${resolution_factor}"
