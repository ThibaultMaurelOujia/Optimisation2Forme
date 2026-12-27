#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1

script_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${script_directory}/../.." && pwd)"

gmsh_executable="${PDE_GMSH:-gmsh}"
python_executable="${PDE_PYTHON:-python3}"
pde_solver="${PDE_SOLVER:-${project_root}/build/release/pde_solve}"
pde_fsi="${PDE_FSI:-${project_root}/build/release/pde_fsi}"
solid_generator="${project_root}/cases/naca_structure/generate_mesh.sh"
fluid_geometry="${project_root}/meshes/naca2412_high_angle_multiblock.geo"
vtk_validator="${script_directory}/validate_structural_vtk.py"

require_executable() {
  local executable="$1"
  local label="$2"
  if [[ "${executable}" == */* ]]; then
    if [[ ! -x "${executable}" ]]; then
      echo "${label} introuvable ou non exécutable : ${executable}" >&2
      exit 1
    fi
  elif ! command -v "${executable}" >/dev/null 2>&1; then
    echo "${label} introuvable : ${executable}" >&2
    exit 1
  fi
}

require_executable "${gmsh_executable}" "Gmsh"
require_executable "${python_executable}" "Python"
require_executable "${pde_solver}" "pde_solve"
require_executable "${pde_fsi}" "pde_fsi"
require_executable "${solid_generator}" "générateur du solide"

temporary_root="${TMPDIR:-/tmp}"
work_directory="$(mktemp -d "${temporary_root%/}/pde-fsi-static.XXXXXX")"
cleanup() {
  if [[ "${PDE_KEEP_ARTIFACTS:-0}" == "1" ]]; then
    echo "Artefacts FSI conservés : ${work_directory}"
    return
  fi
  case "${work_directory}" in
    "${temporary_root%/}"/pde-fsi-static.*) rm -rf -- "${work_directory}" ;;
    *) echo "Refus de nettoyer un dossier temporaire inattendu : ${work_directory}" >&2 ;;
  esac
}
trap cleanup EXIT

fluid_mesh="${work_directory}/fluid-high-angle-r1.msh"
solid_mesh="${work_directory}/solid-high-angle-r1.msh"
fluid_checkpoint="${work_directory}/fluid-short.pdechk"
fluid_vtk="${work_directory}/fluid-short.vtk"
structure_unit_vtk="${work_directory}/structure-t1.vtk"
structure_double_vtk="${work_directory}/structure-t2.vtk"

echo "[1/5] Génération du fluide NACA forte incidence, niveau 1"
"${gmsh_executable}" -2 "${fluid_geometry}" \
  -setnumber resolution_factor 1 \
  -setnumber angle_degrees 0 \
  -setnumber wake_angle_offset_degrees 25 \
  -setnumber farfield_half_height 1.1 \
  -setnumber outlet_x 3.0 \
  -setnumber wake_half_height 0.006 \
  -setnumber wake_transition_fraction 0.6 \
  -format msh41 \
  -o "${fluid_mesh}" \
  -nt 1 \
  -v 2
"${gmsh_executable}" "${fluid_mesh}" -check -v 2

echo "[2/5] Génération du solide conforme par le cas officiel"
PDE_GMSH="${gmsh_executable}" PDE_PYTHON="${python_executable}" \
  "${solid_generator}" high-angle 1 "${solid_mesh}" "${fluid_mesh}"

echo "[3/5] Checkpoint CFD court, sans visualisation"
"${pde_solver}" \
  --mesh "${fluid_mesh}" \
  --time 1e-7 \
  --maximum-steps 8 \
  --mach 0.15 \
  --flow-angle 25 \
  --reynolds 20000 \
  --reference-length 1 \
  --startup-time 0 \
  --cfl 0.35 \
  --sgs-model none \
  --checkpoint "${fluid_checkpoint}" \
  --output "${fluid_vtk}"

if [[ ! -s "${fluid_checkpoint}" || ! -s "${fluid_vtk}" ]]; then
  echo "Le solveur n'a pas produit le checkpoint ou le VTK fluide attendu." >&2
  exit 1
fi

echo "[4/5] Deux résolutions structurelles avec épaisseurs 1 et 2"
"${pde_fsi}" \
  --fluid-checkpoint "${fluid_checkpoint}" \
  --solid-mesh "${solid_mesh}" \
  --output "${structure_unit_vtk}" \
  --young-modulus 70e9 \
  --poisson-ratio 0.33 \
  --thickness 1 \
  --plane-stress
"${pde_fsi}" \
  --fluid-checkpoint "${fluid_checkpoint}" \
  --solid-mesh "${solid_mesh}" \
  --output "${structure_double_vtk}" \
  --young-modulus 70e9 \
  --poisson-ratio 0.33 \
  --thickness 2 \
  --plane-stress

echo "[5/5] Contrat du VTK et invariance en épaisseur"
"${python_executable}" "${vtk_validator}" \
  "${structure_unit_vtk}" "${structure_double_vtk}"
