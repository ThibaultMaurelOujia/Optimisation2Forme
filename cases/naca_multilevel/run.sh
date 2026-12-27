#!/usr/bin/env bash
set -euo pipefail

case_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${case_directory}/../.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage :
  ./cases/naca_multilevel/run.sh base [temps_final] [champ_fluide] [champ_structure]
  ./cases/naca_multilevel/run.sh high-angle [angle] [temps_final] [champ_fluide] [champ_structure]

Le premier lancement calcule sur r1, prolonge conservativement le checkpoint
sur r2, puis continue sur r2. Les lancements suivants reprennent directement
le checkpoint r2. La vue temps réel montre par défaut pression, flèches de
vitesse et von Mises P2. PDE_LIVE=0 désactive la fenêtre.

Temps et niveaux :
  PDE_COARSE_TIME=5e-3  fixe le temps physique de passage r1 -> r2
  temps_final           est le 2e argument de base, ou le 3e de high-angle
  PDE_FRESH_START=1     force le recalcul r1 même si un checkpoint r2 existe
  PDE_MAXIMUM_STEPS=n   fixe seulement le plafond de sécurité des pas adaptatifs
  PDE_CHECKPOINT_RECORD_DIRECTORY=<dossier> change le dossier persistant des records

Les niveaux validés sont volontairement r1 (grossier) et r2 (fin), soit un
pas divisé par deux et environ quatre fois plus de cellules en 2D.
EOF
  exit 0
fi

variant="${1:-base}"
case "${variant}" in
  base)
    angle_of_attack=0
    final_time="${2:-0.06}"
    live_field="${3:-pressure}"
    solid_live_field="${4:-von-mises}"
    case_prefix="${PDE_MULTILEVEL_DIRECTORY:-/private/tmp}/pde-naca-multilevel-base"
    ;;
  high-angle)
    angle_of_attack="${2:-25}"
    final_time="${3:-0.06}"
    live_field="${4:-pressure}"
    solid_live_field="${5:-von-mises}"
    angle_slug="${angle_of_attack//./p}"
    case_prefix="${PDE_MULTILEVEL_DIRECTORY:-/private/tmp}/pde-naca-multilevel-high-angle-a${angle_slug}"
    ;;
  *)
    echo "Le premier argument doit être base ou high-angle." >&2
    exit 2
    ;;
esac

case "${live_field}" in
  pressure|cp|density|mach|speed|schlieren|schlieren-dark|vorticity) ;;
  *)
    echo "Champ fluide inconnu : ${live_field}." >&2
    exit 1
    ;;
esac
case "${solid_live_field}" in
  von-mises|stress-xx|stress-yy|shear-stress|strain-xx|strain-yy|shear-strain|displacement) ;;
  *)
    echo "Champ structurel inconnu : ${solid_live_field}." >&2
    exit 1
    ;;
esac

reynolds="${PDE_REYNOLDS:-20000}"
mach="${PDE_MACH:-0.15}"
startup_time="${PDE_STARTUP_TIME:-0}"
sgs_model="${PDE_SGS_MODEL:-none}"
coarse_time="${PDE_COARSE_TIME:-0.003}"
checkpoint_every="${PDE_CHECKPOINT_EVERY:-500}"
maximum_steps="${PDE_MAXIMUM_STEPS:-500000}"
live_enabled="${PDE_LIVE:-1}"
live_structure="${PDE_LIVE_STRUCTURE:-${live_enabled}}"
live_vectors="${PDE_LIVE_VECTORS:-1}"
live_hold="${PDE_LIVE_HOLD:-1}"
live_every="${PDE_LIVE_EVERY:-100}"
fresh_start="${PDE_FRESH_START:-0}"
retransfer="${PDE_RETRANSFER:-0}"
solid_young_modulus="${PDE_SOLID_YOUNG_MODULUS:-70e9}"
solid_poisson_ratio="${PDE_SOLID_POISSON_RATIO:-0.33}"
solid_thickness="${PDE_SOLID_THICKNESS:-1}"
solid_plane_model="${PDE_SOLID_PLANE_MODEL:-stress}"
solid_cg_relative_tolerance="${PDE_SOLID_CG_RELATIVE_TOLERANCE:-1e-9}"
solid_cg_absolute_tolerance="${PDE_SOLID_CG_ABSOLUTE_TOLERANCE:-0}"
solid_cg_maximum_iterations="${PDE_SOLID_CG_MAXIMUM_ITERATIONS:-10000}"

for boolean_value in "${live_enabled}" "${live_structure}" "${live_vectors}" \
  "${live_hold}" "${fresh_start}" "${retransfer}"; do
  if [[ "${boolean_value}" != "0" && "${boolean_value}" != "1" ]]; then
    echo "Les options booléennes PDE_* doivent valoir 0 ou 1." >&2
    exit 1
  fi
done
if [[ "${live_structure}" == "1" && "${live_enabled}" != "1" ]]; then
  echo "PDE_LIVE_STRUCTURE=1 exige PDE_LIVE=1." >&2
  exit 1
fi
if [[ "${sgs_model}" != "none" && "${sgs_model}" != "vreman" ]]; then
  echo "PDE_SGS_MODEL doit valoir none ou vreman." >&2
  exit 1
fi
if [[ "${solid_plane_model}" != "stress" && "${solid_plane_model}" != "strain" ]]; then
  echo "PDE_SOLID_PLANE_MODEL doit valoir stress ou strain." >&2
  exit 1
fi

solver="${project_root}/build/release/pde_solve"
transfer_tool="${project_root}/build/release/pde_transfer_checkpoint"
if [[ ! -x "${solver}" || ! -x "${transfer_tool}" ]]; then
  echo "Compilez d'abord le preset Release : cmake --preset release && cmake --build --preset release" >&2
  exit 1
fi

"${case_directory}/generate_meshes.sh" "${variant}" "${angle_of_attack}"

coarse_mesh="${case_prefix}-coarse-r1-fluid.msh"
fine_mesh="${case_prefix}-fine-r2-fluid.msh"
fine_solid_mesh="${case_prefix}-fine-r2-solid.msh"
reynolds_slug="${reynolds//./p}"
mach_slug="${mach//./p}"
startup_slug="${startup_time//./p}"
state_prefix="${case_prefix}-re${reynolds_slug}-m${mach_slug}-s${startup_slug}-sgs${sgs_model}"
checkpoint_record_directory="${PDE_CHECKPOINT_RECORD_DIRECTORY:-${project_root}/saved_checkpoints}"
mkdir -p "${checkpoint_record_directory}"
record_prefix="${checkpoint_record_directory}/${state_prefix##*/}"
coarse_checkpoint="${state_prefix}-coarse-r1.pdechk"
fine_checkpoint="${state_prefix}-fine-r2.pdechk"
coarse_checkpoint_record="${record_prefix}-coarse-r1-furthest.pdechk"
fine_checkpoint_record="${record_prefix}-fine-r2-furthest.pdechk"
coarse_vtk="${state_prefix}-coarse-r1.vtk"
fine_vtk="${state_prefix}-fine-r2.vtk"
fine_solid_vtk="${state_prefix}-fine-r2-solid.vtk"

need_transfer=0
if [[ ! -f "${fine_checkpoint}" || "${fresh_start}" == "1" || "${retransfer}" == "1" ]]; then
  need_transfer=1
fi

if [[ "${need_transfer}" == "1" ]]; then
  coarse_arguments=(
    --mesh "${coarse_mesh}"
    --time "${coarse_time}"
    --maximum-steps "${maximum_steps}"
    --checkpoint "${coarse_checkpoint}"
    --checkpoint-record "${coarse_checkpoint_record}"
    --checkpoint-every "${checkpoint_every}"
    --output "${coarse_vtk}"
    --report-forces
  )
  if [[ -f "${coarse_checkpoint}" && "${fresh_start}" != "1" ]]; then
    coarse_arguments+=(--restart "${coarse_checkpoint}")
  else
    coarse_arguments+=(
      --mach "${mach}"
      --flow-angle 0
      --reynolds "${reynolds}"
      --reference-length 1
      --startup-time "${startup_time}"
      --cfl 0.35
      --sgs-model "${sgs_model}"
    )
  fi
  echo "Étape 1/2 : calcul rapide sur le maillage grossier r1 jusqu'à t=${coarse_time}."
  "${solver}" "${coarse_arguments[@]}"

  echo "Prolongement conservatif r1 -> r2."
  "${transfer_tool}" --input "${coarse_checkpoint}" --mesh "${fine_mesh}" \
    --output "${fine_checkpoint}"
else
  echo "Checkpoint fin existant réutilisé : ${fine_checkpoint}"
fi

fine_arguments=(
  --mesh "${fine_mesh}"
  --restart "${fine_checkpoint}"
  --time "${final_time}"
  --maximum-steps "${maximum_steps}"
  --checkpoint "${fine_checkpoint}"
  --checkpoint-record "${fine_checkpoint_record}"
  --checkpoint-every "${checkpoint_every}"
  --output "${fine_vtk}"
  --report-forces
)
if [[ "${live_enabled}" == "1" ]]; then
  fine_arguments+=(
    --live
    --live-field "${live_field}"
    --live-every "${live_every}"
  )
  if [[ "${live_vectors}" != "1" ]]; then
    fine_arguments+=(--live-no-vectors)
  fi
  if [[ "${live_hold}" != "1" ]]; then
    fine_arguments+=(--live-no-hold)
  fi
  if [[ "${live_structure}" == "1" ]]; then
    fine_arguments+=(
      --live-solid-mesh "${fine_solid_mesh}"
      --live-solid-output "${fine_solid_vtk}"
      --live-solid-young-modulus "${solid_young_modulus}"
      --live-solid-poisson-ratio "${solid_poisson_ratio}"
      --live-solid-thickness "${solid_thickness}"
      --live-solid-field "${solid_live_field}"
      --live-solid-cg-relative-tolerance "${solid_cg_relative_tolerance}"
      --live-solid-cg-absolute-tolerance "${solid_cg_absolute_tolerance}"
      --live-solid-cg-maximum-iterations "${solid_cg_maximum_iterations}"
    )
    if [[ "${solid_plane_model}" == "strain" ]]; then
      fine_arguments+=(--live-solid-plane-strain)
    else
      fine_arguments+=(--live-solid-plane-stress)
    fi
  fi
fi

echo "Étape 2/2 : continuation sur le maillage fin r2 jusqu'à t=${final_time}."
"${solver}" "${fine_arguments[@]}"

echo "Résultats :"
echo "  fluide fin : ${fine_vtk}"
echo "  checkpoint : ${fine_checkpoint}"
if [[ "${live_structure}" == "1" ]]; then
  echo "  structure P2 : ${fine_solid_vtk}"
fi
