#!/usr/bin/env bash
set -euo pipefail

case_directory="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${case_directory}/../.." && pwd)"

angle_of_attack="${1:-25}"
final_time="${2:-0.06}"
fluid_field="${3:-pressure}"
structural_field="${4:-von-mises}"
vector_display="${5:-vectors}"

case "${vector_display}" in
  vectors|arrows)
    live_vectors=1
    ;;
  no-vectors|no-arrows)
    live_vectors=0
    ;;
  *)
    echo "Le cinquième argument doit être vectors ou no-vectors." >&2
    exit 2
    ;;
esac

export PDE_LIVE=1
export PDE_LIVE_STRUCTURE=1
export PDE_LIVE_VECTORS="${live_vectors}"
export PDE_LIVE_SOLID_FIELD="${structural_field}"

exec "${project_root}/cases/naca_high_angle/run.sh" \
  "${angle_of_attack}" "${final_time}" "${fluid_field}"
