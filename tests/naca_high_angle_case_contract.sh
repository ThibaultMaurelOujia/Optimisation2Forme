#!/usr/bin/env bash
set -euo pipefail

test_directory="$(cd "$(dirname "$0")" && pwd)"
case_script="${test_directory}/../cases/naca_high_angle/run.sh"

# Le garde de bibliothèque empêche toute génération de maillage ou simulation.
source "${case_script}"

expected_fields=(
  pressure
  cp
  density
  mach
  speed
  schlieren
  schlieren-dark
  vorticity
)

expected_text="pressure, cp, density, mach, speed, schlieren, schlieren-dark, vorticity"
actual_text="$(pde_naca_high_angle_live_fields_text)"
if [[ "${actual_text}" != "${expected_text}" ]]; then
  echo "[ECHEC] liste des champs inattendue : ${actual_text}" >&2
  exit 1
fi

for field in "${expected_fields[@]}"; do
  if ! pde_naca_high_angle_live_field_is_supported "${field}"; then
    echo "[ECHEC] champ pris en charge refusé : ${field}" >&2
    exit 1
  fi
done

for field in temperature velocity Cp ""; do
  if pde_naca_high_angle_live_field_is_supported "${field}"; then
    echo "[ECHEC] champ non exposé accepté : ${field}" >&2
    exit 1
  fi
done

expected_solid_fields=(
  von-mises
  stress-xx
  stress-yy
  shear-stress
  strain-xx
  strain-yy
  shear-strain
  displacement
)
expected_solid_text="von-mises, stress-xx, stress-yy, shear-stress, strain-xx, strain-yy, shear-strain, displacement"
if [[ "$(pde_naca_high_angle_solid_fields_text)" != "${expected_solid_text}" ]]; then
  echo "[ECHEC] liste des champs structurels inattendue" >&2
  exit 1
fi
for field in "${expected_solid_fields[@]}"; do
  if ! pde_naca_high_angle_solid_field_is_supported "${field}"; then
    echo "[ECHEC] champ structurel pris en charge refusé : ${field}" >&2
    exit 1
  fi
done
for field in pressure stress shear ""; do
  if pde_naca_high_angle_solid_field_is_supported "${field}"; then
    echo "[ECHEC] champ structurel non exposé accepté : ${field}" >&2
    exit 1
  fi
done

set +e
error_message="$("${case_script}" 25 0.06 temperature 2>&1)"
exit_status=$?
set -e
if [[ ${exit_status} -eq 0 ]]; then
  echo "[ECHEC] le script complet a accepté un champ inconnu" >&2
  exit 1
fi
expected_error="Champ temps réel inconnu : temperature (attendu : ${expected_text})."
if [[ "${error_message}" != "${expected_error}" ]]; then
  echo "[ECHEC] message de rejet inattendu : ${error_message}" >&2
  exit 1
fi

echo "[OK] contrat des champs fluide et structure du cas NACA à forte incidence"
