# Consignes IA — physique

## Fichiers

- API : `include/pde/physics/compressible_flow.hpp`
- Implémentation : `src/physics/compressible_flow.cpp`
- Tests : conversions et consistance HLLC dans `tests/pde_tests.cpp`

## Invariants à préserver

- Ordre conservatif : `[rho, rho*u, rho*v, rho*E]`.
- `gamma > 1`, constante des gaz positive, densité et pression positives.
- Les flux reçoivent une normale unitaire ; ils ne multiplient pas par la
  longueur de face.
- HLLC doit retrouver exactement le flux physique pour deux états identiques.
- Tout repli de robustesse doit être local, déterministe et documenté.
- Une nouvelle condition limite reçoit un nom explicite, un test et une
  description dans `docs/NUMERICS.md`.
- Ne pas ajouter de plancher thermodynamique silencieux.

## Validation attendue

Une nouvelle loi d'état exige des tests d'aller-retour et de domaine de
validité. Une modification de solveur de Riemann exige au minimum consistance,
conservation, états supersoniques gauche/droite et cas de choc de référence.
