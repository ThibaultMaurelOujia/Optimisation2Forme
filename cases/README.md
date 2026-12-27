# Cas reproductibles

Les dossiers de `cases/` assemblent des fonctionnalités déjà présentes dans
le noyau sans transformer une image en preuve numérique. Chaque cas décrit
explicitement son objectif, ses réglages, son coût et ses limites.

- `naca_high_angle/` : démonstrateur visuel à forte incidence, rotation finale
  du profil à `-alpha` et courant horizontal gauche→droite, avec les huit champs du
  visualiseur (`pressure`, `cp`, `density`, `mach`, `speed`, deux Schlieren et
  `vorticity`) et reprise par checkpoint.
- `naca_structure/` : génération Gmsh de l'intérieur solide NACA conforme au
  profil fluide, pour la référence et la forte incidence, avec les groupes
  `Structure`, `Interface` et `Clamp`, puis couplage statique CFD → FEM depuis
  un checkpoint avec pression ambiante soustraite par défaut.
- `naca_multilevel/` : r1 rapide et r2 quatre fois plus volumineux pour les deux
  géométries, audit fluide/structure, prolongement conservatif d'ordre deux du
  checkpoint et continuation r2 avec vue fluide–structure P2 optionnelle.

Les maillages et solutions générés restent sous `/private/tmp/pde-*` et ne
sont jamais versionnés.
