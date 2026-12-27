# Feuille de route

La roadmap est ordonnée par preuves, pas par nombre de fonctionnalités.

## Jalon 0 — fondation reproductible — actif

- C++20, CMake, presets Debug/Release/sanitizers ;
- maillage compact et import Gmsh ;
- champs SoA, tests unitaires et sortie VTK ;
- documentation et limites synchronisées.

## Jalon 1 — Euler 2D vérifié

- cas périodiques et mesure de réflexion des conditions caractéristiques ;
- vortex isentropique avec ordre observé ≥ 1,8 ;
- Sod/Lax et choc oblique ;
- intégration des forces, convergence stationnaire, qualification de la
  famille multibloc de type C et cas NACA inviscide publié ;
- métriques de conservation et résidus exportés.

## Jalon 2 — Navier–Stokes laminaire 2D vérifié

- viscosité de Sutherland et conductivité cohérente ;
- parois adiabatiques/isothermes et traitement non orthogonal ;
- Couette, Poiseuille, conduction et couche limite ;
- pas local, convergence stationnaire et qualification de la reprise sur cas
  laminaires de référence.

## Jalon 3 — performance CPU

- benchmark canonique et profil mémoire ;
- réordonnancement de maillage, SIMD et parallélisme partagé ;
- comparaison SoA/AoSoA ;
- partitionnement MPI et halo seulement après déterminisme multi-thread.

## Jalon 4 — premier contrat EDP général

- advection-diffusion-réaction scalaire ;
- sources explicites puis raides IMEX ;
- conditions initiales/limites configurées sans chaînes dans les boucles ;
- cas manufacturés automatisés.

## Jalon 5 — backend FEM — socle actif, qualification ouverte

- actif : assemblage CSR déterministe, Dirichlet symétrique et CG-Jacobi ;
- actif : élasticité linéaire 2D sur triangles P2 à six nœuds, en contraintes
  ou déformations planes, avec P1 oracle et quadrature vérifiée ;
- vérifié : solution manufacturée lisse, ordres L2 déplacement/déformation
  proches de `3/2` sur quatre raffinements ;
- à vérifier : erreur d'énergie, cantilever et contraintes de référence ;
- à étendre en priorité : géométrie isoparamétrique P2 à arêtes courbes et
  campagne séparée de quadrature/convergence ;
- ensuite : continuum 3D quadratique et coque Reissner–Mindlin sans
  verrouillage pour flexion/torsion d'aile ; une poutre de Timoshenko reste un
  modèle réduit de comparaison ;
- à étendre aussi : chargements génériques, Poisson 2D, éléments
  quadrilatéraux, masse et dynamique ;
- espaces, quadratures, algèbre et contraintes restent séparés du backend
  volumes finis.

## Jalon 6 — interaction fluide–structure — socle statique actif

- actif : maillages NACA fluide/solide conformes r1/r2, charges par face issues
  du flux CFD, transfert P2 conservatif et résolution statique à sens unique ;
- à vérifier : benchmarks de transfert et de structure indépendants du NACA,
  sensibilité aux raffinements et condition de support physiquement pertinente ;
- à construire : transfert de déplacement, mouvement de maillage ALE,
  relaxation et critère de convergence d'interface ;
- ensuite seulement : couplage bidirectionnel instationnaire, matrice de masse
  structurelle et benchmarks FSI publiés.

## Jalon 7 — méthodes et physiques avancées

- DG d'ordre élevé, adaptation de maillage et multi-domaines ;
- chimie/réactions multi-espèces ;
- turbulence RANS/LES après DNS/cas laminaires maîtrisés ;
- cinétique ou réaction nucléaire avec modèles validés et solveurs raides ;
- qualification de l'adjoint stationnaire NACA par convergence du calcul
  direct, contrôle de gradient et comparaison sur plusieurs maillages.

Vreman est vérifié algébriquement en 2D et le gradient adjoint stationnaire
est vérifié sur un canal laminaire convergé. La qualification d'un optimum
NACA/NS reste à faire. De
même, le patch FEM et le smoke `pde_fsi` ne franchissent pas les barrières de
qualification des jalons 5 et 6. Leur présence évite de confondre une API ou un
smoke intégré avec une capacité physique validée.

Chaque jalon possède une barrière de sortie dans `STATUS.md`. Une ligne de
roadmap n'est jamais présentée comme une capacité active.
