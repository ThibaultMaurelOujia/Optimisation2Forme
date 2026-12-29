# Dépendances tierces

## SFML

Le visualiseur temps réel optionnel utilise SFML 3 (`Graphics`, `Window` et
`System`). Le solveur numérique, les tests et les sorties VTK restent
utilisables sans cette dépendance en configurant
`-DPDE_ENABLE_LIVE_VIEWER=OFF`.

- version testée : 3.0.2 ;
- usage : fenêtre, événements et dessin de triangles/lignes uniquement ;
- justification : bibliothèque légère, multiplateforme, déjà éprouvée dans le
  prototype CFD historique ;
- licence : zlib/png, autorisant l'usage et la redistribution sous réserve de
  conserver son avis de licence ;
- projet : https://www.sfml-dev.org/

Le code SFML n'est ni copié ni modifié dans ce dépôt. Il est lié comme
dépendance externe et peut être installé localement sous `build/tools`.

## OpenMP

OpenMP parallélise les boucles CFD et le produit matrice-vecteur FEM.
Sous Windows, le projet utilise le [mode OpenMP LLVM de MSVC](https://learn.microsoft.com/en-us/cpp/build/reference/openmp-enable-openmp-2-0-support?view=msvc-170).
La DLL de développement provient de l'installation Visual Studio et sert
à l'exécution locale. Elle est exclue des fichiers versionnés et des livrables.
Sous macOS avec AppleClang, fournir `libomp`, par exemple via Homebrew.

## Gmsh — génération de maillage

Les sources sous `meshes/` sont interprétées par l'exécutable externe Gmsh.
Gmsh n'est pas lié à `pde_core`; le solveur lit uniquement les fichiers MSH
ASCII produits.

- versions testées : 4.15.2-git et 4.13.1 (Windows x64) ;
- usage : génération et contrôle des maillages de vérification ;
- licence : GNU GPL v2 ou ultérieure, avec options de licence commerciale ;
- projet : https://gmsh.info/

## NumPy — vérification uniquement

Les oracles Python de `verification/gradients/` utilisent NumPy pour la SVD,
les normes et les régressions d'ordre. NumPy n'est ni lié ni requis par
`pde_core`.

- version testée : 2.4.4 ;
- licence : BSD-3-Clause ;
- projet : https://numpy.org/

## Qhull — vérification uniquement

La campagne Delaunay appelle l'exécutable système `qdelaunay`. Qhull n'est pas
une dépendance du solveur C++ et aucune partie de son code n'est copiée.

- version testée : 8.0.2 (2020.2) ;
- licence : licence permissive Qhull ;
- projet : http://www.qhull.org/

## NVIDIA CUDA Toolkit — acoustique 3D optionnelle

Le backend GPU du sous-projet `acoustics3d` utilise le runtime CUDA lorsque le
projet est configuré avec `ACOUSTICS_CUDA=AUTO` ou `ON` et qu'un toolkit
compatible est installé. Cette configuration est indépendante de la CFD volumique.

- version minimale déclarée : 12.0 ;
- version testée : aucune dans l'environnement macOS actuel, dépourvu de
  `nvcc` et de GPU NVIDIA ;
- usage : allocations, transferts et noyaux FDTD structurés 3D ;
- justification : exécuter plusieurs dizaines de millions de voxels et de
  nombreux pas explicites avec accès mémoire coalescés ;
- licence : NVIDIA CUDA Toolkit End User License Agreement ;
- documentation : https://docs.nvidia.com/cuda/

Le toolkit n'est pas redistribué dans ce dépôt. Sa compilation et sa licence
doivent être vérifiées sur la future machine NVIDIA avant qualification.

## NVIDIA CUDA Toolkit pour les volumes CFD et FEM

Le préréglage optionnel `cuda` utilise NVCC et le runtime du toolkit
disponible localement, version minimale 11.7, version utilisée sous Windows
11.7.64. Ces composants permettent la compilation et l'exécution des noyaux
NVIDIA en mémoire GPU, fonctions absentes de la bibliothèque standard C++20.
Ils relèvent du NVIDIA CUDA Toolkit End User License Agreement.
Le dépôt ne fournit ni binaire du toolkit ni pilote. Les préréglages CPU
restent indépendants de cette dépendance.

Le solveur adjoint CUDA utilise également cuSPARSE et
[cuSOLVER 11.7](https://docs.nvidia.com/cuda/archive/11.7.0/cusolver/index.html)
du même toolkit, sous la même licence. La bibliothèque standard ne fournit
pas de QR creux sur GPU. Sous Windows, conserver le dossier `bin` du
toolkit dans `PATH` pour les DLL cuSOLVER, cuSPARSE et cuBLAS.
