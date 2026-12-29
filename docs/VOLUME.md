# CFD et solide sur une section extrudée

`pde_flow3d` et `pde_elasticity3d` utilisent la même numérotation et le même
export VTK de prismes et d'hexaèdres. `pde_optimize_naca` peut aussi calculer
l'écoulement de chaque profil sur une couche. `pde_solve`, `pde_fsi`, le
rendu SFML et les reprises 2D conservent le code plan. Aucun fichier de
reprise n'est converti implicitement.

## Construire sans calculer

Utiliser `cmake --workflow --preset release` à la racine. Il construit les
applications et les programmes de test. L'exécution reste une étape distincte.

## Exemples pour un lancement volontaire

```powershell
.\build\release\pde_flow3d.exe --mesh naca0012.msh --layers 1 --mach 0.3 --threads 8 --steps 100 --vtk volume.vtk
.\build\release\pde_flow3d.exe --nx 16 --layers 6 --pulse --steps 20 --vtk impulsion.vtk
.\build\release\pde_elasticity3d.exe --cells 8 --layers 1 --vtk solide.vtk
```

L'entrée Gmsh est une **section** MSH 2.2 ou 4.1 ASCII de triangles ou de
quadrilatères convexes linéaires. L'extrusion droite découpe une profondeur
positive en couches uniformes. Pas de lecture de mailles 3D arbitraires.
La frontière de chaque côté doit posséder un nom physique. Pour la CFD,
`Airfoil` et `Wall` imposent une paroi sans glissement adiabatique,
`Farfield` un champ lointain, `Outlet` une extrapolation, `Inlet` l'état
amont, `SlipWall` et `Symmetry` une réflexion. Les deux plans extrêmes
sont des symétries. La vitesse normale initiale y est nulle dans la CLI.

### Options de pde_flow3d

| Paramètre | Valeur initiale et sens |
|---|---|
| `--mesh` ou `--nx` | Sans fichier, carré unité de 8 × 8 carrés scindés en triangles, champ lointain tout autour |
| `--layers`, `--depth` | 1 couche, profondeur 1 m |
| `--steps` | 1 pas complet SSP-RK2. Aucune hypothèse de convergence stationnaire |
| `--mach` | 0,3 selon +x, 1,225 kg/m³ et 101 325 Pa, air avec γ = 1,4, R = 287,05 et Pr = 0,72 |
| `--viscosity` | 1,8 × 10⁻⁵ Pa·s, 0 pour Euler |
| `--cfl` | 0,45, dans ]0, 1] |
| `--threads` | 0, choix du runtime OpenMP |
| `--pulse` | Désactivé. Ajoute une perturbation gaussienne de pression sur le carré |
| `--first-order` | Désactivé. Convection centrée par cellule sans reconstruction des traces |
| `--vtk` | Aucun fichier par défaut. Sortie explicite de la densité et de la vitesse |
| `--backend` | `cpu` par défaut, `cuda` ou `compare` avec la compilation CUDA |
| `--repeat` | 1 par défaut. Médiane des répétitions de chaque backend depuis le même état initial |

La sortie JSON donne les temps en secondes. Le temps physique est la somme
des pas. Les coefficients sont calculés sur l'ensemble des parois solides
avec une corde de référence de 1 m et la profondeur totale. Sur le carré sans
paroi ils valent zéro. Les temps de marche excluent notamment le maillage,
la préparation, les efforts et l'écriture. Le temps total du solveur inclut
la préparation du calcul et la restitution des champs.

Pour compiler avec CUDA, utiliser `cmake --workflow --preset cuda`.
En mode `compare`, la sortie VTK de la CFD représente le dernier champ CUDA.
Le [protocole de comparaison](BENCHMARK_VOLUME.md) décrit les mesures, le
contrôle numérique et les limites.

### Optimiser un profil sur une couche

Dans `pde_optimize_naca`, `--backend cpu` désigne le solveur plan historique.
Pour comparer CPU et GPU à schéma identique, choisir `volume-cpu` et `cuda`.
Ces deux modes extrudent chaque maillage sur une couche de profondeur unité
et activent le [limiteur stationnaire](NUMERICS.md#optimisation-sur-une-couche).
Le solveur `pde_flow3d` à nombre de pas fixé conserve son limiteur strict.

Chaque essai repart du champ amont uniforme. Le suivi vérifie le résidu et
la stabilité des efforts à intervalles réguliers. Sur GPU, ces mesures
entraînent une copie du champ vers le CPU. L'adjoint réutilise le dernier
état convergé et les flux de la couche. La résolution linéaire sur CPU
est le choix par défaut. Ajouter `--adjoint-backend cuda` pour activer le QR
sur la carte avec `--backend cuda --gradient-method adjoint`.
Les [commandes de lancement et
les résultats](SHAPE_OPTIMIZATION.md#choisir-le-calcul-cfd-de-chaque-forme)
concernent les profils NACA et les déformations libres.

### Portée des vérifications

Les programmes de test du groupe `volume` contiennent les contrôles de
géométrie, de flux, de conservation, de la composante z et du solide. Le
lancement est manuel avec `ctest --preset release -L volume` ou
`ctest --preset cuda -L volume`. Avec Gmsh, ces commandes incluent aussi
un contrôle du gradient sur un canal laminaire. La comparaison CPU/CUDA
porte sur le même opérateur volumique. Le solveur historique utilise une
reconstruction et un pas de temps différents.

Voir [les flux 3D](VOLUME_FLUX.md) et [l'élasticité](ELASTICITY3D.md).
