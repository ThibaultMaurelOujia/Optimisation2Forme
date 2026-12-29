# Compiler et tester sous Windows

## Compilation native

Installer CMake 3.25 ou plus récent et les outils C++ x64 de Visual Studio
2022 avec le SDK Windows. Installer Git pour Windows avec Git Bash et Python 3
pour les tests d'intégration. Depuis PowerShell, à la racine du dépôt, utiliser
les mêmes commandes que sous macOS ou Linux.

```powershell
cmake --workflow --preset release
cmake --workflow --preset debug
```

Le premier appel construit `build/release` et le second `build/debug`.
Chacun fournit `pde_solve.exe`, `pde_mesh_quality.exe`, `pde_fsi.exe`,
`pde_transfer_checkpoint.exe` et `pde_optimize_naca.exe`. Aucune simulation
ne démarre à la compilation. Pour régler le nombre de tâches, séparer
`cmake --preset release` et `cmake --build --preset release --parallel 4`.
Le solveur utilise sa propre option `--threads`.

## Dépendances

Le même projet CMake détecte le système et le compilateur. MSVC utilise
[OpenMP LLVM](https://learn.microsoft.com/en-us/cpp/build/reference/openmp-enable-openmp-2-0-support?view=msvc-170)
pour les indices non signés et les réductions `min`. La DLL de développement
fournie par Visual Studio est copiée localement avec les DLL SFML. Conserver
la DLL OpenMP pour un usage local sur cette installation de développement.

Les préréglages recherchent d'abord les bibliothèques et outils disponibles.
Sous Windows x64 avec MSVC, si un paquet manque, CMake vérifie l'empreinte
SHA-256 de son archive avant extraction dans `build/tools`.

- [SFML 3.0.2 pour Visual Studio 2022](https://www.sfml-dev.org/download/sfml/3.0.2/)
  fournit Graphics, Window et System sous `build/tools/SFML-3.0.2`.
- [Gmsh 4.13.1](https://gmsh.info/bin/Windows/gmsh-4.13.1-Windows64.zip)
  fournit `build/tools/gmsh-4.13.1-Windows64/gmsh.exe`. L'optimiseur utilise
  le chemin détecté et accepte un autre exécutable avec `--gmsh`.

Pour travailler hors ligne avec ses propres installations, utiliser
`cmake --preset release -DPDE_FETCH_MISSING_TOOLS=OFF` puis
`cmake --build --preset release`. Ajouter si nécessaire
`-DCMAKE_PREFIX_PATH=D:/libs/SFML` et
`-DPDE_GMSH_EXECUTABLE=D:/outils/gmsh.exe` à la configuration.
OpenMP et SFML sont requis par défaut. Sans Gmsh, les tests qui l'utilisent
ne sont pas enregistrés et l'optimisation NACA nécessite un chemin explicite.

## Suivi du profil libre

Depuis la racine, `py tools/run_free_form.py --dry-run` vérifie la commande.
Sans `--dry-run`, le solveur Release démarre avec la fenêtre Tkinter.
Le [mode libre](SHAPE_OPTIMIZATION.md#déformation-libre) conserve le profil NACA
comme référence et déplace indépendamment les deux côtés du contour.

## Vérification sans optimisation

```powershell
ctest --preset release -E '^pde_naca_optimization_integration_tests$'
ctest --preset debug -E '^pde_naca_optimization_integration_tests$'
.\build\release\pde_solve.exe --threads 8 --nx 64 --ny 48 --time 0.00024 --mach 0.2 --viscosity 1.8e-5 --sgs-model vreman --live --live-field density --live-every 1 --live-no-hold --output build/carre.vtk
```

Avec Gmsh, Git Bash et Python, CTest recense 27 tests. Le filtre ci-dessus
en exécute 26 et laisse de côté le pas d'optimisation sur un profil.
L'exemple graphique affiche le calcul sur un carré. Le programme indique le
nombre de threads et le nombre d'images affichées. Les paramètres du
[profil droit de référence](SHAPE_OPTIMIZATION.md#profil-droit-de-référence)
sont distincts du cas à forte incidence.

## Variante Linux avec WSL2

Pour compiler dans un environnement Linux, installer Ubuntu 24.04 dans WSL2.
Gmsh, CMake et le compilateur doivent être installés
dans Ubuntu. Ce parcours utilise le CPU et OpenMP.

## Installer les outils

Dans PowerShell en administrateur :

```powershell
wsl --install -d Ubuntu-24.04
```

Ouvrir ensuite Ubuntu. Cloner le dépôt dans un dossier du système de fichiers
Linux, par exemple sous `~/src`, pour limiter le coût des accès aux maillages
et journaux pendant le calcul.

```sh
sudo apt update
sudo apt install build-essential cmake ninja-build gmsh python3 git
mkdir -p ~/src
cd ~/src
git clone https://github.com/ThibaultMaurelOujia/Optimisation2Forme.git
cd Optimisation2Forme
cmake --preset release -DPDE_ENABLE_LIVE_VIEWER=OFF
cmake --build --preset release --parallel
ctest --preset release -E '^pde_naca_optimization_integration_tests$'
```

L'option de compilation désactive le visualiseur SFML. Les sorties VTK
restent disponibles et peuvent être ouvertes dans ParaView sous Windows.
Voir [l'installation de WSL](https://learn.microsoft.com/fr-fr/windows/wsl/install)
et [l'accès aux fichiers entre Windows et Linux](https://learn.microsoft.com/fr-fr/windows/wsl/filesystems).

## Optimiser un profil

```sh
run_dir="$(mktemp -d)/run"
OMP_NUM_THREADS=4 ./build/release/pde_optimize_naca \
  --work-directory "$run_dir" \
  --gradient-method adjoint \
  --geometry meshes/naca2412_multiblock.geo --initial-m 0 --initial-p 0.4 --initial-t 0.12 \
  --angle-of-attack 0 --mach 0.3 --viscosity 1.8e-5 \
  --resolution 0.5 \
  --target-lift 0.2 \
  --max-steps 160000 \
  --max-iterations 5
```

`--resolution 0.5` sélectionne le niveau de maillage léger. Chaque forme doit
converger en stationnaire avant que l'objectif soit accepté. Suivre
`evaluations.csv` et les historiques stationnaires dans `$run_dir`. L'adjoint
ajoute `adjoint.csv`. Le profil et les sensibilités finaux figurent dans
`result.csv` si l'optimiseur termine avec un résultat. Le code retour `3`
signale un arrêt sans convergence de l'optimiseur, par exemple après les cinq
itérations demandées. Pour vérifier le gradient, reproduire le calcul avec
`--gradient-method finite-difference` et un autre dossier de travail. Les
limites de la validation sur un profil et un essai du gradient initial sont
décrits dans [la documentation de l'optimiseur](SHAPE_OPTIMIZATION.md).

Les fichiers et sorties s'ouvrent dans l'Explorateur avec `explorer.exe .`
depuis le dossier voulu dans Ubuntu. Le sous-projet [acoustique](../acoustics3d/README.md)
se compile séparément. Son chemin CUDA requiert une configuration NVIDIA et
une validation CPU/GPU indépendantes.

## Reprendre les modifications depuis Windows

Une branche locale permet d'isoler les changements de paramètres et de code.

```sh
git switch -c optimisation-windows
git status --short
```

Le [prototype historique](https://github.com/ThibaultMaurelOujia/Optimisation2Forme/tree/438f5cd30956ccb93b539326a6458d7cb89b6ebc)
reste accessible dans l'historique du même dépôt.

## Volumes sur GPU NVIDIA

Depuis le terminal PowerShell habituel, compiler avec
`cmake --workflow --preset cuda`. Cette configuration utilise CMake
FindCUDAToolkit, le compilateur C++ hôte, NVCC et le runtime dynamique
du toolkit installé. Le préréglage conserve OpenMP, SFML et Gmsh.
Le projet appelle NVCC directement pour les deux objets CUDA. Il n'exige
pas l'installation des extensions Visual Studio NVIDIA.

Le premier matériel utilisé est une RTX 2070, architecture 75, avec le
toolkit 11.7.64. Pour une autre architecture prise en charge par le toolkit,
configurer par exemple avec `cmake --preset cuda -DPDE_CUDA_ARCH=86`
puis construire via `cmake --build --preset cuda`. Une demande CUDA sans SDK
échoue à la configuration. Les préréglages CPU usuels n'ont pas cette dépendance.
Les applications et la DLL de développement du runtime se trouvent sous
`build/cuda`. Voir le [protocole de comparaison](BENCHMARK_VOLUME.md).
