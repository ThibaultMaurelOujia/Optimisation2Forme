# Compiler et optimiser sous Windows avec WSL2

L'optimiseur lance Gmsh avec les API de processus POSIX. Sous Windows, utiliser
Ubuntu 24.04 dans WSL2. Gmsh, CMake et le compilateur doivent être installés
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
ctest --preset release --output-on-failure -R 'adjoint|optimization|gmsh_naca'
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
