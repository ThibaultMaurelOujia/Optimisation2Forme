# Acoustique 3D structurée

`acoustics3d` est un sous-projet autonome consacré à la propagation acoustique
linéaire dans une pièce. Il emploie une grille cartésienne dense et un stencil
FDTD local, plus adaptés à ce problème qu'une topologie non structurée et ses
indirections. Le solveur CFD/FEM généraliste de la racine reste inchangé et
conserve ses propres usages.

Le premier jalon fournit un oracle CPU en double, une géométrie voxelisée, des
parois résistives constantes, une source impulsionnelle, des microphones et
des sorties CSV/VTK. Le backend CUDA est optionnel : son code peut être écrit
sur une machine sans CUDA, mais il ne sera considéré comme qualifié qu'après
compilation et comparaison sur une machine NVIDIA.

## Ce que le modèle représente actuellement

- l'équation d'onde acoustique linéaire 3D, sans écoulement moyen ;
- une pression acoustique scalaire aux centres d'une grille structurée ;
- un schéma centré d'ordre nominal deux en espace et en temps ;
- des parois rigides ou à impédance réelle, positive et constante ;
- des boîtes solides voxelisées pour préparer lit, matelas et tête de lit ;
- des rectangles de matériau sur les murs pour préparer tapis, fenêtre ou
  rideau supposé plaqué ;
- une source de Ricker, un ou plusieurs microphones, une trace CSV et un champ
  final VTK ;
- une estimation large bande du RT60 par intégration de Schroeder.

Ce jalon ne sait pas encore reproduire une absorption dépendante de la
fréquence, la phase d'une impédance complexe, un rideau séparé du mur par une
lame d'air, une ouverture radiative ou un couloir terminé par PML, les bandes
de tiers d'octave, la diffraction sub-voxel ni une chambre réelle calibrée.
Voir [STATUS.md](STATUS.md).

## Choix de résolution

Avec `c = 343,2 m/s`, la longueur d'onde à 2 kHz vaut environ `17,16 cm` :

| pas | points par longueur d'onde à 2 kHz | usage conseillé |
|---:|---:|---|
| `2 cm` | `8,58` | aperçu et mise au point, pas une référence finale |
| `1 cm` | `17,16` | première résolution de production à confronter au raffinement |
| `0,5 cm` | `34,32` | contrôle local coûteux de dispersion/convergence |

Le nombre de points par longueur d'onde est un indicateur, pas une preuve. Les
comparaisons de réverbération devront couvrir plusieurs mesures, positions
de source et de réception, et au moins deux pas de grille.

Pour une pièce de `4 × 3 × 2,5 m`, le volume contient `3,75 millions` de
cellules à `2 cm` et `30 millions` à `1 cm`. L'oracle CPU conserve deux champs
de pression en double, auxquels s'ajoutent topologie et sorties. Les grands cas
sont donc destinés au backend GPU après sa qualification.

## Compiler et tester le sous-projet

Depuis le dossier `acoustics3d` :

```sh
cmake --preset debug -DACOUSTICS_CUDA=OFF
cmake --build --preset debug
ctest --preset debug --output-on-failure
```

Puis en Release :

```sh
cmake --preset release -DACOUSTICS_CUDA=OFF
cmake --build --preset release
ctest --preset release --output-on-failure
```

Et pour ASan/UBSan sur l'oracle séquentiel :

```sh
cmake --preset sanitizers
cmake --build --preset sanitizers
ctest --preset sanitizers --output-on-failure
```

Ces commandes sont autonomes : elles ne configurent pas le solveur CFD/FEM de
la racine. Si le compilateur Apple est indisponible mais qu'un GCC Homebrew est
installé, un dossier séparé peut être créé explicitement :

```sh
cmake -S . -B build/gcc-debug -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_COMPILER=/opt/homebrew/bin/g++-15 \
  -DACOUSTICS_CUDA=OFF
cmake --build build/gcc-debug
ctest --test-dir build/gcc-debug --output-on-failure
```

## CUDA

Sur une machine possédant CUDA Toolkit `>= 12.0` et un compilateur hôte pris
en charge par cette version :

```sh
cmake --preset cuda-release
cmake --build --preset cuda-release
ctest --preset cuda-release --output-on-failure
```

`ACOUSTICS_CUDA=AUTO` active CUDA seulement si `nvcc` est trouvé.
`ACOUSTICS_CUDA=ON` impose sa présence et doit échouer clairement sinon.
`ACOUSTICS_CUDA=OFF` construit uniquement l'oracle CPU. La présence d'un
fichier `.cu` ou la réussite de la configuration ne remplacent pas les tests
CPU/GPU et Compute Sanitizer décrits dans
[docs/VALIDATION.md](docs/VALIDATION.md).

## Lancer un cas

Le lancement sans argument est volontairement un petit smoke de `0,03 s`, pas
une chambre réaliste :

```sh
./build/release/pde_acoustics
```

Un premier domaine rectangulaire de chambre à `2 cm` peut être lancé ainsi :

```sh
./build/release/pde_acoustics \
  --room 4,3,2.5 \
  --spacing 0.02 \
  --duration 2.0 \
  --frequency 2000 \
  --source 1,1.5,1.2 \
  --receiver 3,1.5,1.2 \
  --wall-absorption 0.15 \
  --backend auto \
  --csv /private/tmp/bedroom-trace.csv \
  --vtk /private/tmp/bedroom-pressure.vtk
```

Cette commande est coûteuse et ne contient encore ni lit, ni tapis, ni
fenêtre, ni rideau : la CLI active construit seulement une boîte rectangulaire
avec la même absorption résistive sur les six parois. Elle sert à mesurer les
modes et la performance du socle. Une production à `1 cm` comporte huit fois
plus de cellules que le même domaine à `2 cm`.

Les options principales sont :

- `--room L,W,H`, ou séparément `--length`, `--width`, `--height` ;
- `--spacing`, `--duration`, `--cfl` ;
- `--frequency`, `--source X,Y,Z`, `--source-amplitude` ;
- `--receiver X,Y,Z`, répétable pour plusieurs microphones ;
- `--wall-absorption A`, avec `A` dans `[0,1]` ;
- `--backend auto|cpu|cuda` et `--cuda-device N` ;
- `--csv PATH`, `--vtk PATH` ou `--no-vtk`.

`--backend auto` choisit CUDA uniquement si le binaire l'intègre et si un GPU
utilisable est détecté ; sinon il annonce le CPU. `--backend cuda` échoue au
lieu de revenir silencieusement au CPU. La CLI rapporte grille, pas effectifs,
CFL, `dt`, nombre de pas, points par longueur d'onde et estimation minimale de
mémoire avant de calculer.

Les sorties actives sont :

- une trace de pression par microphone au format CSV ;
- un champ final de pression et le masque air/solide au format VTK ;
- à terme, les courbes par tiers d'octave et les diagnostics de convergence.

## Pourquoi un sous-projet spécialisé

Une grille cartésienne permet un adressage direct, un parcours contigu selon
`x` et un stencil à six voisins sans CSR volumique. Cela réduit les lectures
d'indices et convient aux noyaux CUDA. La généralité est conservée au niveau
de la scène et des lois de bord, pas en imposant l'infrastructure non
structurée du solveur CFD à un problème régulier.

## Documentation

- [README_IA.md](README_IA.md) : reprise du travail sans contexte ;
- [STATUS.md](STATUS.md) : capacités et limites réelles ;
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) : couches et stockage ;
- [docs/NUMERICS.md](docs/NUMERICS.md) : équations et discrétisation ;
- [docs/VALIDATION.md](docs/VALIDATION.md) : preuves et campagne chambre ;
- [docs/ROADMAP.md](docs/ROADMAP.md) : ordre des prochains jalons ;
- [Exemple fictif de voxelisation](cases/bedroom/EXAMPLE.md). Les scènes et
  les relevés privés restent hors du dépôt public.
