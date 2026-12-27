# README IA — acoustique 3D

## Mission courante

Stabiliser et vérifier le socle FDTD 3D structuré avant de calibrer une chambre
réelle. La priorité est l'oracle CPU, la dispersion, les modes propres, la
passivité des bords et la parité CPU/CUDA. Le mobilier détaillé et l'analyse
de la réverbération haute fréquence viennent après ces preuves.

## Ordre de lecture

1. `../AGENTS.md`
2. `AGENTS.md`
3. `README.md`
4. `STATUS.md`
5. `docs/NUMERICS.md`
6. `docs/ARCHITECTURE.md`
7. `docs/VALIDATION.md`
8. `docs/ROADMAP.md`
9. `cases/bedroom/EXAMPLE.md` pour le préprocesseur autonome

## Protocole de reprise après perte de contexte

### 1. Établir l'état réel

1. Vérifier `pwd` et travailler depuis `acoustics3d` pour ses presets.
2. Lire intégralement les documents ci-dessus.
3. À la racine Git, exécuter `git status --short --branch` si l'outil est
   disponible. Ne jamais écraser des modifications inconnues.
4. Lister les fichiers hors `build/`, repérer les éventuelles consignes plus
   locales et vérifier les écarts avec `STATUS.md`.
5. Traiter `STATUS.md` comme la borne supérieure des capacités prouvées. Une
   ligne de roadmap ou un code CUDA non exécuté ne prouve rien.

La machine de développement utilise désormais les Command Line Tools Apple
autonomes, sans l'application Xcode. Si cette chaîne disparaît après une mise
à jour macOS, consigner exactement le blocage au lieu de contourner ou de
réinstaller silencieusement Xcode.

### 2. Rétablir la baseline CPU

```sh
cmake --preset debug -DACOUSTICS_CUDA=OFF
cmake --build --preset debug
ctest --preset debug --output-on-failure

cmake --preset release -DACOUSTICS_CUDA=OFF
cmake --build --preset release
ctest --preset release --output-on-failure

cmake --preset sanitizers
cmake --build --preset sanitizers
ctest --preset sanitizers --output-on-failure
```

Conserver aussi une baseline séquentielle en désactivant OpenMP :

```sh
cmake -S . -B build/sequential -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DACOUSTICS_CUDA=OFF \
  -DACOUSTICS_ENABLE_OPENMP=OFF
cmake --build build/sequential
ctest --test-dir build/sequential --output-on-failure
```

### 3. Borner le changement

Choisir un seul composant principal :

- `types` : grille, unités, indices et localisation ;
- `materials` : impédances et conversions documentées ;
- `scene` : voxelisation, murs, patches et topologie préparée ;
- `solver_cpu` : oracle FDTD et stabilité ;
- `solver_cuda` : backend accéléré conforme à l'oracle ;
- `source` : signaux d'excitation ;
- `analysis` : réponse impulsionnelle et métriques ;
- `io` : sorties CSV/VTK ;
- `app` : orchestration CLI, sans formule cachée ;
- `tests` ou documentation.

Écrire avant le code le critère de réussite : identité exacte, erreur modale,
ordre observé, dissipation passive, tolérance CPU/GPU ou performance mesurée.

### 4. Implémenter et vérifier

- Garder les champs volumiques denses et contigus, avec `x` comme indice
  interne. Ne pas introduire un CSR pour le stencil régulier.
- Préparer géométrie et matériaux avant la boucle temporelle.
- Préserver le chemin CPU en double et ses tests.
- Pour OpenMP, employer un partitionnement déterministe et mesurer sur le même
  cas avant/après.
- Pour CUDA, compiler sur la machine NVIDIA, lancer la comparaison CPU/GPU,
  puis Compute Sanitizer. Sur une machine sans CUDA, marquer le code comme
  « écrit mais non compilé localement ».
- Pour toute formule numérique, synchroniser `docs/NUMERICS.md` et ajouter un
  cas dans `docs/VALIDATION.md`.
- Une embrasure de porte ouverte n'est pas un matériau absorbant ordinaire.
  Le marqueur `corridor_opening_proxy` du préprocesseur reste non qualifié
  tant qu'une condition radiative n'a pas été vérifiée sur onde sortante. Le
  modèle de référence devra comparer ce proxy à un couloir explicite terminé
  par une PML/CPML validée.

### 5. Transmettre

La transmission doit distinguer explicitement :

1. code présent ;
2. tests locaux exécutés ;
3. validation quantitative obtenue ;
4. performance mesurée ;
5. éléments encore futurs ou bloqués.

Mettre à jour `STATUS.md` avec les commandes, la machine et les nombres
observés. Ne pas transformer un résultat attendu en résultat mesuré.

## Carte des données chaudes

- `Grid3d` : dimensions, pas et adressage plat ;
- `AcousticTopology::active_cells` : masque air/solide ;
- `interior_cells` et `boundary_cells` : listes disjointes préparées une fois ;
- `boundary_admittance_per_volume` : une somme surfacique par cellule de bord ;
- `CpuSolver::{previous,current}` : deux champs de pression en double,
  utilisés en ping-pong ;
- `SimulationTrace` : échantillons rangés `[temps][microphone]`.

Le backend CUDA public se trouve dans `include/acoustics3d/cuda_solver.hpp`.
`cuda_backend_compiled()` distingue un binaire CPU d'un binaire CUDA et
`available_cuda_devices()` distingue compilation et périphérique utilisable.
`CudaSolver` travaille en double et ne doit pas être substitué silencieusement
au CPU lorsque l'utilisateur demande explicitement CUDA.

Le matériel, les chaînes, les boîtes géométriques et les fichiers ne doivent
jamais être consultés depuis une boucle de stencil.

## Prochaine tâche recommandée

Exécuter une campagne de modes propres 3D sur au moins trois raffinements et
mesurer l'ordre, puis vérifier une frontière résistive contre une référence
analytique ou publiée. Ensuite seulement qualifier CUDA et ajouter les filtres
de tiers d'octave. Un cas réel exigera un relevé géométrique, des mesures
de matériaux et les positions de source et récepteurs.

## Interdictions de reprise

- Ne pas fusionner ce sous-projet avec le solveur non structuré pour réduire le
  nombre de dossiers.
- Ne pas remplacer l'oracle CPU par le chemin CUDA.
- Ne pas qualifier CUDA sur la seule compilation du fichier `.cu`.
- Ne pas déclarer un ordre deux observé depuis un test à une seule résolution.
- Établir la répétabilité des pics et des mesures avant de calibrer les
  absorptions. Réserver un jeu indépendant à la validation.
- Ne pas présenter le RT large bande actuel comme un RT par tiers d'octave.
- Ne pas appeler « rideau » une paroi résistive constante sans préciser
  l'hypothèse de rideau plaqué.
- Ne pas appeler « couloir » une simple impédance résistive appliquée à
  l'embrasure de la porte.
