# Comparaison CFD CPU et CUDA

Le script [benchmark_volume.py](../tools/benchmark_volume.py) s'exécute
uniquement sur demande. La compilation ne déclenche aucune campagne.
Il faut Python 3, Gmsh, une carte NVIDIA et un exécutable `pde_flow3d`
compilé en Release avec OpenMP et CUDA.

Compiler avant la campagne avec `cmake --workflow --preset cuda`. La cible
par défaut est sm_75. Les mesures comparent les deux exécutions du **nouvel
opérateur volumique**. Le solveur plan historique emploie une autre
reconstruction et reste une référence distincte.

Depuis la racine du dépôt sous Windows, la commande suivante lance toute
la campagne, y compris les quatre générations de maillage.

```powershell
py .\tools\benchmark_volume.py --threads 8 --steps 100 --repeat 3
```

Le script cherche le solveur dans `build/cuda`, `build/cuda-release`,
`build/release`, leurs sous-dossiers `Release`, puis sur le PATH. Il
cherche Gmsh dans `build/tools/gmsh-*` puis sur le PATH. Les options
`--solver` et `--gmsh` acceptent des chemins explicites vers les exécutables.
Les résultats sont écrits dans un sous-dossier unique du répertoire
temporaire système ou du dossier indiqué par `--output`, hors dépôt.

## Ce qui est comparé

Le solveur volumique est identique dans les deux modes. Sur chaque maillage,
le script lance une seule commande avec `--backend compare`. Elle réalise
l'échauffement et donne les médianes de chaque chronométrage. La partie
CPU utilise huit threads OpenMP par défaut. Le ratio affiché est le temps
CPU divisé par le temps CUDA. Au-dessus de 1, CUDA a pris moins de temps.

| Facteur de résolution | Cellules attendues, une couche |
|---:|---:|
| 0,5 | 2 544 |
| 1 | 10 176 |
| 2 | 40 704 |
| 4 | 162 816 |

La source `meshes/naca2412_multiblock.geo` est paramétrée avec une
cambrure nulle, une épaisseur relative de 0,12 et une incidence géométrique
de 0°. Le NACA 0012 obtenu est extrudé sur une couche, à Mach 0,3. Chaque
paire de mesures porte sur le même maillage. Cent pas comparent le coût
d'un nombre fixe d'itérations. Le temps physique couvert peut changer avec
le raffinement, car le pas stable dépend des dimensions des cellules.

Un pas d'amorçage par backend précède les séries. Chaque répétition repart
des mêmes cinq champs conservatifs. L'ordre CPU/GPU alterne entre répétitions.
Le temps de boucle est mesuré sur l'hôte avec synchronisation GPU avant le
départ et retour bloquant du statut final. Le temps total du solveur inclut
la validation des données, les allocations de travail et les transferts
du maillage et des champs. Le contexte CUDA est déjà initialisé.
Les calculs d'efforts et l'écriture VTK sont exclus des deux durées.

Le champ `max_scaled_error` prend le maximum, sur toutes les cellules,
les cinq variables et toutes les répétitions, de
`abs(cpu - gpu) / max(1, abs(cpu), abs(gpu))` en unités SI.
La portance, la traînée et le temps physique proviennent de la dernière
répétition. Aucun ratio n'est disponible avant exécution.

## Lecture des fichiers

- `results.csv` conserve les médianes en secondes, les paramètres, les
  écarts, les coefficients de portance et de traînée, et les deux ratios.
- `cpu_seconds` et `cuda_seconds` mesurent la boucle temporelle.
  `cpu_total_seconds` et `cuda_total_seconds` incluent la préparation du
  calcul, les transferts éventuels et la récupération des champs.
  Gmsh et le démarrage du programme sont extérieurs à ces mesures.
- `cpu_time` et `cuda_time` sont des temps physiques simulés. Ils doivent
  être proches pour une même grille.
- `summary.txt` distingue les basculements constatés pour la boucle et le
  temps total. Les fichiers `.msh` et les réponses JSON brutes sont
  conservés à côté pour chaque résolution.

Le contrôle par défaut exige une erreur maximale normalisée au plus égale
à `1e-8`, des temps physiques égaux à cette tolérance relative et des
coefficients de force égaux à cette tolérance absolue ou relative. L'option
`--tolerance` ajuste cette limite. En cas d'écart excessif la campagne
signale les lignes concernées et ne conclut pas sur le seuil. Une commande
en erreur, une sortie JSON invalide ou un maillage de taille inattendue
interrompent la campagne.

Un premier avantage mesuré sur une grille situe seulement le basculement
entre deux tailles échantillonnées. Un ratio très proche de 1 peut varier
avec la charge de la machine. Répéter les mesures sur une machine au repos
avant de choisir le matériel. Cette comparaison ne mesure ni le temps de
convergence stationnaire ni la précision aérodynamique du profil.
