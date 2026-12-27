# Architecture du sous-projet acoustique

## Principe

`acoustics3d` est un projet CMake autonome dans le dépôt principal. Il ne
dépend pas des maillages, des flux CFD ni du backend FEM de la racine. Cette
séparation est volontaire : le domaine acoustique est cartésien, régulier et
très grand, alors que le solveur principal optimise une topologie non
structurée.

Le chemin de données du solveur est le suivant :

```text
dimensions + matériaux + objets
              │
              ▼
       StructuredScene
              │ préparation unique
              ▼
       AcousticTopology
              │
       ┌──────┴──────┐
       ▼             ▼
  CpuSolver      backend CUDA
  oracle double   optionnel
       └──────┬──────┘
              ▼
  SimulationTrace + pression finale
              │
       analyse / CSV / VTK
```

La géométrie, les chaînes de matériaux et les fichiers sont résolus avant la
boucle temporelle. Le stencil chaud ne manipule que des indices et tableaux
contigus.

Le cas de chambre possède en plus un préprocesseur autonome :

```text
 scène JSON                            source de vérité
          │
          ▼
 generate_bedroom_model.py             validation + discrétisation
    ┌─────┼───────────────────┐
    ▼     ▼                   ▼
 .geo    VTK             metadata.json + *.u16
 Gmsh    ParaView        x contigu, little-endian
 aperçu  voxels exacts          │
 analytique du générateur       ▼
                         futur import C++
                              absent
```

La branche Gmsh ne rejoint jamais le solveur. Elle montre les boîtes
analytiques, des patches épaissis pour l'affichage et quelques objets
`visual_only_boxes`. Elle n'est ni une source de maillage ni une
discrétisation acoustique.

Le VTK est un diagnostic de la sélection réelle des centres de voxels. Les
tableaux binaires sont le futur format de transfert performant ; ils ne sont
pas encore consommés par le code C++.

## Couches actives

### `types`

`Grid3d` porte `nx`, `ny`, `nz`, les trois pas et les conversions entre
coordonnées et indices. La construction depuis une étendue conserve exactement
les dimensions demandées : chaque nombre de cellules est arrondi vers le haut,
puis le pas effectif est recalculé.

L'adressage des cellules est :

```text
cell(i,j,k) = (k * ny + j) * nx + i
```

L'indice `i` est donc contigu. Les boucles doivent conserver `i` au niveau le
plus interne, sauf si une mesure démontre un meilleur parcours.

`AirProperties` centralise masse volumique, célérité, module de compressibilité
et impédance caractéristique. Toutes les grandeurs sont en SI.

### `materials`

`SurfaceMaterial` contient actuellement un nom et une impédance acoustique
spécifique réelle en `Pa.s/m`. L'infini représente une paroi rigide. Une
impédance finie doit être strictement positive.

`MaterialLibrary` transforme les descriptions riches en identifiants compacts
16 bits. L'identifiant zéro est réservé à l'air. Le nom ne doit jamais être
consulté dans une boucle temporelle.

Le JSON du préprocesseur réutilise cette convention d'identifiants. Il décrit
les matériaux par des noms, libellés et couleurs. Il ne fournit aucune
impédance. Un futur import devra associer chaque identifiant à un
`SurfaceMaterial` numérique avec provenance et plage de validité ; une couleur
n'est jamais un coefficient acoustique.

### Préprocesseur de scène

`cases/bedroom/generate_bedroom_model.py` utilise uniquement la bibliothèque
standard Python. Il valide le schéma versionné, les bornes, identifiants,
matériaux, recouvrements de solides, patches et sondes. Un catalogue JSON
compose des composants réutilisables au-dessus de
la scène de base sans la muter ni la recopier. Puis le préprocesseur produit :

- un `.geo` d'aperçu analytique, volontairement ouvert pour voir la pièce ;
- un VTK `STRUCTURED_POINTS` des voxels sélectionnés au pas demandé ;
- `cell_material_id.u16`, avec
  `cell=(k*ny+j)*nx+i` et `x` contigu ;
- six tableaux `wall_*_material_id.u16` ;
- un `metadata.json` avec grille, matériaux, comptes, scénario appliqué et
  SHA-256 de toutes les entrées et sorties.

Les entiers 16 bits sont écrits little-endian. Les objets déclarés
`visual_only_boxes` et la sonde provisoire appartiennent seulement au `.geo` ;
ils ne deviennent pas des obstacles dans les vecteurs du solveur. Les patches
restent des tableaux de faces et ne sont pas gonflés en volumes solides.

Le VTK contient aussi un `boundary_patch_material_id` posé sur la cellule
adjacente pour faciliter l'inspection. Ses trois champs sont écrits en
`CELL_DATA`, donc attachés aux voxels. Les six tableaux de mur restent la
représentation de transfert faisant autorité.

L'[exemple public](../cases/bedroom/EXAMPLE.md) permet de reproduire la
génération sur une pièce fictive sans relevé de chambre. Il sert à vérifier
le pipeline de données et la discrétisation géométrique.

Le préprocesseur n'est pas relié à `StructuredScene`. L'import C++, la
validation du manifeste au chargement et la construction des coefficients
d'admittance à partir des identifiants sont encore à implémenter et vérifier.

### `scene`

`StructuredScene` conserve, pendant la préparation :

- un identifiant de matériau par voxel ; zéro signifie air ;
- un tableau de matériau pour chacune des six faces externes ;
- des opérations de voxelisation de boîtes axis-alignées ;
- des patches rectangulaires sur un mur.

La voxelisation se fait par appartenance du centre de cellule. Une boîte
représente donc un obstacle acoustiquement opaque dont la surface reçoit le
matériau choisi ; le solveur ne propage pas une onde dans le volume solide.

`build_topology()` produit les seules données utilisées par le solveur :

- `active_cells`, masque dense air/solide ;
- `interior_cells`, liste des cellules ayant six voisins d'air ;
- `boundary_cells`, liste complémentaire des cellules d'air ;
- `boundary_admittance_per_volume`, une somme `A/(ZV)` par entrée de la liste
  de bord, donc un stockage proportionnel à la surface ;
- le compte de cellules actives.

Les deux listes sont disjointes et couvrent toutes les cellules d'air.

### `solver_cpu`

`CpuSolver` est l'oracle numérique en double. Il possède deux tableaux de la
taille de la grille : pression précédente et courante. La prochaine valeur
écrase la précédente cellule par cellule, ce qui est sûr car le stencil ne lit
que les voisins du champ courant, puis les deux pointeurs sont échangés. Les
cellules solides restent exactement à zéro.

Les cellules intérieures et de bord sont parcourues séparément. OpenMP, quand
il est disponible, applique un ordonnancement `static` à ces listes. Chaque
itération écrit une cellule distincte ; aucune somme atomique n'est nécessaire.

Le solveur ne lit ni matériau, ni boîte géométrique, ni fichier pendant un pas.
La formule exacte est dans `NUMERICS.md`.

### Backend CUDA

Le backend CUDA est une implémentation optionnelle du même contrat physique.
Les en-têtes publics ne doivent exposer aucun type CUDA, afin qu'une
construction CPU reste indépendante du toolkit.

L'implémentation écrite conserve :

- deux champs de pression en double, denses et ping-pong ;
- aucun CSR pour les six voisins réguliers ;
- noyau volumique dense piloté par un marqueur compact d'un octet par voxel ;
- traitement compact des cellules de bord ;
- aucune allocation dans la boucle temporelle ;
- échantillonnage des microphones dans une trace GPU, sans rapatrier tout le
  champ à chaque pas ;
- erreur explicite si CUDA est demandé sans backend ou sans périphérique.

Deux noyaux de mise à jour sont lancés à chaque pas : le premier parcourt le
volume dense et le second la seule liste de bord. Lors d'un `run`, un troisième
petit noyau échantillonne ensuite les microphones. La trace complète doit tenir
dans la mémoire du périphérique. `download_pressure()` est la copie explicite
du champ final et `synchronize()` expose les erreurs asynchrones.

Le fichier CUDA peut être produit sur la machine actuelle, mais sa validation
requiert une machine NVIDIA. `STATUS.md` doit distinguer code écrit, compilation
et exécution.

### `source`

Le premier générateur produit une ondelette de Ricker discrète sous forme
d'incréments de pression. La génération est hors boucle de stencil et son
amplitude reste indépendante de l'estimation linéaire du RT tant que le bruit
numérique n'intervient pas.

### `analysis`

`estimate_reverberation_time()` effectue l'intégration rétrograde de Schroeder
sur une trace, puis une régression sur une plage en décibels. Le résultat actif
est large bande. Le filtrage en tiers d'octave appartient à un futur composant
et ne doit pas être simulé par un simple FFT bin isolé.

### `io`

`write_trace_csv()` écrit le temps et la pression de chaque microphone.
`write_pressure_vtk()` écrit un `STRUCTURED_POINTS` ASCII contenant pression et
masque acoustique. Ces fichiers servent au diagnostic hors ligne ; ils ne sont
pas un mécanisme de restart.

### `app`

L'exécutable `pde_acoustics` se limite à :

1. parser et valider les options ;
2. construire matériaux, scène, source et microphones ;
3. choisir explicitement le backend ;
4. lancer le solveur ;
5. appeler analyse et sorties.

Aucune formule FDTD ou conversion de matériau ne doit être cachée dans la CLI.
Le contrat actif de la CLI construit une boîte vide avec absorption uniforme ;
les boîtes solides et patches existent côté préprocesseur, mais
la CLI ne sait pas encore importer leur bundle.

## Représentation future de la chambre

- murs, plafond et sol : faces externes avec lois de bord ;
- tapis : patch du sol, sans épaisseur au premier niveau ;
- fenêtre et rideau plaqué : patches distincts sur un mur ;
- lit, matelas et tête de lit : boîtes solides voxelisées et surfaces dédiées ;
- rideau avec lame d'air : soit géométrie explicitement résolue, soit impédance
  dépendante de la fréquence vérifiée ; jamais un patch arbitraire présenté
  comme équivalent exact.

Cette représentation est en escalier. La convergence géométrique doit être
séparée de la dispersion volumique, particulièrement pour les objets fins.

## Parallélisme et déterminisme

Le CPU est l'oracle de formulation. À nombre de threads fixé, une exécution
doit être reproductible. Les pas de stencil n'effectuent pas de réduction ; les
résultats OpenMP peuvent donc rester identiques si le compilateur ne transforme
pas les expressions.

La parité CUDA ne sera pas bit à bit si la précision ou les instructions
diffèrent. Les tolérances doivent être fondées sur l'erreur de discrétisation
et testées sur trace, phase, énergie et champ final, pas choisies pour faire
passer un cas.

## Dépendances

Le cœur CPU utilise la bibliothèque standard C++20. OpenMP est optionnel. CUDA
Toolkit `12.0` ou ultérieur est optionnel et ne doit affecter ni la compilation
ni l'API du chemin CPU. Le compilateur hôte doit appartenir à la matrice prise
en charge par le toolkit installé. VTK et CSV sont écrits directement ; aucun
framework graphique n'est requis.
