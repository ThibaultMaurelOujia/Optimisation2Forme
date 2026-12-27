# NACA grossier → fin

Ce cas fournit deux niveaux cohérents pour les géométries de base et de forte
incidence :

- r1, rapide : 10 176 quadrilatères fluide et 726 triangles structure ;
- r2, fin : 40 704 quadrilatères fluide et 2 884 triangles structure.

Le facteur Gmsh passe de 1 à 2 : les pas caractéristiques sont divisés par
deux et le nombre de cellules est multiplié par environ quatre, pas seize. Le
profil de base n'est ni remplacé ni déformé. Le cas forte incidence réemploie
sa géométrie distincte, avec rotation finale de l'aile et courant horizontal.

## Génération et audit seuls

```sh
./cases/naca_multilevel/generate_meshes.sh base
./cases/naca_multilevel/generate_meshes.sh high-angle 25
```

Chaque solide est dérivé du MSH fluide correspondant. L'interface est donc
identique nœud par nœud et arête par arête. Le script exécute `gmsh -check`,
`pde_mesh_quality`, la vérification conforme et l'audit relatif des deux
niveaux.

Sur les deux variantes, le rapport r2/r1 mesuré vaut `4.000` pour les cellules
fluides, `3.972` pour les triangles, `2.000` pour les arêtes, `0.499` pour le
pas tangentiel médian et `0.522` pour la taille intérieure structurelle
médiane. Le pas normal solide est environ sept fois la première hauteur fluide.
Ce rapport est intentionnel : l'élasticité homogène n'a pas la couche limite
visqueuse du fluide. Un raffinement structurel supplémentaire de toute la peau
augmenterait le coût et sur-résoudrait notamment la singularité du `Clamp` ; il
n'est donc pas activé.

## Calcul automatique sur deux niveaux

```sh
./cases/naca_multilevel/run.sh base 0.06 pressure von-mises
./cases/naca_multilevel/run.sh high-angle 25 0.06 pressure von-mises
```

Au premier lancement, `pde_solve` avance r1 jusqu'à
`PDE_COARSE_TIME=0.003`, `pde_transfer_checkpoint` construit un checkpoint r2
en conservant horloge, configuration et moyennes conservatives, puis le calcul
continue sur r2. Les lancements suivants reprennent le checkpoint fin sans
recalculer r1.

Les deux résolutions de ce cas validé sont fixes : r1 emploie
`resolution_factor=1`, r2 emploie `resolution_factor=2`. En 2D, le pas est donc
divisé par deux et le nombre de cellules est multiplié par environ quatre. Le
temps est physique et les pas sont adaptatifs via le CFL : le script choisit un
temps de transition et un temps final, pas un nombre imposé de pas. Par exemple,
pour calculer en r1 jusqu'à `5e-3`, transférer, puis poursuivre en r2 jusqu'à
`0.06` :

```sh
PDE_FRESH_START=1 PDE_COARSE_TIME=5e-3 \
  ./cases/naca_multilevel/run.sh high-angle 25 0.06 pressure von-mises
```

`PDE_FRESH_START=1` est indispensable dans cet exemple si un checkpoint r2
existe déjà ; sans lui, le script reprend directement ce checkpoint. Le plafond
de sécurité est réglable par `PDE_MAXIMUM_STEPS`, et la fréquence d'écriture du
checkpoint par `PDE_CHECKPOINT_EVERY`.

Chaque niveau possède deux checkpoints : le fichier de travail sous
`/private/tmp` et un record monotone sous `saved_checkpoints/`. Le second n'est
mis à jour que par un temps plus avancé et ne peut donc pas régresser si un
ancien état est relancé. Ce dossier persistant est ignoré par Git. Son emplacement
se change avec `PDE_CHECKPOINT_RECORD_DIRECTORY`.

La fenêtre affiche par défaut le champ fluide demandé, les flèches et le champ
structurel P2 demandé. Exemples d'options :

```sh
PDE_LIVE=0 PDE_LIVE_STRUCTURE=0 \
  ./cases/naca_multilevel/run.sh base 0.06 pressure

PDE_FRESH_START=1 PDE_COARSE_TIME=0.005 \
  ./cases/naca_multilevel/run.sh high-angle 25 0.06 schlieren shear-stress

PDE_RETRANSFER=1 \
  ./cases/naca_multilevel/run.sh high-angle 25 0.06 vorticity displacement
```

`PDE_FRESH_START=1` recalcule r1 puis remplace l'initialisation r2.
`PDE_RETRANSFER=1` reprend le checkpoint r1 existant et refait seulement le
passage vers r2 avant la continuation. `PDE_LIVE_VECTORS=0` masque les flèches,
`PDE_LIVE_STRUCTURE=0` masque la structure, et `PDE_LIVE=0` désactive toute la
fenêtre. Le CG structurel P2 utilise par défaut une tolérance relative de
`1e-9`; elle peut être changée avec `PDE_SOLID_CG_RELATIVE_TOLERANCE`, et son
plafond avec `PDE_SOLID_CG_MAXIMUM_ITERATIONS`. Les résultats et maillages
volumineux restent sous `/private/tmp/pde-naca-multilevel-*`.

Le prolongement est d'ordre deux observé sur un champ manufacturé et conserve
les moyennes conservatives globales. Ce n'est pas encore un remap local par
intersection de cellules ; ses compteurs de repli et de positivité doivent
rester visibles dans la sortie.

## Nombre de threads

Les deux étages héritent d'OpenMP. Le script n'impose aucun nombre caché. Sans
`OMP_NUM_THREADS`, l'exécutable choisit automatiquement les cœurs de performance
sur macOS ; sur la machine de référence à six cœurs de performance et deux
cœurs d'efficacité, six et huit threads donnent des temps voisins, mais six
évitent la forte variance observée lorsque les cœurs d'efficacité participent.
Pour imposer un autre choix ou retrouver l'oracle séquentiel :

```sh
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
  ./cases/naca_multilevel/run.sh high-angle 25 0.06 schlieren von-mises

OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE \
  ./cases/naca_multilevel/run.sh high-angle 25 0.06 pressure von-mises
```

Le même choix s'applique aux solves r1 et r2. Le transfert de checkpoint reste
actuellement séquentiel et court devant ces solves ; changer le nombre de
threads ne rend pas les checkpoints incompatibles.
