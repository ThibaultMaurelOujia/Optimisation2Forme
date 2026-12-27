# Maillages structurels NACA 2412

Ce cas génère avec Gmsh l'intérieur solide du même NACA 2412 que les
maillages fluides multiblocs. Le contour et sa discrétisation tangentielle ont
une source unique :
[`meshes/naca2412_profile.inc.geo`](../../meshes/naca2412_profile.inc.geo),
incluse par les deux géométries fluides et par le `.geo` solide autonome.

Deux configurations explicites sont fournies :

```sh
./cases/naca_structure/generate_mesh.sh base 1
./cases/naca_structure/generate_mesh.sh high-angle 1
```

La configuration `base` reprend l'orientation géométrique par défaut de
`naca2412_multiblock.geo`, soit `angle_degrees=-2.5`. La configuration
`high-angle` autonome impose `angle_degrees=0`. Le lanceur du cas décroché lui
fournit cependant `PDE_SOLID_ANGLE_DEGREES=-alpha`, car le MSH fluide réellement
couplé a reçu cette rotation rigide finale. Dans les deux chemins, le contour
du solide est toujours relu dans le MSH fluide autoritaire.

Le troisième argument peut fixer le chemin de sortie :

```sh
./cases/naca_structure/generate_mesh.sh high-angle 2 \
  /private/tmp/pde-naca2412-solid-high-angle-medium.msh
```

Sans quatrième argument, le script génère un fluide de référence temporaire,
puis reprend son contour. Pour coupler un calcul existant, il faut lui passer
le MSH fluide d'origine :

```sh
./cases/naca_structure/generate_mesh.sh high-angle 2 \
  /private/tmp/pde-naca2412-solid-high-angle-medium.msh \
  /private/tmp/pde-naca2412-fluid-high-angle-medium.msh
```

Le générateur lit le groupe `Airfoil` du MSH avec la bibliothèque standard
Python, recopie ses coordonnées et sa connectivité arête par arête, puis
délègue uniquement la triangulation intérieure à l'exécutable Gmsh. Il refuse
un facteur de résolution incohérent et vérifie la conformité exacte avant
d'installer atomiquement la sortie. Le `.geo` solide autonome reste utile pour
contrôler la source commune, mais n'est pas le maillage autoritaire d'un
checkpoint.

Les fichiers générés sont des MSH 4.1 ASCII à triangles géométriques linéaires.
Le solveur ajoute ensuite un milieu partagé par arête pour former son espace de
déplacement P2 ; le VTK de résultat contient donc des triangles quadratiques à
six nœuds. Cinq passes
de lissage Gmsh déplacent uniquement les nœuds intérieurs : les nœuds et
arêtes de peau restent identiques bit à bit au fluide. Sur les niveaux 1/2,
la qualité minimale vaut `0.493/0.425`, le p01 `0.744/0.872` et la
non-orthogonalité interne p95 `10.32°/7.78°`. Une famille quadrangulaire ne sera
ajoutée qu'avec un élément Q1/Q2 et sa propre campagne de convergence. Les
groupes physiques ont un contrat volontairement petit :

- `Structure` : intérieur surfacique du profil ;
- `Interface` : peau mobile, hors blocage de nez ;
- `Clamp` : segment de nez jusqu'à `x/c=0.07`, support de Dirichlet provisoire.

`Interface` et `Clamp` forment ensemble exactement le contour `Airfoil` du
maillage fluide. Le support `Clamp` est un choix de démonstration pour rendre
un problème d'élasticité 2D bien posé ; il ne représente pas encore
l'encastrement tridimensionnel réel d'une aile à son emplanture.

## Couplage statique depuis un checkpoint CFD

Après un calcul fluide, la chaîne complète génère le solide correspondant,
transfère les efforts de chaque face de `Airfoil`, résout l'élasticité puis
écrit un VTK structurel :

```sh
./cases/naca_structure/run_coupled.sh high-angle \
  /private/tmp/mon-calcul.pdechk 1
```

Pour le cas initial incliné de `-2.5°`, remplacer `high-angle` par `base`.
Le niveau de résolution doit être le même que celui du maillage fluide ; une
interface différente est refusée, elle n'est jamais projetée silencieusement.
Le wrapper recherche le MSH d'origine à côté du checkpoint, avec le même
préfixe et l'extension `.msh`. `PDE_FLUID_MESH=/chemin/fluide.msh` permet de
le désigner explicitement ; son absence est une erreur, car régénérer un
autre fluide ne prouverait pas l'identité avec le checkpoint.
La sortie contient le déplacement et la force nodale, ainsi que déformation,
contrainte et von Mises par cellule. Le quatrième argument permet de choisir
le chemin du VTK.

Le script emploie la convention par défaut de `pde_fsi` : la pression lointaine
du checkpoint est retirée face par face, ce qui suppose la section déjà
équilibrée à la pression ambiante. Pour choisir une autre référence ou charger
la pression totale, lancer directement `pde_fsi` avec respectivement
`--pressure-reference <Pa>` ou `--absolute-pressure`; ces options sont
mutuellement exclusives.

Les forces transférées sont d'abord des N/m, comme les efforts du modèle CFD
2D. `pde_fsi` les multiplie par l'épaisseur hors plan pour obtenir les N de la
tranche structurelle. La même épaisseur multiplie la rigidité FEM ; cette
conversion ne doit pas être répétée dans le maillage ou dans un post-traitement.

Il s'agit d'un couplage **statique à sens unique CFD → FEM** sur la géométrie
non déformée. Il conserve la résultante et le moment à l'erreur géométrique de
l'interface près. Il ne renvoie pas encore le déplacement vers le maillage
fluide et ne constitue donc pas une interaction fluide-structure bidirectionnelle.

Le couplage reprend directement les nœuds et arêtes du fluide : aucune
projection géométrique n'intervient. La source commune protège en plus les
géométries autonomes contre une divergence future. Ces deux propriétés sont
vérifiées séparément par la campagne de `verification/naca_structure`.

L'ancien smoke P1 sur le profil horizontal de forte incidence, au niveau 1, a
apparié exactement les 122 arêtes, avec zéro écart de coordonnées et
d'extrémités. Pour les 726 triangles et 25 nœuds bloqués, le mode incrémental
par défaut converge en 346 itérations CG et donne
un résidu vrai `4.5557e-8`, `max|u|=6.12914e-5 m` et
`von Mises max=2.91296e6 Pa`. Il reste comme oracle historique ; le chemin actif
est désormais P2. Ces nombres prouvent le chemin complet
checkpoint → charges → transfert → solveur → VTK ; ils ne sont pas une
référence de dimensionnement, car le checkpoint et le `Clamp` n'ont pas été
qualifiés pour cet usage.

## Vue fluide–structure simultanée

Le raccourci suivant lance le cas forte incidence avec, dans la même fenêtre,
la pression fluide, les flèches de vitesse et von Mises dans l'aile :

```sh
./cases/naca_structure/run_live_coupled.sh 25 0.06
```

Sans autre argument, le script choisit `pressure`, `von-mises` et conserve les
vecteurs. Les troisième, quatrième et cinquième arguments sélectionnent le
champ fluide, le champ structurel et les flèches :

```sh
./cases/naca_structure/run_live_coupled.sh \
  25 0.06 pressure shear-stress vectors

./cases/naca_structure/run_live_coupled.sh \
  25 0.06 schlieren displacement no-vectors
```

Les champs structurels acceptés sont `von-mises`, `stress-xx`, `stress-yy`,
`shear-stress`, `strain-xx`, `strain-yy`, `shear-strain` et `displacement`.
Le script dérive le solide du MSH fluide effectivement utilisé. `run.sh`
reprend un checkpoint compatible s'il
existe. Pour recommencer depuis l'état uniforme :

```sh
PDE_FRESH_START=1 ./cases/naca_structure/run_live_coupled.sh 25 0.06
```

`PDE_SOLID_YOUNG_MODULUS`, `PDE_SOLID_POISSON_RATIO`,
`PDE_SOLID_THICKNESS` et `PDE_SOLID_PLANE_MODEL=stress|strain` modifient le
matériau. `PDE_LIVE_EVERY` règle l'intervalle, 100 pas par défaut, et
`PDE_LIVE_HOLD=0` ferme automatiquement le smoke. La structure est résolue
uniquement aux images affichées,
avec interface et rigidité mises en cache. Les deux VTK finaux fluide/structure
et le checkpoint restent sous `/private/tmp/pde-naca-high-angle-*`.

Les couleurs changeantes représentent une suite d'équilibres statiques sous
les charges CFD instantanées. Aucun déplacement n'est renvoyé au fluide et
aucune inertie structurelle n'est intégrée.
