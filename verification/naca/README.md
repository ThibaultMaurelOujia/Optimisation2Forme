# Vérification du bord de fuite NACA 2412

Ce protocole distingue la qualité du maillage, le support géométrique d'une
valeur de `Cp` et la convergence de la solution. Une zone rouge dans le
visualiseur n'est pas, à elle seule, une preuve de défaut numérique ou de
phénomène physique.

## Diagnostic du maillage historique

La topologie manuelle historique était pertinente : 7 215 quadrilatères bien
alignés, une qualité native minimale de `0,780` et une non-orthogonalité
interne p95 de `18,26°`. Elle ne devait pas être remplacée par un disque rempli
de triangles aléatoires. Le défaut était localisé au bord de fuite : la
première cellule aval mesurait `0,0771 c`, avec une skewness de `1,351` et une
expansion de `5,323`. C'est précisément cette grande cellule qui portait le
rectangle rouge observé vers `t=3e-3` puis `5e-3`.

Le fichier géométrique contenait aussi des fragilités indépendantes de la
bonne topologie : les deux branches de cambrure testaient `x/c <= p`, la
discrétisation s'arrêtait avant `x/c=1`, un dernier point était déplacé à la
main et le sillage dépendait de coordonnées codées en dur.

`meshes/naca2412_multiblock.geo` conserve donc l'idée du maillage historique
et remplace seulement sa construction fragile. Il possède huit blocs
transfinis, 100 % de quadrilatères, un profil NACA calculé dans la normale à la
cambrure, deux sommets de bord de fuite et un bloc central de sillage. Le
maillage circulaire `naca2412_unstructured.geo` est relégué au diagnostic de
topologie.

## Génération et audit reproductibles

Niveau rapide :

```sh
gmsh -2 meshes/naca2412_multiblock.geo \
  -setnumber resolution_factor 1 \
  -format msh41 \
  -o /private/tmp/pde-naca2412-multiblock-fast.msh

gmsh /private/tmp/pde-naca2412-multiblock-fast.msh -check -v 4

./build/release/pde_mesh_quality \
  --mesh /private/tmp/pde-naca2412-multiblock-fast.msh \
  --wake-half-height 0.01
```

Niveau moyen :

```sh
gmsh -2 meshes/naca2412_multiblock.geo \
  -setnumber resolution_factor 2 \
  -format msh41 \
  -o /private/tmp/pde-naca2412-multiblock-medium.msh

gmsh /private/tmp/pde-naca2412-multiblock-medium.msh -check -v 4

./build/release/pde_mesh_quality \
  --mesh /private/tmp/pde-naca2412-multiblock-medium.msh \
  --wake-half-height 0.01
```

Le rapport complet et les seuils de refus sont documentés dans
[`meshes/README.md`](../../meshes/README.md). Les deux niveaux doivent rester
conformes, entièrement quadrangulaires et réduire approximativement de moitié
le premier support aval lorsque le facteur de résolution double.

Pour produire une vue déterministe des arêtes sans ouvrir Gmsh :

```sh
./build/release/pde_solve \
  --mesh /private/tmp/pde-naca2412-multiblock-fast.msh \
  --time 0 \
  --output /private/tmp/pde-naca2412-multiblock-fast-t0.vtk

python3 verification/naca/render_mesh.py \
  /private/tmp/pde-naca2412-multiblock-fast-t0.vtk \
  --bounds 0.35 1.80 -0.25 0.25 \
  --output /private/tmp/pde-naca2412-multiblock-fast.svg
```

## Calcul au temps où le défaut apparaissait

Le calcul rapide avec visualisation `Cp` optionnelle est :

```sh
./build/release/pde_solve \
  --mesh /private/tmp/pde-naca2412-multiblock-fast.msh \
  --mach 0.2 \
  --cfl 0.4 \
  --time 5e-3 \
  --live \
  --live-field cp \
  --live-every 100 \
  --output /private/tmp/pde-naca2412-multiblock-fast-t005.vtk
```

Sans fenêtre, retirer seulement `--live`, `--live-field` et `--live-every`.
Le solveur et le VTK final sont identiques. Pour le niveau moyen, remplacer
`fast` par `medium` dans les chemins.

Le profil tourné de `-2,5°` possède un bord de fuite fini. Le diagnostic doit
donc recevoir ses deux sommets :

```sh
python3 verification/naca/analyze_trailing_edge.py \
  /private/tmp/pde-naca2412-multiblock-fast-t005.vtk \
  --te-upper 1.499424739066749 -0.03146218372307434 \
  --te-lower 1.499147593306037 -0.03396689732492966
```

Le rapport sépare les cellules incidentes aux sommets supérieur et inférieur,
puis leur union sans double comptage. L'ancienne forme `--te-x/--te-y` reste
disponible uniquement pour un sommet unique.

Les tests déterministes du diagnostic s'exécutent sans dépendance externe :

```sh
python3 -m unittest discover -s verification/naca -p 'test_*.py' -v
```

## Résultats du 6 août 2026

Les trois calculs emploient le solveur Release courant, Mach `0,2`, CFL `0,4`
et atteignent `t=5e-3`.

| mesure | historique | multibloc rapide | multibloc moyen |
| --- | ---: | ---: | ---: |
| cellules | 7 215 quads | 10 176 quads | 40 704 quads |
| pas temporels | 10 895 | 10 922 | 21 457 |
| qualité quad min. | 0,780 | 0,542 | 0,535 |
| non-orthogonalité de paroi p95 / max | 20,25° / 24,22° | 8,46° / 11,73° | 10,22° / 15,79° |
| support aval incident | 0,077091 c | 0,004181 c | 0,002094 c |
| aire incidente totale | 3,409e-4 | 5,140e-5 | 1,276e-5 |
| `Cp` incident min. / moy. / max. | -0,277 / 0,110 / 0,425 | -0,251 / 0,156 / 0,373 | -0,240 / 0,160 / 0,335 |
| `Cp` aval, moyenne entre 0,02 et 0,05 c | 0,343 | 0,160 | 0,189 |
| `Cp` aval, max. entre 0,02 et 0,05 c | 0,425 | 0,220 | 0,266 |

Le premier support aval est divisé par `18,4` au niveau rapide, puis encore
par deux au niveau moyen. Son aire est divisée par environ quatre lors de ce
raffinement bidirectionnel. Le grand rectangle historique est donc supprimé
géométriquement ; il ne réapparaît pas lorsque le maillage est raffiné.

Dans la fenêtre `0–0,1 c` en aval et `|dy|<0,02 c`, l'aire où `Cp>=0,3`
passe de `2,806e-3` sur l'ancien maillage à `6,50e-5`, puis `5,391e-5` : elle
est réduite d'un facteur `52,1` au niveau moyen. Le maximum ponctuel juste
derrière le bord vaut encore `0,431`, puis `0,436`, mais sa cellule passe de
`7,31e-6` à `1,97e-6` et sa distance au bord de fuite de `0,006 c` à
`0,0032 c`. Il subsiste donc une petite zone qui se contracte, et non l'ancien
rectangle de grande aire.

Au niveau rapide, le `Cp` moyen de la fenêtre aval baisse de `53,2 %` et son
maximum de `48,1 %` par rapport à l'ancien maillage. Le niveau moyen reste
nettement sous l'ancien résultat, mais les valeurs `0,160 → 0,189` et
`0,220 → 0,266` ne sont pas monotones. La solution locale en pression n'est
donc pas déclarée convergée. Le résultat vérifié est la disparition de la
grande cellule parasite, pas encore une validation aérodynamique du bord de
fuite.

Les calculs à `5 ms` ne représentent qu'environ `0,34` temps convectif de
corde. Il manque encore un suivi des résidus, un état stationnaire, les forces
intégrées et au moins un niveau supplémentaire avant de comparer à une
référence publiée. Le pic normal du bord d'attaque ne fait pas partie de ce
diagnostic.

Pour comparer visuellement les instants, utiliser `--live-field cp`. Son
échelle fixe `[-1,1]` empêche une échelle percentile changeante de rendre une
surpression modérée aussi rouge que le pic du bord d'attaque.
