# Vérification indépendante des gradients

Ce dossier contient deux campagnes Python reproductibles qui servent d'oracles
avant l'intégration d'une reconstruction de gradient dans le solveur C++. Elles
ne sont ni liées à CMake ni utilisées dans les boucles de production.

## Contenu

- `validate_point_cloud_gradients.py` compare un moindre carré linéaire P1 et
  un ajustement polynomial P2 sur des nuages périodiques quasi uniformes. Il
  contient aussi un témoin de fausse superconvergence sur grille symétrique.
- `validate_fv_triangle_gradients.py` construit des triangulations de Delaunay,
  calcule de vraies moyennes de cellule et compare le P2 naïf au P2 k-exact
  tenant compte des moments quadratiques des triangles.
- `gradient_validation_common.py` centralise la fonction analytique, les
  normes, les estimations d'ordre et l'affichage des résultats.

Les systèmes pondérés sont centrés, mis à l'échelle par le rayon du stencil et
résolus par SVD. Les réalisations aléatoires sont déterministes.

## Dépendances

- Python 3.10 ou plus récent ;
- NumPy ;
- `qdelaunay`, fourni par Qhull, uniquement pour la campagne sur triangles.

Vérification des dépendances :

```sh
python3 -c "import numpy; print(numpy.__version__)"
qdelaunay -V
```

Sur macOS avec Homebrew, Qhull peut être installé avec `brew install qhull`.
SciPy n'est pas requis.

## Exécution courte

Depuis la racine du projet :

```sh
python3 verification/gradients/validate_point_cloud_gradients.py \
  --sizes 12,16 --seeds 1 --weights 2 --skip-false-order-demo

python3 verification/gradients/validate_fv_triangle_gradients.py \
  --sizes 16,24 --seeds 1
```

Ces commandes vérifient la chaîne d'exécution et la reproduction polynomiale ;
deux niveaux ne suffisent pas à conclure sur un ordre asymptotique.

## Campagnes complètes

Nuages ponctuels, jusqu'à 36 864 points et six réalisations par niveau :

```sh
python3 verification/gradients/validate_point_cloud_gradients.py \
  --sizes 24,32,48,64,96,128,192 \
  --seeds 6 \
  --weights 2 \
  --skip-false-order-demo
```

Le lancement sans argument explore aussi les poids `r^0`, `r^-1`, `r^-2` et
exécute le témoin symétrique :

```sh
python3 verification/gradients/validate_point_cloud_gradients.py
```

Volumes finis sur triangles, cinq triangulations par niveau :

```sh
python3 verification/gradients/validate_fv_triangle_gradients.py \
  --sizes 48,64,96,128,192 \
  --seeds 5 \
  --k 15 \
  --weight-power 2
```

## Résultats de référence

Les pentes sont ajustées sur les quatre derniers niveaux. De petites variations
peuvent apparaître selon les versions de NumPy et Qhull, mais les campagnes de
référence doivent raconter l'histoire suivante :

| Campagne | Mesure attendue |
|---|---|
| Nuage perturbé, P1 | ordre L2 proche de 1 ; 1,059 mesuré jusqu'à `n=192` |
| Nuage perturbé, P2 | ordre L1/L2 proche de 2 ; 1,996 mesuré en L2 |
| Reproduction P2 ponctuelle | erreur maximale de l'ordre de `1e-14`, seuil interne `2e-12` |
| Grille symétrique, P1 | ordre apparent proche de 2 : témoin à ne pas généraliser |
| Triangles, P2 aux valeurs centroïdales | ordre L2 proche de 2 ; 1,997 mesuré |
| Triangles, moyennes traitées naïvement | ordre 1 sur le polynôme quadratique ; 0,997 mesuré |
| Triangles, moyennes k-exactes | ordre L2 proche de 2 ; 1,997 mesuré |
| Reproduction quadratique k-exacte | résidu d'arrondi, typiquement `1e-14` à `1e-13` |

Avec 15 voisins et les poids `r^-2`, le conditionnement P2 observé reste
modéré : médiane voisine de 4,2, percentile 99 voisin de 5,3 et maximum
généralement inférieur à 7. Une dérive forte de ces valeurs doit être
investiguée avant d'interpréter une pente.

Le P2 k-exact sur moyennes utilise, pour une cellule cible `i` et une cellule
voisine `j`, la ligne géométrique suivante avec `s` égal au rayon du stencil :

```text
[ dx/s,
  dy/s,
  (dx² + Cxx_j - Cxx_i)/(2 s²),
  (dx dy + Cxy_j - Cxy_i)/s²,
  (dy² + Cyy_j - Cyy_i)/(2 s²) ]
```

Pour un triangle de centroïde `c`, le moment central vaut
`C = sum((v-c)(v-c)^T)/12`. Omettre la différence des moments de cellule rend
la reconstruction naïve seulement d'ordre un sur une famille irrégulière,
même si quelques niveaux grossiers peuvent donner une pente trompeuse proche
de deux.

## Limites de la preuve

- Le test ponctuel emploie un domaine périodique : il ne possède pas de bord.
- Le test triangulaire mesure uniquement les cellules dont le centroïde est
  dans `[0.2, 0.8]^2`. Les stencils de bord sont donc volontairement exclus.
- Les nuages sont quasi uniformes et perturbés de manière bornée. Une
  distribution IID non contrainte ne définit pas une famille de maillages
  régulière et mélange erreur de discrétisation, trous et mauvais
  conditionnement.
- Les essais ne couvrent pas les maillages fortement anisotropes, dégénérés ou
  courbes.
- Ils valident un opérateur de gradient non limité sur données lisses, pas le
  résidu Euler/Navier–Stokes, le limiteur, les flux, le temps ni l'ordre global
  du solveur.
- Une validation dédiée reste obligatoire pour les parois, cellules fantômes,
  stencils unilatéraux et conditions périodiques du code C++.
