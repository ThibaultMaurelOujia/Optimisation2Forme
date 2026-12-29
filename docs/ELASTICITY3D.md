# Élasticité statique en volume

`pde_elasticity3d` résout un solide homogène élastique isotrope en petites
déformations. Le maillage est une extrusion droite d'une section triangulaire
ou quadrangulaire. Trois blocs de déplacements nodaux représentent les
composantes x, y et z. La profondeur en mètres est portée par le volume.
Les charges nodales sont des forces en newtons.

## Exemples de commandes

```sh
pde_elasticity3d --cells 8 --layers 1 --depth 0.1 --vtk tranche.vtk
pde_elasticity3d --cells 8 --layers 4 --depth 0.5 --threads 8 --vtk solide.vtk
pde_elasticity3d --mesh section.msh --clamp-tag 12 --layers 4 --load-y -26000
```

La section de démonstration est un carré de 1 m de côté, découpé en
`2 × cells²` triangles, avec encastrement à x = 0. Pour un maillage Gmsh,
l'encastrement porte sur le groupe de lignes d'étiquette `--clamp-tag`
à travers toute l'épaisseur. Les autres faces sont libres, sous réserve
du blocage suivant z en déformations planes. La charge volumique uniforme
`--load-y` vaut −10 000 N/m³ par défaut, le module `--young` vaut 70 GPa
et `--poisson` vaut 0,30. Le VTK contient le déplacement en m et la
contrainte de von Mises calculée sur la contrainte moyenne de chaque
cellule en Pa. Les durées d'assemblage et de résolution excluent les
entrées-sorties.

## Monocouche et plusieurs couches

Sur une seule couche, le mode par défaut impose uz = 0 sur les deux plans.
La charge et les appuis sont identiques suivant z. Par symétrie, les deux
plans ont les mêmes déplacements dans la section. C'est l'hypothèse
de déformations planes. Le test de réduction compare les efforts condensés
aux efforts du triangle plan P1 historique. Le modèle P2 historique et les
contraintes planes restent disponibles dans l'ancien solveur. Un calcul à
une couche avec `--full-3d` libère uz hors des appuis. Dès deux couches,
ce dernier mode est automatique. `--plane-strain` exige une seule couche.

## Formulation et contrôles prévus

La loi est σ = λ tr(ε) I + 2 μ ε avec ε = sym(∇u). La base du prisme
linéaire à six nœuds est le produit du triangle P1 et du segment P1. La
quadrature comporte trois points dans la section et deux en profondeur.
Les hexaèdres Q1 à huit nœuds emploient 2 × 2 × 2 points de Gauss avec
jacobien local. L'intégration de rigidité est exacte pour les géométries
affines. Les hexaèdres distordus restent soumis à une erreur de quadrature.

L'assemblage crée une matrice CSR symétrique. Sur chaque composante connexe,
les degrés de liberté imposés doivent bloquer les six modes rigides. Après
élimination symétrique des conditions de Dirichlet, le gradient conjugué
préconditionné Jacobi contrôle le résidu vrai. Un échec de convergence
entraîne un code de sortie non nul.

`tests/elasticity3d_tests.cpp` définit deux patchs affines avec un nœud
intérieur, des vérifications d'énergie, de symétrie cinématique et de
contraintes, le contrôle des modes rigides, la réduction monocouche et
une solution manufacturée uz = z² sur 2, 4 et 8 couches. Avec E = 1 et
ν = 0, la force volumique suivant z vaut −2. L'erreur L² attendue de
l'interpolant vaut h²/√30 pour le cube unité. Ces critères restent à
vérifier par exécution.

Le corps massif linéaire peut verrouiller en flexion mince et près de
l'incompressibilité. Le conditionnement dépend aussi du rapport d'aspect
des éléments. Le modèle ne couvre ni plasticité, ni dynamique, ni
transfert automatique des efforts CFD. Le couplage historique 2D reste
dans `pde_fsi`.

## Gradient conjugué sur CUDA

Avec la compilation CUDA, `--backend cuda` délègue au GPU le gradient
conjugué en double précision, y compris le produit CSR par ligne, le
préconditionnement de Jacobi, les mises à jour et les réductions à arbre
fixe. L'hôte garde la construction de la matrice, l'élimination des
appuis, le contrôle du résidu vrai, le pilotage des scalaires de chaque
itération et le post-traitement. La matrice et les vecteurs restent sur
le GPU pendant les itérations. Une reprise avec le résidu vrai en cas de
dérive recopie le système sur le GPU avec le budget restant.

`--backend cpu` est le choix par défaut. `--backend compare` résout
successivement le même système sur CPU et GPU, imprime les deux résidus
vrais et l'écart L² des déplacements, puis traite les résultats CPU pour
le VTK. Le rapport de temps CPU/GPU concerne la résolution, transferts et
initialisation CUDA éventuelle inclus, hors assemblage. Les essais à froid
sont sensibles au coût du contexte CUDA. Le cas de charge nulle peut
satisfaire la tolérance dès la vérification initiale sur l'hôte.

```sh
pde_elasticity3d --backend compare --cells 32 --layers 1 --threads 8
pde_elasticity3d --backend compare --cells 32 --layers 4 --threads 8
```

`tests/cuda_cg_tests.cpp` propose un système 2×2 exact, une limite à une
itération et deux comparaisons de déplacements sur une et trois couches.
Ces vérifications et les mesures de temps restent à exécuter.
