# Modernisation de l'optimisation de forme

## Héritage conservé

Le prototype historique a établi la chaîne conceptuelle état direct, adjoint,
gradient de forme, modification NACA et remaillage. L'objectif
`J = -CL + beta CD` et les paramètres de cambrure restent des cas d'usage.

## Défauts qui ne sont pas repris

- perturbation absolue unique pour toutes les variables ;
- jacobienne de flux partielle ne différentiant pas toute la reconstruction ;
- copies profondes du maillage dans chaque produit ;
- déplacement vertical du profil au lieu de la normale à la cambrure ;
- gel arbitraire du dernier dixième de corde ;
- mise à jour externe fondée uniquement sur le signe du gradient ;
- absence de recherche linéaire, de contrôle des bornes et de gradient-check ;
- objectif évalué sur un état direct dont la convergence n'est pas vérifiée.

## Socle actif

Le noyau actuel fournit une optimisation projetée à mémoire limitée, une
recherche d'Armijo, un contrôle indépendant du gradient et une paramétrisation
NACA 4 chiffres avec bord de fuite ouvert ou fermé et espacement cosinus.

L'algorithme maintient un ensemble de variables libres cohérent avec les
conditions KKT aux bornes. Son historique L-BFGS est purgé dès que cet ensemble
change, et ses couples `(s,y)` ne contiennent que les variables libres. Si une
direction quasi-Newton ne satisfait pas la recherche d'Armijo après projection,
un pas de gradient projeté est essayé après purge de l'historique. Deux
quadratiques convexes couplées qui bloquaient la première version servent de
tests de régression. Une stagnation de pas n'est jamais annoncée comme une
convergence : elle possède le statut distinct `StagnatedStep`.

Le contrôle de gradient composante par composante emploie des différences
centrées d'ordre deux à l'intérieur et un stencil unilatéral à trois points
près d'une borne. Les variables fixes sont signalées comme non contrôlées. Le
point demandé doit être admissible ; il n'est pas projeté silencieusement. Un
second contrôle calcule réellement le produit `gradient . direction`, destiné
aux futurs tests d'adjoint discret. La direction est normalisée par sa norme
infinie afin que le verdict ne dépende pas de son échelle. Le résultat indique
aussi combien de composantes ont réellement été contrôlées.

La géométrie NACA est déplacée dans la normale à la ligne de cambrure. Les
profils symétriques `00xx` acceptent naturellement une position de cambrure
nulle. L'incidence est appliquée autour d'un pivot configurable, placé par
défaut au quart de corde ; `origin_x, origin_y` désignent le bord d'attaque de
la géométrie non tournée. Les valeurs d'énumération invalides sont refusées.

Les variables initiales de l'optimiseur sont projetées dans leurs bornes et la
solution retournée expose ce point projeté. Cette commodité ne s'applique pas
aux outils de vérification de gradient, qui refusent une entrée hors domaine.

## Raccord CFD actif

L'intégration conservative des forces de paroi est maintenant disponible dans
le composant numérique. Elle réutilise les flux de pression et visqueux actifs,
sépare leurs contributions et projette `CL/CD` dans le repère du courant. Ses
signes sont couverts par des cas analytiques, mais aucune force NACA convergée
n'est encore revendiquée.

Le raccord direct aérodynamique est désormais exécutable pour trois paramètres
NACA normalisés. Chaque valeur régénère le multibloc, impose une topologie
identique et les seuils `qmin>=0.2`, non-orthogonalité `<=75°`, skewness `<=2`
et expansion `<=3`, lance un solveur Navier–Stokes froid jusqu'au critère
stationnaire, puis fournit `J=CD+w(CL-CLcible)^2`. Le L-BFGS n'accepte un
point qu'après Armijo. Les budgets de pas, d'évaluations et de recherche sont
explicites.

Le smoke intégré utilise d'abord sept solves directs pour le point central et
les deux perturbations de chacune des trois variables. Il réutilise ce gradient
mis en cache, exige ensuite un vrai pas Armijo et une baisse stricte de
l'objectif. Le run de référence consomme 14 solves froids au total, avec un
pas CFD par solve et des tolérances relâchées.

## Adjoint discret stationnaire

`--gradient-method adjoint` sélectionne le système transposé du résidu
stationnaire. `--gradient-method finite-difference` reste le défaut et sert
de référence indépendante. Si `a` est le vecteur de forme normalisé, `u`
l'état conservatif adimensionné et `r(u,a)=0` le résidu stationnaire intégré
adimensionné, le gradient est calculé par

```text
A = ∂r/∂u
Aᵀ λ = (∂J/∂u)ᵀ
dJ/da = ∂J/∂a − λᵀ ∂r/∂a
```

Le calcul direct doit satisfaire la fenêtre stationnaire et un résidu
adimensionné maximum au plus égal à `1e-6`. Le dernier candidat conserve son
maillage et son champ pour le calcul du gradient sans nouveau solveur direct.
Pour construire `A` en CSR, des perturbations centrales de l'état sont
regroupées par coloration des dépendances du stencil P2/MUSCL. Les limites,
le flux de Riemann, le limiteur, les replis et les termes visqueux sont
réévalués par le même opérateur. Les forces de paroi sont différenciées face
par face sur le même support. GMRES redémarré et préconditionné ILU(0)
contrôle le résidu relatif du système transposé original à `1e-8`.

Les dérivées partielles de forme réemploient le stencil d'ordre deux de
`FiniteDifferenceObjective` sur `J−λᵀr` à état figé. Chaque perturbation
requiert un maillage conforme à la topologie de référence, un résidu et des
forces. Le pas est réglé par `--fd-step`. Un changement de stencil P2,
de branche du limiteur ou de repli physique peut affecter la différentiabilité.
Il faut alors comparer plusieurs amplitudes de perturbation et contrôler le
gradient par des différences finies totales. `adjoint.csv` publie le nombre
de couleurs, d'appels de résidu d'état, de maillages perturbés, d'itérations
linéaires et les écarts du système transposé et d'un contrôle directionnel
de `A`. L'échec du système linéaire arrête le calcul avec son résidu.

Le système transposé est testé sur un problème non symétrique manufacturé.
Sur le canal laminaire paramétré à 72 quadrilatères, les trois composantes
diffèrent d'au plus `1,05e-4` en relatif de six solves stationnaires
indépendants. À ce point, le mode adjoint utilise un solve direct, 46 couleurs,
370 appels de résidu d'état, six maillages de forme et neuf itérations GMRES
pour un résidu relatif de `4,83e-10`. Un pas Armijo en deux solves directs
abaisse `J` de `3,12219481` à `3,11996234`.

Sur le NACA multibloc à la résolution `0.5` (2 544 quadrilatères, Mach
`0.22`, incidence nulle, `mu=0.025 Pa.s`, `m=0.003`), le calcul direct
atteint `9,81e-7` en 105 300 pas. Le gradient initial utilise six
remaillages et 63 itérations GMRES pour un résidu relatif de `7,60e-10`.
L'écart directionnel de la jacobienne est de `2,08 %` sur ce cas. Le budget
d'un seul solve direct a limité cet essai au gradient initial.

Pour recalculer ce gradient et l'écrire dans `result.csv`, depuis la racine
avec un dossier de travail neuf :

```sh
OMP_NUM_THREADS=1 ./build/release/pde_optimize_naca \
  --gradient-method adjoint --work-directory "$(mktemp -d)/run" \
  --resolution 0.5 --mach 0.22 --angle-of-attack 0 --viscosity 0.025 \
  --initial-m 0.003 --lift-weight 0 --cfl 0.83 --max-steps 160000 \
  --sample-every 100 --window 3 --residual-tolerance 1e-6 \
  --max-evaluations 1 --gradient-tolerance 1e6
```

Le seuil de gradient de cette commande sert à s'arrêter au point initial,
après avoir écrit ses sensibilités.

La qualification sur un profil exige encore des solutions directes comparées
sur plusieurs maillages, un audit de sensibilité au pas de perturbation et
une référence indépendante pour les forces. Le gain dépend du coût du calcul
stationnaire, de la taille du stencil et de la convergence linéaire. Les
résultats du canal ne quantifient pas le gain sur une aile NACA.
