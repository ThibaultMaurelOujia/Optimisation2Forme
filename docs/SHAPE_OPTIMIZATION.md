# Modernisation de l'optimisation de forme

## Héritage conservé

Le prototype historique a établi la chaîne conceptuelle état direct, adjoint,
gradient de forme, modification NACA et remaillage. L'objectif
`J = -CL + beta CD` et les paramètres de cambrure restent des cas d'usage.

## Profil droit de référence

Au commit `438f5cd`, le point de départ est un NACA 0012 symétrique,
corde horizontale et courant à 0°, à Mach 0,3. Dans la version actuelle,
utiliser les arguments suivants avec `pde_optimize_naca` pour retrouver ces
conditions initiales. Le nom du fichier de géométrie désigne une famille
paramétrable. La cambrure nulle sélectionne le profil 0012.

```text
--geometry meshes/naca2412_multiblock.geo
--initial-m 0 --initial-p 0.4 --initial-t 0.12
--angle-of-attack 0 --mach 0.3 --viscosity 1.8e-5
```

Le pilote fixe l'angle géométrique à 0°. L'option `--angle-of-attack 0`
remplace l'incidence du courant de 2,5° choisie par défaut. Pour générer
la géométrie directement avec Gmsh, imposer également `-setnumber angle_degrees 0`
et `-setnumber maximum_camber 0`. Le fichier `naca2412_high_angle_multiblock.geo`
est réservé aux essais à forte incidence. L'objectif et les variables libres
de la version actuelle diffèrent de ceux du prototype.

## Choisir le calcul CFD de chaque forme

L'option `--backend` de `pde_optimize_naca` et de `tools/run_free_form.py`
sélectionne l'intégration temporelle pour toutes les évaluations. Elle reste
indépendante du nombre de variables et de la méthode de gradient.

| Valeur | Calcul direct | Compilation du lanceur Python |
|---|---|---|
| `cpu` (par défaut) | Opérateur plan historique, OpenMP | `release` |
| `volume-cpu` | Opérateur volumique à une couche, OpenMP | `release` |
| `cuda` | Même couche et mêmes flux, intégration sur GPU NVIDIA | `cuda` |

Le calcul volumique extrude chaque section sur une couche de profondeur
unitaire avec symétrie sur les deux plans en z. Les flux sont décrits
dans [le guide du solveur volumique](VOLUME_FLUX.md). Pour isoler l'effet du
GPU, comparer `volume-cpu` et `cuda` à paramètres identiques. La reconstruction
et le pas de temps diffèrent du solveur plan historique.

Les contrôles de maillage, la vérification stationnaire, la recherche de
pas et L-BFGS restent sur CPU. Le calcul adjoint assemble la jacobienne
et les sensibilités géométriques sur CPU. Avec `--backend cuda`, le CPU
réévalue le résidu et les forces du même opérateur volumique à l'état
obtenu sur GPU. L'option `--adjoint-backend cpu` (par défaut) résout le
système linéaire avec GMRES. L'option `--adjoint-backend cuda` demande
une résolution QR creuse sur la carte. Ce choix exige la CFD CUDA et
`--gradient-method adjoint`. En différences finies, chaque
perturbation nécessitant une simulation directe utilise le mode choisi.
Les chronométrages à nombre de pas fixé ne mesurent donc pas la durée
d'une optimisation complète.

Depuis la racine du dépôt sous Windows, construire puis vérifier la commande
sans lancer de simulation avec les deux premières lignes. La dernière lance
l'optimisation et ouvre la fenêtre de suivi.

```powershell
cmake --workflow --preset cuda
py -3 tools/run_free_form.py --backend cuda --adjoint-backend cuda --dry-run
py -3 tools/run_free_form.py --backend cuda --adjoint-backend cuda --resolution 0.5 --threads 8
```

Le lanceur part du NACA 0012 droit à Mach 0,3. Par défaut, il utilise
10 contrôles par côté, 8 threads CPU, 20 itérations au maximum,
`--gradient-method adjoint`, `--resolution 0.5`, `--cfl 0.83` et
`--max-steps 160000` par évaluation. La résolution va de 0,5 à 4 par
demi-pas. Une valeur de CFL supérieure à 1 est refusée en monocouche.
`--no-viewer` permet un calcul sans fenêtre, avec les mêmes journaux.
L'absence de prise en charge CUDA provoque une erreur explicite.

## Déformation libre

`pde_optimize_naca --free-form N` construit une référence Gmsh une seule
fois avec `--initial-m`, `--initial-p` et `--initial-t`. Ces paramètres
décrivent uniquement le point de départ. Le vecteur de travail comporte
`2N` coefficients indépendants normalisés entre 0 et 1. La première moitié
agit sur l'extrados et la seconde sur l'intrados, du nez vers la fuite.
La valeur 0,5 reproduit exactement le maillage initial.

Chaque coefficient u correspond à une amplitude signée `(2u − 1) a c`,
avec a fixé par `--max-displacement` et c la corde. Une valeur supérieure
à 0,5 déplace la paroi vers le fluide. Des B-splines cubiques locales combinent
ces amplitudes le long de la corde. Les nœuds de spline suivent les quantiles
des stations de paroi. Deux coefficients supplémentaires fixés à zéro à
chaque extrémité imposent un déplacement et une pente nuls.

La direction normale est calculée sur la paroi de référence. Le déplacement
est prolongé dans le fluide par interpolation verticale depuis le même côté,
avec une extinction quintique à 0,4 corde. Les coordonnées sont toujours
reconstruites depuis la référence. Les moyennes conservatives et le champ
initial ne sont jamais repris du candidat précédent.

Le profil doit conserver une corde horizontale, un bord de fuite fini et
deux côtés ordonnés en x. L'épaisseur totale doit rester au moins égale à 50 %
de celle du départ à chaque abscisse. Un retournement, une cellule non convexe
ou une violation des seuils de qualité rend l'essai infaisable. Les indices,
les groupes de frontière, le nez et la fermeture du sillage restent fixes.
Cette méthode ne couvre ni les changements de topologie ni un départ sur cercle.

### Reproduire le cas à vingt variables

```sh
python3 tools/run_free_form.py --controls 10 --threads 8 --iterations 20
```

Le lanceur crée un dossier temporaire unique et imprime son chemin.
La commande suivante permet de revoir un dossier de calcul.

```sh
python3 tools/view_free_form.py /chemin/vers/run
```

- `backend.txt` indique le mode CFD utilisé. La fenêtre le lit aussi lors de
  la réouverture et peut afficher les anciens dossiers sans ce marqueur.
- `reference.msh` conserve le multibloc Gmsh initial.
- `evaluations.csv` associe les coefficients normalisés, le profil de référence,
  les qualités de maille et les forces à chaque essai. `feasible` indique que
  la valeur peut être évaluée. Seul `accepted.csv` identifie la référence
  (itération 0) et les points retenus après Armijo.
- `evaluation_XXXXXX_contour.csv` contient le contour réel du maillage dans
  l'ordre nez, extrados, bord de fuite, intrados, nez. Le fichier `.msh`
  associé est en MSH 2.2 ASCII avec les groupes de frontière du solveur.
  Une forme rejetée avant reconstruction peut ne pas avoir de fichier.
- `progress.csv` expose les échantillons de résidu et de forces dès leur mesure.
  `adjoint.csv` compte les perturbations géométriques effectuées en mémoire.
  Vingt contrôles intérieurs utilisent quarante perturbations sur champ figé,
  sans intégration temporelle supplémentaire pour chaque dérivée partielle.
- `result.csv` et `optimization_history.csv` sont écrits à la fin normale.
  Les colonnes `control_i_norm` et `gradient_i_norm` utilisent les coordonnées
  normalisées, avec une numérotation depuis zéro. Une interruption peut
  laisser seulement les journaux intermédiaires.

La qualité d'une direction proposée par l'adjoint doit être vérifiée par
différences finies indépendantes. Les changements de branche du limiteur,
la résolution et la non-stationnarité peuvent affecter sa précision.
L'obtention d'une direction ou d'un pas accepté n'établit pas l'optimalité.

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
stationnaire et s'applique par défaut en forme libre. Le mode
`--gradient-method finite-difference` reste le défaut pour les trois
paramètres NACA et sert de référence indépendante. Si `a` est le vecteur de forme normalisé, `u`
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
regroupées par coloration des dépendances du schéma choisi. Pour le solveur
plan, ces dépendances suivent la reconstruction P2/MUSCL. En monocouche,
les quatre variables conservatives planes décrivent la section à quantité
de mouvement z nulle. Le résidu dépend des cellules voisines jusqu'à deux
faces de distance, les forces de paroi jusqu'à une face. Les limites,
le flux de Riemann, le limiteur, les replis et les termes visqueux sont
réévalués par le même opérateur. Les forces de paroi sont différenciées face
par face sur le même support. Les deux solveurs linéaires contrôlent le
résidu relatif du système transposé original à `1e-8`.
Sur CPU, GMRES redémarré est préconditionné par ILU(0).
En monocouche sur CPU, une permutation de Cuthill–McKee inversée rapproche les
blocs voisins avant la construction du préconditionneur. Les quatre
composantes de chaque cellule restent groupées et la solution est rendue
dans l'ordre original.

Sur GPU, la [routine QR de cuSOLVER](https://docs.nvidia.com/cuda/archive/11.7.0/cusolver/index.html)
reçoit la transposée équilibrée en double précision dans la mémoire de la
carte. La factorisation peut demander beaucoup plus de mémoire que le CSR
initial. En cas de singularité, de manque de mémoire ou d'échec du contrôle,
le calcul s'arrête sans bascule vers le CPU.

Sur le NACA 0012 à Mach 0,3 et 0°, pour 2 544 cellules et 20 contrôles,
le premier champ atteint un résidu maximal de `9,75e-7` à 52 100 pas.
L'assemblage utilise 22 couleurs et 178 évaluations de résidu d'état.
Les 40 perturbations de forme réutilisent ce champ. Le contrôle de `A v`
donne un écart relatif de 0,00535 % avec le limiteur retenu.

Pendant le diagnostic, le coefficient de régularisation du limiteur était
0,3 au lieu de 3. À direction et pas de contrôle identiques (`2,5e-8`),
réduire le pas de différentiation de l'état
de `6e-6` à `1e-7` abaisse l'écart de `A v` de 26,5 % à 0,019 %.
Cette vérification ne porte que sur une direction à forme fixe.

Le pas adapté est indiqué dans la colonne `state_step` de `adjoint.csv`.
Si l'écart dépasse 0,1 % en monocouche, le programme reconstruit la
jacobienne à état et maillage constants avec un pas réduit. Le compteur
`state_residual_calls` inclut les essais supplémentaires. Aucun nouveau
calcul stationnaire n'est nécessaire. L'échec persistant du contrôle à
`1e-10` interrompt l'optimisation avant la résolution du système linéaire.
Ce choix est indépendant du pas des perturbations de forme `--fd-step`.

Les dérivées partielles de forme réemploient le stencil d'ordre deux de
`FiniteDifferenceObjective` sur `J−λᵀr` à état figé. Chaque perturbation
requiert un maillage conforme à la topologie de référence, un résidu et des
forces. Le pas est réglé par `--fd-step`. Un changement de stencil P2,
de branche du limiteur ou de repli physique peut affecter la différentiabilité.
Il faut alors comparer plusieurs amplitudes de perturbation et contrôler le
gradient par des différences finies totales. `adjoint.csv` publie le nombre
de couleurs, d'appels de résidu d'état, de maillages perturbés, d'itérations
linéaires et les écarts du système transposé et d'un contrôle directionnel
de `A`. Les champs `linear_backend` et `linear_seconds` indiquent le moteur
et le temps de résolution, avec transferts éventuels et contrôle du résidu.
Une résolution QR compte pour une opération, un second membre nul pour zéro.

Pour le système initial de 10 176 inconnues, trois résolutions successives
de la même matrice en Release sous Windows ont donné les mesures suivantes.

| Méthode | Premier appel | Deux appels suivants | Résidu relatif |
|---|---:|---:|---:|
| GMRES CPU | 0,218 s | 0,213 et 0,212 s | 8,02e-10 |
| QR sur RTX 2070 | 2,946 s | 1,461 et 1,473 s | 3,94e-14 |

L'écart relatif L2 des deux vecteurs adjoints est de `6,36e-10`. Le protocole
compare deux méthodes différentes sur ce seul système, hors assemblage et
hors marche en temps CFD. Les durées ne préjugent pas du coût des autres
résolutions de maillage.

Avec la même marche CFD CUDA, les deux solveurs adjoints acceptent la
première déformation. Le plus grand écart absolu sur les 20 contrôles
normalisés est de `2,90e-10`. Après 57 500 pas pour cette forme, les
deux calculs donnent `CL = 0,286742`, `CD = 0,026486` et `J = 0,101727`.
Cet accord au premier pas ne garantit pas la même suite de formes.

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
