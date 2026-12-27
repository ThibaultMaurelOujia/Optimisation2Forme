# Méthodes numériques actives

## Modèle physique

Le jalon actif résout l'équation d'onde acoustique linéaire dans l'air au repos :

```text
∂²p/∂t² = c² ∇²p,
```

où `p` est la perturbation de pression en pascals et `c` la célérité du son.
La masse volumique intervient dans le module de compressibilité
`K = ρ c²`, l'impédance caractéristique `Z0 = ρ c` et les lois de bord.

Le modèle n'inclut ni pression absolue thermodynamique, ni écoulement moyen,
ni convection, ni acoustique non linéaire, ni pertes thermovisqueuses
volumiques. Les solides sont des obstacles surfaciques ; leur vibration n'est
pas résolue.

## Grille et opérateur spatial

La pression est placée au centre de chaque cellule cartésienne. Sur une cellule
d'air intérieure, le Laplacien est le stencil à sept points :

```text
Lh(p)i,j,k = (p(i+1,j,k) - 2p(i,j,k) + p(i-1,j,k)) / dx²
            + (p(i,j+1,k) - 2p(i,j,k) + p(i,j-1,k)) / dy²
            + (p(i,j,k+1) - 2p(i,j,k) + p(i,j,k-1)) / dz².
```

Il est centré et d'ordre nominal deux pour une solution régulière. Lorsqu'un
voisin est solide ou extérieur, sa contribution au Laplacien est omise, ce qui
correspond au flux normal nul de la partie rigide du traitement de bord. La
perte résistive est ajoutée séparément.

La géométrie voxelisée introduit une erreur en escalier qui n'est pas décrite
par le seul ordre du stencil.

## Intégration temporelle

Sans perte, le schéma leapfrog centré est :

```text
p(n+1) = 2 p(n) - p(n-1) + c² dt² Lh(p(n)) + s(n),
```

où `s(n)` est l'incrément de pression de la source à ce pas. Le schéma est
d'ordre nominal deux en temps.

Pour initialiser une pression `p(0)` avec une dérivée temporelle nulle, le
solveur reconstruit :

```text
p(-dt) = p(0) + 1/2 c² dt² Lh(p(0)).
```

L'oracle CPU utilise deux champs ping-pong. La nouvelle valeur écrase le champ
précédent de la même cellule ; aucun stencil ne lit les voisins temporels de ce
champ, puis les deux champs sont échangés en fin de pas.

## Condition CFL

La limite calculée est :

```text
dt_max = 1 / (c sqrt(dx⁻² + dy⁻² + dz⁻²)).
```

Le pas actif vaut `dt = CFL * dt_max`, avec `0 < CFL <= 1`. Une fraction hors
de cet intervalle est refusée. Pour une grille cubique de pas `h`, cela devient
`dt_max = h/(c sqrt(3))`.

Avec `c = 343,2 m/s` et `CFL = 0,95`, on obtient environ `31,96 µs` à `2 cm`
et `15,98 µs` à `1 cm`, soit environ `31 300` et `62 600` pas par seconde
simulée. Une décroissance de l'ordre de `1 à 2 s` exige donc approximativement
`31 300–62 600` pas à `2 cm` et `62 600–125 200` pas à `1 cm`. Ces valeurs sont
des estimations ; la CLI doit publier le pas effectif avant le calcul.

## Frontière résistive constante

Chaque face de bord porte une impédance acoustique spécifique réelle `Z > 0`.
Pour une cellule de volume `V`, la préparation calcule :

```text
β = Σf Af / (Zf V),
λ = 1/2 dt K β,
```

où la somme porte sur les faces touchant un mur ou un obstacle et
`K = ρc²`. La mise à jour active est :

```text
p(n+1) = [2p(n) - (1-λ)p(n-1) + c²dt²Lh(p(n)) + s(n)] / (1+λ).
```

Une impédance infinie donne `λ = 0` et une paroi rigide. Une impédance réelle
positive rend ce terme passif dans le test énergétique actuel.

Cette formulation est un premier amortissement local concentré sur les
cellules de bord. Elle ne représente ni la phase, ni les résonances, ni la
dépendance fréquentielle d'un matériau réel. Elle doit être remplacée ou
étendue par une formulation d'impédance numérique vérifiée avant de calibrer
le matelas, le tapis ou le rideau sur plusieurs bandes.

## Conversion absorption vers impédance

Le helper actif accepte un coefficient `α` d'absorption énergétique à incidence
normale et suppose un coefficient de réflexion réel, positif :

```text
|R| = sqrt(1 - α),
Z/Z0 = (1 + |R|) / (1 - |R|),
Z0 = ρc.
```

Pour `α = 0`, la paroi est rigide. Cette relation ne permet pas de reconstruire
une impédance complexe à partir d'un seul coefficient. Elle ne doit pas être
appliquée sans précaution à un coefficient de Sabine ou en champ diffus.

Des formulations FDTD d'impédance dépendante de la fréquence sont décrites,
par exemple, par [Kowalczyk et van Walstijn
(2010)](https://doi.org/10.1109/TASL.2010.2045179) et [Bilbao et al.
(2016)](https://doi.org/10.1109/TASLP.2015.2500018). Ces références guident la
roadmap ; elles ne décrivent pas une capacité déjà active.

## Source de Ricker

Pour une fréquence centrale `f0`, le générateur emploie :

```text
a(t) = π f0 (t - 4/f0),
s(t) = A [1 - 2a(t)²] exp[-a(t)²].
```

Les valeurs sont injectées comme incréments de pression. Une source ponctuelle
sur un voxel dépend du pas de grille ; les comparaisons absolues d'amplitude
entre raffinements demanderont une normalisation physique de source distincte.
Le RT d'un système linéaire est indépendant de l'amplitude tant que la plage
dynamique et l'arrondi restent suffisants.

## Dispersion et résolution

Pour un mode 1D aligné avec `x`, la relation discrète utilisée par le test est :

```text
sin(ω dt / 2) = (c dt / dx) sin(k dx / 2).
```

Le nombre de points par longueur d'onde vaut `Nλ = c/(f h)` sur une grille
cubique. À `2 kHz`, `Nλ ≈ 8,58` pour `h=2 cm` et `17,16` pour `h=1 cm`.
La dispersion dépend aussi de la direction de propagation et de la CFL. Aucune
valeur seuil ne remplace une mesure de phase sur plusieurs directions et un
raffinement du cas complet.

## Analyse de réverbération active

Pour une réponse impulsionnelle discrète `h[n]`, l'intégration rétrograde de
Schroeder est :

```text
E[n] = Σm>=n h[m]²,
L[n] = 10 log10(E[n] / E[0]).
```

Une droite est ajustée par défaut entre `-5 dB` et `-25 dB`. Sa pente `q < 0`
donne le temps extrapolé :

```text
RT60 = -60 / q.
```

Le code publie aussi `R²` et la plage d'échantillons. L'algorithme actuel est
large bande : il ne calcule pas encore un T20/T30 par tiers d'octave et ne
prétend pas appliquer tout le protocole ISO 3382-2. La méthode d'intégration
est issue de [Schroeder (1965)](https://doi.org/10.1121/1.1909343).

## Ordres revendiqués

- opérateur volumique : ordre nominal deux en espace ; un test modal axial sur
  `nx=16/32/64` observe deux taux successifs supérieurs à `1,8` ;
- intégration sans singularité de bord : ordre nominal deux en temps ;
- géométrie voxelisée : aucun ordre global revendiqué ;
- frontière résistive : passivité locale testée, ordre et précision de
  réflexion non encore qualifiés ;
- RT synthétique : exactitude testée sur une exponentielle, pas encore sur une
  réponse de pièce filtrée.

Ce premier résultat axial est consigné dans `STATUS.md`. La qualification
globale exige encore une régression sur plusieurs raffinements pour des modes
obliques et des cas avec frontière ou géométrie voxelisée.
