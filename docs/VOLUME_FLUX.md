# Flux compressible volumique

Le noyau [flux.hpp](../include/pde/volume/flux.hpp) de `pde::volume` manipule des
valeurs de face en double précision. Le maillage, la boucle sur les faces, le
rassemblement des résidus par cellule et l'intégration temporelle appartiennent
à l'appelant. Ce noyau est indépendant des entrées/sorties.

## Variables et unités

Le gaz parfait de rapport `gamma` et de constante `R` fournit
`p = (gamma - 1) (rho E - rho |v|² / 2)` et `a² = gamma p / rho`.
Les variables conservatives sont `[rho, rho u, rho v, rho w, rho E]`.
La viscosité dynamique `mu` est constante. La conductivité est
`k = mu gamma R / ((gamma - 1) Pr)`. À viscosité nulle, seules les équations
d'Euler sont actives.

Vérifier `valid(gas)` avant le calcul et `valid(primitive(state, gas))` à
chaque état utilisé. Une masse volumique ou une pression négative invalide
la solution. Aucun plancher n'est appliqué. Un fantôme impossible produit
un état invalide et une face invalide propage des valeurs non finies.
L'appelant doit arrêter l'avance en cas de non-finitude.

## Flux et stabilité

La normale unitaire `n` sort du propriétaire. La face renvoie par unité
d'aire le flux convectif HLLC avec vitesses de Davis, diminué du flux
visqueux. Les deux composantes tangentielles sont conservées dans chaque
état étoile. Les dénominateurs singuliers, un état étoile non physique ou
un flux étoile non fini déclenchent un repli local Rusanov. Intégrer une
seule fois par face et affecter des signes opposés aux deux cellules
voisines garantit la conservation intérieure.

Le gradient de Green–Gauss accumule les demi-sommes des primitives
adjacentes multipliées par la normale sortante et par le rapport aire sur
volume. La boucle soustrait la valeur centrale dans chaque contribution
pour rendre le gradient d'un état uniforme exactement nul. Pour la
diffusion, on corrige le gradient moyen `g` de chaque
vitesse et de la température dans la direction entre centres `d`.

```text
g_face = g + (q_droite - q_gauche - g.d) d / |d|²
tau    = mu [grad(v) + grad(v)^T - (2/3) div(v) I]
F_visc = [0, tau n, v_face.(tau n) + k grad(T).n]
```

La vitesse spectrale retournée pour chaque face est

```text
lambda = max(|u_n,g|+a_g, |u_n,d|+a_d)
         + 4 mu max(4/3, gamma/Pr) / (min(rho_g, rho_d) d.n).
dt_cellule = CFL volume / somme_faces(aire lambda)
```

Avec diffusion, `d.n` doit être strictement positif. Au bord on double le
vecteur du centre vers le centre de la face et on duplique le gradient
intérieur pour la correction. La stabilité dépend aussi du maillage et de
l'intégrateur. Le pas retenu au premier étage SSP-RK2 est le minimum sur
toutes les cellules. Cette estimation n'est pas une garantie de positivité.

## Conditions aux limites et efforts

- `Farfield` reprend les invariants de Riemann normaux du solveur plan.
  Les deux vitesses tangentielles et l'entropie viennent du côté amont
  indiqué par la vitesse normale reconstruite à la frontière. En régime
  supersonique on reprend tout l'état amont.
- `Inlet` impose la référence. `Extrapolation` recopie l'état intérieur.
- `NoSlipWall` inverse les trois vitesses du fantôme. `SlipWall` et
  `Symmetry` réfléchissent la seule composante normale et annulent la
  traction tangentielle. La composante normale visqueuse est conservée.
- Toutes ces parois sont immobiles et adiabatiques. Les flux de masse et
  d'énergie sont imposés exactement nuls, même sur une face oblique.
  Le flux de quantité de mouvement est `p n - tau n`. Multiplié par l'aire,
  il donne la force du fluide sur le solide en newtons en unités SI.
  Pour retrouver une force par unité d'envergure, diviser la résultante
  par la profondeur d'extrusion. Exclure les plans de symétrie du bilan
  des efforts sur le profil.

Sur une couche avec `w = 0`, les flux des deux plans de symétrie en z sont
opposés. Les faces latérales retrouvent les flux plans à traces identiques.
Les faces en z interviennent toujours dans l'estimation du pas de temps.

## Portée de la comparaison

`face_flux` emploie les états centrés, donc une convection d'ordre un.
`face_flux_reconstructed` accepte aussi des traces convectives fournies par
l'appelant. Par défaut, le solveur reconstruit les cinq primitives linéairement
avec un limiteur par variable fondé sur les extrema du voisinage de faces.
Les gradients visqueux restent non limités. Le gradient de Green–Gauss ne
reproduit ni la déconvolution P2 ni la limitation de l'ancien solveur plan. La fermeture
sous-maille Vreman et la linéarisation adjointe restent hors de ce noyau.
La comparaison des temps doit utiliser le même schéma volumique sur les
deux matériels. Une égalité entre flux HLLC plans et volumiques à traces
données ne prouve pas une égalité des trajectoires des deux solveurs.

[Les tests](../tests/volume_flux_tests.cpp) couvrent entre autres le flux
HLLC instantané du tube de Sod orienté en z, le contact stationnaire,
les régimes supersoniques, le flux plan historique, la conservation par
inversion d'une face oblique, le cisaillement de Couette, la conduction et
la compensation des deux plans de symétrie. Ces contrôles locaux ne
qualifient pas la convergence globale d'un écoulement autour du profil.
