# Consignes IA — schémas numériques

## Fichiers

- reconstruction : `reconstruction.cpp` et son en-tête public ;
- opérateur spatial : `compressible_fv.cpp` ;
- temps : `compressible_solver.cpp` ;
- définition normative : `docs/NUMERICS.md`.

## Invariants à préserver

- Le résidu retourné est intégré : `d(U*volume)/dt`, pas divisé par l'aire.
- La norme stationnaire part exclusivement de ce résidu intégré, forme
  `r=R/aire`, applique une L2 pondérée par l'aire, puis les échelles définies
  dans `docs/NUMERICS.md`. Ne pas mélanger résidu intégré et résidu volumique.
- Chaque face intérieure contribue avec des signes opposés aux deux cellules.
- Les charges de paroi réutilisent le flux de face actif. Ne jamais maintenir
  une seconde formule de pression ou de contrainte qui puisse diverger du
  résidu. Avec une normale sortant du fluide, la force sur le solide est la
  quantité de mouvement `p n - tau n` du flux.
- `WallFaceLoad` contient une force déjà intégrée par face et par unité
  d'envergure. Préserver identifiant, tag et séparation pression/visqueux ; le
  couplage ne doit pas retrouver ces informations par une recherche de nom.
- Le retrait optionnel d'une pression uniforme agit face par face uniquement
  sur `pressure_force` via `p_ref*n*longueur`. Il ne modifie ni le champ, ni le
  résidu, ni `viscous_force`, et refuse une pression de référence invalide.
- La reconstruction emploie des primitives ; la mise à jour reste conservative.
- Le champ temporel contient des moyennes conservatives. Toute reconstruction
  polynomiale doit intégrer les moments de cellule ; `Ubar` n'est pas `U(xc)`.
- Les primitives centrales viennent de la déconvolution conservative, puis les
  gradients primitifs de la jacobienne analytique. Ne pas ajuster directement
  `primitive(Ubar)`.
- Les poids P2 sont pré-calculés. Aucun QR, allocation ou expansion de stencil
  n'est autorisé pendant une évaluation du résidu.
- Un stencil P2 déficient est refusé explicitement ; tout futur repli P1 devra
  être optionnel, compté, documenté et testé.
- Une reconstruction non physique peut revenir à la moyenne locale, mais la
  solution finale non physique doit être refusée avec l'identité de cellule.
- Les gradients visqueux et limités ne doivent pas être confondus sans décision
  numérique explicite.
- Vreman emploie les gradients de vitesse P2 non limités et la métrique
  `G = 12 M`. Une métrique singulière ou non finie doit être refusée.
- Une face intérieure reçoit une unique viscosité SGS afin de conserver des
  contributions exactement opposées ; les politiques SGS de bord restent
  explicites dans `docs/NUMERICS.md`.
- Toute viscosité SGS active contribue aussi à la contrainte de pas diffusif.
- Les fonctions appelées par face n'allouent pas et ne recherchent pas de
  chaînes.
- La sélection d'une surface aérodynamique se fait par tags numériques hors de
  toute recherche de nom dans la boucle de faces. Une sélection vide désigne
  toutes les parois et une sélection sans face de paroi est refusée.
- Le résultat séquentiel reste l'oracle du parallélisme OpenMP actif. Une face
  est évaluée une seule fois dans le tampon, puis chaque cellule somme ses
  `cell_faces` dans leur ordre CSR. Ne pas remplacer ce rassemblement par des
  atomiques ni une réduction dont l'ordre dépend de l'ordonnanceur.
- L'ordonnancement OpenMP peut employer des paquets dynamiques fixes pour
  équilibrer les stencils et les cœurs hétérogènes, mais une itération garde
  exactement son ordre local de sommes. Aucune exception ne traverse une
  région et le test bit à bit 1/4/6 threads reste obligatoire.
- Un `StepObserver` est appelé hors des boucles chaudes, sur un champ constant,
  à l'état initial ou restauré puis après chaque pas terminé. Temps et numéro
  de pas sont absolus. Il ne porte aucune logique graphique dans le noyau.
- Un checkpoint est créé uniquement après un pas SSP-RK2 accepté, jamais entre
  ses deux étages. `restore` valide entièrement le champ avant de remplacer
  l'état courant et conserve l'horloge nécessaire aux programmes de frontière.
- `TimeIntegrationOptions::final_time` est absolu. Un temps final antérieur à
  l'horloge restaurée est refusé ; un temps égal produit un segment de zéro pas
  tout en notifiant l'observateur de l'état restauré.
- Le transfert grossier→fin reçoit deux maillages validés et un champ source
  physique. Il doit préserver l'uniforme bit à bit, conserver les quatre
  moyennes globales, compter tout donneur de repli et publier le facteur de
  positivité. Ne jamais le remplacer par une copie d'indices ou masquer une
  différence d'aire entre domaines.
- La correction de moyenne et la contraction de positivité sont globales. Ne
  pas les présenter comme une conservation locale par superposition
  géométrique ; un futur remap local aura un contrat et des tests distincts.
- Schlieren et vorticité réutilisent la reconstruction primitive P2 non
  limitée. Ne pas les remplacer par des différences de centroïdes P1 ni
  confondre leur normalisation d'affichage avec leur valeur physique exportée.

## Critères de modification

Tout changement de flux, gradient, limiteur, CFL ou intégrateur exige :

1. un test unitaire ciblé ;
2. conservation d'un état uniforme ;
3. mise à jour de `docs/NUMERICS.md` ;
4. reproduction des monômes et étude d'ordre sur vraies moyennes de cellule ;
5. Debug, Release et ASan/UBSan passants.

Ne pas annoncer un gain de performance depuis un build Debug. Ne pas annoncer
un ordre depuis la seule formule du schéma.

Une valeur de `CL/CD` n'est publiable qu'avec la convention de signe, la
référence `q_inf * longueur`, la direction du courant, le critère de
convergence directe et une étude de maillage.

Un arrêt stationnaire exige une fenêtre complète dont chaque résidu respecte
le seuil et dont les étendues de `CL/CD` sont stables. Ne jamais accepter le
dernier échantillon seul, une moyenne qui masque une oscillation ou le simple
épuisement de `maximum_steps`. L'historique et le statut
`converged`/`maximum_steps_reached` font partie du contrat de l'évaluation
directe ; l'appelant doit refuser un objectif issu du second statut.
