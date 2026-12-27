# État du sous-projet acoustique 3D

Date de référence : 28 septembre 2026.

## Statut global

Le sous-projet contient un premier socle FDTD 3D structuré. Il est adapté à la
construction d'un oracle et à de petits cas de vérification, mais il ne
constitue pas encore un simulateur de chambre calibré ni un outil acoustique
qualifié jusqu'à 2 kHz.

Dans l'environnement actuel, les constructions CMake Debug, Release et
ASan/UBSan passent avec AppleClang fourni par les Command Line Tools autonomes,
sans l'application Xcode. Les douze tests C++ passent dans les trois
configurations. `nvcc` et un GPU CUDA sont absents ; le backend CUDA n'a été
ni compilé ni exécuté.

## Capacités présentes dans le code

- grille cartésienne 3D à pas éventuellement anisotrope, dimensions exactes et
  adressage aplati avec `x` contigu ;
- pression acoustique seule, équation d'onde linéaire et stencil à six voisins
  d'ordre nominal deux en espace et en temps ;
- pas de temps calculé depuis la limite CFL 3D et rejet d'une fraction hors de
  `]0,1]` ;
- oracle CPU en double, avec parcours OpenMP optionnel des listes disjointes de
  cellules intérieures et de bord ;
- voxelisation de boîtes solides axis-alignées et peinture de rectangles de
  matériau sur les six murs ;
- séparation préparée entre cellules intérieures et cellules de bord, sans CSR
  volumique ;
- parois rigides ou impédance spécifique réelle, constante et passive ;
- conversion documentée d'un coefficient d'absorption à incidence normale en
  impédance réelle ;
- source de Ricker à fréquence centrale réglable ;
- un ou plusieurs microphones, traces rangées par temps puis microphone ;
- export CSV des traces et VTK ASCII du champ final et du masque air/solide ;
- intégration rétrograde de Schroeder et régression large bande permettant une
  estimation T20 extrapolée en RT60 ;
- exécutable `pde_acoustics` pour une boîte rectangulaire à absorption uniforme :
  dimensions, pas, durée, CFL, Ricker, source, microphones répétables, backend
  et chemins de sortie sont réglables ; il publie avant calcul la taille, le
  pas effectif, `dt`, le nombre de pas, les points par longueur d'onde et une
  estimation minimale de mémoire ;
- scènes paramétriques et préprocesseur Python autonome :
  contrôle du schéma, aperçu Gmsh, voxelisation VTK, bundle `uint16` little-endian
  x-contigu et manifeste SHA-256 ;
- entrée avec linteau fermé, battant ouvert contre le mur de retour et
  embrasure distincte marquée `corridor_opening_proxy` ; ce marqueur reste une
  sémantique de préprocesseur, pas une condition radiative qualifiée ;
- catalogue paramétrique avec sorties isolées et provenance du scénario dans
  le manifeste.

## Contrats exécutés dans l'environnement actuel

- une pièce `4 × 3 × 2,5 m` au pas de `2 cm` contient exactement
  `3 750 000` cellules ;
- la conversion absorption/impédance reproduit le coefficient normal demandé ;
- la voxelisation partitionne les cellules d'air et de solide et construit les
  deux listes de calcul ;
- une cellule de bord mal classée comme intérieure est refusée avant qu'un
  stencil optimisé puisse accéder hors de la grille ;
- un champ uniforme reste exactement uniforme dans une boîte rigide ;
- une fraction CFL supérieure à un est refusée ;
- un mode axial suit la relation de dispersion discrète à la tolérance du test ;
- le mode axial sur les trois raffinements `nx=16/32/64` donne deux ordres
  observés strictement supérieurs à `1,8` ;
- une boîte rigide conserve l'énergie discrète avec une dérive relative
  inférieure à `5e-12` dans le cas testé ;
- une frontière résistive réduit l'énergie du cas modal testé ;
- une décroissance synthétique de RT60 `1,6 s` est retrouvée à `0,01 s` près
  par l'analyse de Schroeder.
- sans CUDA compilé, le contrat du stub annonce explicitement l'absence de
  périphérique ; sur une future construction CUDA, ce même test compare deux
  traces et le champ final au CPU si un GPU est présent.

Ces tests vérifient des contrats locaux et un premier ordre modal axial. Ils ne
démontrent pas encore l'ordre des modes obliques ou d'une géométrie voxelisée,
une précision absolue à 2 kHz, une loi de bord réaliste ni l'accord avec la
chambre de l'utilisateur.

## Préprocesseur géométrique

Le JSON est la source de vérité. Le `.geo` généré est un aperçu analytique pour
Gmsh, pas un maillage du solveur. Le VTK montre les voxels exacts sélectionnés
par le préprocesseur au pas choisi. Le bundle brut contient un identifiant
`uint16_le` par voxel, rangé avec `x` contigu, et six tableaux de matériaux de
paroi accompagnés d'un manifeste et d'empreintes.

Le dépôt fournit une [scène fictive](cases/bedroom/EXAMPLE.md) pour reproduire
la génération. Un relevé réel doit être fourni séparément.

Le format de scène ne contient pas encore de coefficient d'absorption ou
d'impédance. Le chargeur C++ du manifeste et des `.u16` reste à implémenter.
La CLI `pde_acoustics` simule une boîte vide à absorption uniforme.

Le marqueur `corridor_opening_proxy` ne doit pas être assimilé à une ouverture
physique par le futur chargeur. La frontière résistive actuelle n'est prouvée
que passive. Une condition radiative devra être validée sur onde sortante,
puis comparée à un tronçon de couloir explicite terminé par une PML/CPML.

## Backend CUDA

Le backend CUDA est écrit mais n'a été ni compilé par `nvcc`, ni exécuté sur
GPU dans l'environnement actuel. Il ne doit donc pas encore être qualifié.

Il utilise le même schéma en double, deux buffers volumiques ping-pong, un
marqueur compact d'un octet par voxel et une liste limitée aux cellules de
bord, sans CSR volumique ni atomique. Un noyau dense traite les cellules
intérieures et un noyau compact traite les bords. Les microphones sont
échantillonnés dans une trace résidente GPU puis copiés à la fin du run. Le
champ complet n'est rapatrié que pour la sortie finale.

L'API publique n'expose aucun type CUDA. `cuda_backend_compiled()` et
`available_cuda_devices()` séparent compilation et disponibilité matérielle.
La sélection `auto` emploie CUDA seulement si les deux sont vrais ; une demande
explicite `cuda` produit une erreur claire sinon. La trace complète doit tenir
en mémoire GPU. Chaque pas lance deux noyaux de mise à jour, puis un petit
noyau d'échantillonnage lorsque des microphones sont enregistrés.

Le projet accepte `ACOUSTICS_CUDA=AUTO|ON|OFF` et refuse `ON` lorsque `nvcc`
est absent.

La qualification exigera au minimum :

- compilation Release sur un GPU NVIDIA identifié ;
- comparaison des traces et du champ final avec l'oracle CPU ;
- tests de source, bords rigides et résistifs ;
- Compute Sanitizer sans erreur ;
- mesure reproductible du temps par cellule et par pas, transferts exclus et
  inclus séparément ;
- comportement explicite quand aucun périphérique compatible n'est présent.

## Capacités présentes mais non qualifiées

- un ordre modal axial supérieur à `1,8` est observé sur trois raffinements,
  mais l'ordre deux n'est pas encore établi sur les modes obliques, les bords
  résistifs et la géométrie voxelisée ;
- le modèle de bord résistif est passif sur le test actuel, mais n'est pas
  encore comparé à une référence analytique/publishée sur plusieurs angles et
  fréquences ;
- OpenMP est un chemin disponible, sans mesure de scaling acoustique consignée ;
- une scène paramétrique v0 du mobilier est définie et voxelisable, mais ses
  dimensions contiennent encore des hypothèses et elle n'est pas importable
  par le solveur ;
- le VTK permet une inspection hors ligne, pas une visualisation temps réel ;
- l'analyse RT est large bande et synthétique, pas une procédure ISO complète.
- la CLI ne construit actuellement qu'une boîte vide à absorption uniforme ;
  les primitives de scène pour objets et patches sont disponibles dans l'API
  C++ et dans le préprocesseur, mais le bundle n'est pas encore importé ;
- l'analyse RT existe dans la bibliothèque mais n'est pas encore appelée par
  la CLI.

## Non pris en charge

- impédances complexes ou dépendantes de la fréquence ;
- condition de rayonnement validée, PML/CPML et couloir explicite pour la
  porte ouverte ;
- filtres d'impédance/ADE et coefficients mesurés en tiers d'octave ;
- RT par bande, EDT, T30 et critères de qualité conformes à ISO 3382 ;
- modèle poreux volumique pour matelas, tapis ou rideau ;
- rideau décollé du mur et lame d'air résolue ;
- géométries inclinées ou courbes sub-voxel ;
- viscosité/thermoviscosité, humidité variable, absorption atmosphérique,
  écoulement moyen et acoustique non linéaire ;
- checkpoint/restart, visualisation temps réel ou streaming GPU ;
- import automatique d'un plan de chambre ;
- import C++ du JSON ou du bundle binaire généré par le préprocesseur ;
- coefficients acoustiques associés aux identifiants de matériau de la scène ;
- caractérisation et calibration de la réverbération haute fréquence mesurée ;
- validation contre une réponse impulsionnelle mesurée.

## Blocages et données manquantes pour la chambre

Un cas réel requiert un relevé de la géométrie et du mobilier, les matériaux
et leurs incertitudes, les positions de source et de réception, ainsi que les
réponses impulsionnelles brutes. Séparer les mesures utilisées pour la
calibration des absorptions de celles réservées à la validation.
