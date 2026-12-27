# Composant maillage

Le composant `mesh` transforme une liste de polygones en topologie 2D compacte.
Le format actif accepte triangles et quadrilatères linéaires.

Les nœuds, cellules, faces, normales, aires, centres et moments centraux
surfaciques sont stockés par grandeur dans des tableaux contigus. Les
relations cellule→nœuds et cellule→faces utilisent des offsets CSR. Une face
possède une cellule propriétaire et éventuellement une voisine.

`analyze_mesh_quality` mesure la géométrie telle qu'elle est réellement
consommée par les volumes finis. Il sépare les qualités natives des triangles
et quadrilatères, puis rapporte des percentiles d'angles, rapport d'aspect,
non-orthogonalité, skewness et expansion entre cellules voisines. Il reconnaît
les parois par les mêmes noms provisoires que `pde_solve` et mesure aussi
l'alignement des cellules anisotropes avec la tangente de paroi et le courant
dans le sillage.

Les définitions sont les suivantes :

- triangle : `q = 4 sqrt(3) A / somme(l_i^2)` ;
- quadrilatère : minimum du jacobien mis à l'échelle aux quatre sommets ;
- non-orthogonalité : angle entre la normale de face et la droite joignant les
  centroïdes ;
- skewness : distance entre le centre de face et l'intersection de cette
  droite avec le plan de face, divisée par la longueur de face ;
- expansion normale : rapport des aires des deux cellules. Comme elles
  partagent la même face, il égale le rapport de leurs épaisseurs effectives
  `A / longueur_face` ;
- rapport d'aspect et grand axe : valeurs propres des moments surfaciques
  centraux de la cellule.

Ces grandeurs restent séparées : un grand rapport d'aspect n'est pas un défaut
si la cellule est volontairement alignée avec une paroi ou un sillage. L'outil
ne fabrique donc pas une note globale qui masquerait cette distinction.

Pour chaque extrême critique, le rapport conserve aussi son origine : cellule
et centroïde pour la qualité native, ou face, nœuds, cellules adjacentes et
centre de face pour non-orthogonalité, skewness, expansion et défauts de
paroi. En cas d'égalité, la première entité dans l'ordre compact est retenue ;
la localisation est donc déterministe.

Le générateur de carré triangulé sert uniquement aux tests et démonstrations ;
les maillages de production sont normalement importés par `src/io/`.
