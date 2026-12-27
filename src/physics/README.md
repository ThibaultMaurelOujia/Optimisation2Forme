# Composant physique compressible

Le composant `physics` définit les états primitifs et conservatifs d'un gaz
parfait, leurs conversions, la célérité du son, le flux d'Euler, HLLC et les
états fantômes des conditions limites.

Le farfield reconstruit les invariants de Riemann normaux pour les régimes
subsoniques et traite explicitement les branches supersoniques. Les parois
emploient un flux inviscide analytique de pression ; leurs états fantômes sont
réservés aux contributions diffusives.

Il ne connaît ni cellules, ni Gmsh, ni intégration temporelle. Les propriétés
de transport sont des paramètres physiques ; leur discrétisation appartient à
`src/numerics/`.
