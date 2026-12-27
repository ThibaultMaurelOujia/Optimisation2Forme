# Consignes IA — couplage fluide-structure

- Les charges CFD proviennent toujours du flux de paroi actif, jamais d'une
  seconde reconstruction de pression.
- Une interface dite conforme possède une bijection arête par arête vérifiée
  géométriquement ; aucune arête absente n'est ignorée.
- Une séquence temporelle construit cette bijection une seule fois. Le cache
  doit refuser un autre maillage, un autre nombre de faces ou un ordre de
  charges différent au lieu de refaire silencieusement la recherche.
- Le transfert de production P2 répartit la force intégrée avec les poids
  `[1/6,2/3,1/6]` aux extrémités et au milieu partagé. Le P1 moitié-moitié reste
  un oracle ; les deux chemins doivent conserver résultante et moment à
  l'arrondi près.
- Les `WallFaceLoad` et les forces nodales restent en N/m. Le choix de
  `p_ref`, la conversion par l'épaisseur et l'assemblage du second membre
  appartiennent à l'orchestrateur, jamais à ce composant.
- Une sélection de tags vide signifie toutes les arêtes de frontière
  structurelles. Une sélection non vide doit elle aussi être entièrement
  couverte ; ne pas interpréter une interface partielle comme un succès.
- Toute future projection non conforme doit avoir un contrat distinct et
  prouver conservation, consistance et ordre. Elle ne doit pas relâcher la
  tolérance du transfert conforme jusqu'à masquer une incompatibilité.
- Le couplage actuel est statique et à sens unique CFD vers FEM. Ne pas le
  présenter comme un algorithme FSI bidirectionnel avant mouvement de maillage,
  relaxation et convergence d'interface vérifiés.
