# LidarSurf

**Choisir une dalle LiDAR HD de l'IGN sur une carte OpenStreetMap, et l'explorer en 3D.**

LidarSurf te montre où sont les dalles LiDAR HD de l'IGN, télécharge celles que tu cliques et les affiche en relief. Tu peux enlever la végétation et les bâtiments, faire tourner le soleil pour révéler un ancien chemin ou une terrasse, et lire la position GPS sous le curseur.

Le programme est en français et tient dans **un seul fichier** (`lidar_surf.py`).

![Une dalle en 3D, couleurs par classe](docs/images/vue-3d.png)

![Des terrasses de 40 cm révélées par un soleil rasant](docs/images/relief-rasant.png)

> Ces images montrent un terrain d'essai artificiel, pas un lieu réel. Sur la seconde, les marches ne font que 40 cm.

## Ce que tu peux faire

- **Trouver une dalle** par un nom de lieu (sommet, lieu-dit, commune, adresse), des coordonnées GPS, ou en te promenant sur la carte. L'emprise exacte de chaque dalle est dessinée.
- **Télécharger et ouvrir** en un clic. Un téléchargement coupé reprend où il s'était arrêté.
- **Enlever la végétation et les bâtiments** pour voir le sol.
- **Régler le soleil** (direction, hauteur) et exagérer le relief pour faire sortir les détails.
- **Plaquer la carte OpenStreetMap** sur le relief.
- **Lire la position GPS** et l'altitude sous le curseur.
- **Imprimer** la vue sur une page A4.

## Démarrage rapide

Il te faut un PC avec Windows 10 ou 11 et [Python](https://www.python.org/downloads/) 3.9 ou plus récent. Une carte NVIDIA est facultative : elle accélère la préparation.

1. Installe Python en cochant **« Add python.exe to PATH »**.
2. Télécharge ce projet (bouton vert **Code → Download ZIP**) et décompresse-le.
3. Double-clique sur `installer_windows.bat`, une seule fois. Il installe les bibliothèques, et CUDA si une carte NVIDIA est présente.
4. Double-clique sur `lancer.bat` : la carte s'ouvre.

Tu peux aussi déposer des fichiers `.laz` sur `lancer.bat` : ils s'ouvrent directement en 3D.

## Les commandes de la vue 3D

| Commande | Effet |
|---|---|
| Glisser gauche / droit | tourner / déplacer |
| Molette | zoomer vers le curseur |
| Clic molette | coordonnées GPS du point |
| **V** / **B** | végétation / bâtiments |
| **O** | carte OpenStreetMap : au sol, partout, masquée |
| **C** | couleurs : classes, altitude, relief gris |
| Flèches | direction et hauteur du soleil |
| **+** / **-** | exagération du relief |
| **T** / **F** | points / triangles apparents |
| **R** / **Ctrl+P** | recentrer / imprimer |
| **H** | aide à l'écran |

Pour chercher un ancien chemin : **V**, puis **O** jusqu'à masquer la carte, puis **C** jusqu'au relief gris, et baisse le soleil avec la flèche du bas.

Les options et le dépannage sont dans [LISEZMOI.txt](LISEZMOI.txt).

## Bon à savoir

- Une dalle couvre 1 km² et peut peser plusieurs centaines de Mo : sa taille est indiquée avant le téléchargement.
- La surface a un sommet tous les 50 cm par défaut. Au sol, c'est la moyenne des points laser de la maille, ce qui réduit le bruit.
- En **beige grisé**, il n'y a aucun point laser (sous un bâtiment masqué, sur un plan d'eau) : la surface y est estimée d'après les bords, ce n'est pas une mesure.
- Si CUDA n'est pas utilisé, `diagnostic.bat` affiche la raison exacte. Tout fonctionne aussi sans.

## Ce qui est vérifié, et ce qui ne l'est pas

| | |
|---|---|
| **Vérifié** | lecture, surface et position GPS sur un terrain d'essai connu (écart-type de 3 cm au sol) ; Python 3.9 et 3.12 ; calage de la carte sur le relief ; reprise des téléchargements ; vue 3D et fichiers `.bat` avec un Python Windows, sous Wine |
| **Pas encore vérifié** | la version 2 sur une vraie carte NVIDIA, sur une vraie dalle IGN et avec les vrais serveurs OpenStreetMap ; la fenêtre de la carte sous Windows |

Un problème ? Ouvre une *issue* en collant ce qu'affiche `diagnostic.bat`.

## Données et services

- Nuages de points **LiDAR HD** et recherche de lieux : [IGN](https://cartes.gouv.fr/telechargement/IGNF_NUAGES-DE-POINTS-LIDAR-HD), Géoplateforme.
- Catalogue des dalles : Maison de la Télédétection (INRAE / IRD).
- Carte : © les contributeurs d'[OpenStreetMap](https://www.openstreetmap.org/copyright). LidarSurf ne demande que les morceaux de carte affichés et les garde sur ton disque, comme le veut le [règlement de ses serveurs](https://operations.osmfoundation.org/policies/tiles/).

Aucune licence libre n'a été choisie pour le code de LidarSurf : il est publié pour être lu et essayé, et tous les droits restent à son auteur.
