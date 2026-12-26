#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 LidarSurf 2 — LiDAR HD de l'IGN : choix des dalles sur carte + relief en 3D
================================================================================
 Tout est dans ce seul fichier :

   1. LA CARTE (OpenStreetMap)
      On cherche un lieu ou on se déplace à la souris, on voit l'emprise exacte
      de chaque dalle LiDAR HD, on clique celles que l'on veut, et le programme
      les télécharge puis les ouvre en 3D.

   2. LA VUE 3D
      Surface triangulée, éclairage réglable, filtrage végétation / bâtiments,
      position GPS sous le curseur, carte OpenStreetMap plaquée sur le relief,
      impression. Calculs sur carte NVIDIA (CUDA) si elle est disponible.

 Utilisation :
   python lidar_surf.py                      ouvre la carte
   python lidar_surf.py dalle.laz [...]      ouvre directement ces dalles en 3D
   python lidar_surf.py --diagnostic         vérifie l'installation et CUDA

 Options de la vue 3D :
   --points N      nombre de mailles visé (défaut : 4 millions par dalle, 8 au plus)
   --arete-max M   les trous plus larges que M mètres restent vides (défaut 100)
   --sans-cuda     force le calcul sur le processeur
================================================================================
"""

import argparse
import ctypes
import importlib.util
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from io import BytesIO
from pathlib import Path

VERSION = "2.0"

# La console Windows ne connaît pas toujours tous les caractères : on remplace
# plutôt que de planter.
for _flux in (sys.stdout, sys.stderr):
    try:
        _flux.reconfigure(errors="replace")
    except Exception:
        pass

_MODULES = {"numpy": "numpy", "laspy": "laspy", "lazrs": "lazrs", "pyproj": "pyproj",
            "moderngl": "moderngl", "moderngl_window": "moderngl-window",
            "pyglet": "pyglet", "PIL": "Pillow"}
if not getattr(sys, "frozen", False):
    _manquants = [p for m, p in _MODULES.items() if importlib.util.find_spec(m) is None]
    if _manquants:
        print("\nIl manque des bibliothèques Python : " + ", ".join(_manquants))
        print("Lancez installer_windows.bat, ou tapez cette commande :\n")
        print(f'  "{sys.executable}" -m pip install ' + " ".join(_manquants) + "\n")
        sys.exit(2)

import numpy as np
import laspy
import moderngl
import moderngl_window as mglw
from PIL import Image, ImageDraw, ImageFont
from pyproj import CRS, Transformer


# ============================================================================
#  RÉGLAGES
# ============================================================================
# Ces adresses peuvent être remplacées sans toucher au programme, dans
# ~/.lidarsurf/config.json : "url_tuiles", "url_geocodage", "url_catalogue".
AGENT = f"LidarSurf/{VERSION} (+https://github.com/skywalker14141-create/Lidar)"
URL_TUILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
ATTRIBUTION = "© les contributeurs d’OpenStreetMap"
URL_ATTRIBUTION = "https://www.openstreetmap.org/copyright"
URL_GEOCODAGE = "https://data.geopf.fr/geocodage/search"
URL_CATALOGUE = "https://api.stac.teledetection.fr/search"
COLLECTION = "lidarhd"
URL_SITE_IGN = "https://cartes.gouv.fr/telechargement/IGNF_NUAGES-DE-POINTS-LIDAR-HD"


class Config:
    """Petits réglages conservés d'une fois sur l'autre (~/.lidarsurf)."""

    def __init__(self):
        self.dossier = Path(os.environ.get("LIDARSURF_DOSSIER") or Path.home() / ".lidarsurf")
        self.fichier = self.dossier / "config.json"
        self.valeurs = {}
        try:
            self.valeurs = json.loads(self.fichier.read_text(encoding="utf-8"))
        except Exception:
            pass

    def lire(self, cle, defaut=None):
        return self.valeurs.get(cle, defaut)

    def ecrire(self, **valeurs):
        self.valeurs.update(valeurs)
        try:
            self.dossier.mkdir(parents=True, exist_ok=True)
            self.fichier.write_text(json.dumps(self.valeurs, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
        except OSError:
            pass


CONFIG = Config()


class ErreurLidar(Exception):
    """Erreur expliquée en clair à l'utilisateur."""


def milliers(n):
    return f"{int(n):,}".replace(",", " ")


# ============================================================================
#  CALCUL : CUDA (CuPy) SI POSSIBLE, SINON PROCESSEUR (NumPy)
# ============================================================================
def _preparer_dll_nvidia():
    """CuPy 13 (dernier compatible Python 3.9/3.10) ne cherche pas les DLL des
    paquets pip « nvidia-* » sous Windows : on lui indique où elles sont.
    Les CuPy plus récents les trouvent seuls (cuda-pathfinder)."""
    if os.name != "nt":
        return
    from importlib.metadata import PackageNotFoundError, version
    for paquet in ("cupy-cuda12x", "cupy-cuda13x", "cupy"):
        try:
            if int(version(paquet).split(".")[0]) >= 14:
                return
        except (PackageNotFoundError, ValueError):
            pass
    dossiers = []
    for base in dict.fromkeys(p for p in sys.path if p):
        try:
            dossiers += [d for d in Path(base, "nvidia").glob("*/bin") if d.is_dir()]
        except OSError:
            continue
    for d in dossiers:
        try:
            os.add_dll_directory(str(d))
        except OSError:
            pass
    if dossiers:
        os.environ["PATH"] = os.pathsep.join(map(str, dossiers)) + os.pathsep + os.environ.get("PATH", "")
    # Chargée par son chemin complet, une DLL est ensuite retrouvée par son nom.
    for d in dossiers:
        for motif in ("nvrtc-builtins64_*.dll", "nvrtc64_*_0.dll"):
            for dll in d.glob(motif):
                try:
                    ctypes.WinDLL(str(dll))
                except OSError:
                    pass


class Calcul:
    """Donne le module de calcul (cupy ou numpy) et bascule seul sur le
    processeur si la carte graphique refuse un calcul (mémoire, pilote…)."""

    def __init__(self):
        self.xp, self.cuda, self.raison, self.nom = np, False, "non testé", ""

    def initialiser(self, autoriser=True):
        if not autoriser:
            self.raison = "désactivé par --sans-cuda"
            return
        try:
            if importlib.util.find_spec("cupy") is None:
                self.raison = "CuPy n'est pas installé"
                return
            _preparer_dll_nvidia()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import cupy as cp
                if cp.cuda.runtime.getDeviceCount() < 1:
                    self.raison = "aucune carte NVIDIA détectée"
                    return
                if int(cp.arange(4).sum()) != 6:             # vrai calcul sur la carte
                    raise RuntimeError("résultat GPU incorrect")
                nom = cp.cuda.runtime.getDeviceProperties(0)["name"]
            self.nom = nom.decode() if isinstance(nom, bytes) else str(nom)
            self.xp, self.cuda, self.raison = cp, True, ""
        except Exception as e:
            self.raison = f"{type(e).__name__} : {str(e).splitlines()[0] if str(e) else ''}"

    def resume(self):
        return f"CUDA ({self.nom})" if self.cuda else f"processeur — {self.raison}"

    def executer(self, fonction, *args, **kw):
        """Appelle fonction(xp, …) ; recommence sur le processeur en cas d'échec CUDA."""
        if self.cuda:
            try:
                return fonction(self.xp, *args, **kw)
            except (ErreurLidar, laspy.errors.LaspyException, OSError):
                raise
            except Exception as e:
                self.raison = f"{type(e).__name__} : {str(e).splitlines()[0] if str(e) else ''}"
                print(f"\n  [CUDA] calcul refusé ({self.raison}) → reprise sur le processeur.")
                self.xp, self.cuda = np, False
            finally:
                self.liberer()
        return fonction(np, *args, **kw)

    def liberer(self):
        if self.xp is not np:
            try:
                self.xp.get_default_memory_pool().free_all_blocks()
                self.xp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass


CALCUL = Calcul()


def vers_numpy(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def maximum_en(xp, cible, indices, valeurs):
    """cible[indices] = max(cible[indices], valeurs), indices répétés compris."""
    if xp is np:
        np.maximum.at(cible, indices, valeurs)
    else:
        import cupyx
        cupyx.scatter_max(cible, indices, valeurs)


# ============================================================================
#  LECTURE DES DALLES
# ============================================================================
# Classes IGN : 1 non classé · 2 sol · 3/4/5 végétation · 6 bâtiment · 9 eau
# 17 tablier de pont · 64 sursol pérenne · 65 artefact · 66 points virtuels
# (sol reconstitué sous les ponts) · 67 divers bâtis
SOL, PONT, VEG, BAT, IGNORE = 0, 1, 2, 3, 255
GROUPE_DE_CLASSE = np.full(256, IGNORE, np.uint8)
for _c, _g in {2: SOL, 9: SOL, 66: SOL, 17: PONT, 3: VEG, 4: VEG, 5: VEG,
               6: BAT, 64: BAT, 67: BAT}.items():
    GROUPE_DE_CLASSE[_c] = _g
CLASSE_INTERPOLEE = 0            # maille sans point laser, estimée d'après ses voisines
TAILLE_BLOC = 5_000_000
MAILLES_MAX = 60_000_000


def crs_planimetrique(crs):
    """Partie horizontale d'un système composé (Lambert-93 + altitude IGN69…)."""
    if crs is None:
        return None
    crs = CRS(crs)
    return crs.sub_crs_list[0] if crs.sub_crs_list else crs


class Entete:
    """Ce qu'il faut savoir des fichiers avant de les lire."""

    def __init__(self, chemins):
        self.chemins = [str(c) for c in chemins]
        self.emprises, self.total, self.rgb, self.crs = [], 0, False, None
        for c in self.chemins:
            try:
                with laspy.open(c) as f:
                    h = f.header
                    crs = None
                    try:
                        crs = crs_planimetrique(h.parse_crs())
                    except Exception:
                        pass
                    noms = set(h.point_format.dimension_names)
                    self.emprises.append((h.x_min, h.y_min, h.x_max, h.y_max))
                    self.total += h.point_count
                    self.rgb |= "red" in noms
            except FileNotFoundError:
                raise ErreurLidar(f"Fichier introuvable : {c}")
            except Exception as e:
                raise ErreurLidar(f"{Path(c).name} est illisible ({e}). Le téléchargement "
                                  "est peut-être incomplet : supprimez-le et recommencez.")
            if crs is not None:
                if self.crs is not None and not crs.equals(self.crs, ignore_axis_order=True):
                    raise ErreurLidar("Ces dalles n'utilisent pas le même système de coordonnées : "
                                      "ouvrez-les séparément.")
                self.crs = self.crs or crs
        if self.crs is None:
            self.crs = CRS.from_epsg(2154)
            print("  [i] Système de coordonnées absent du fichier → Lambert-93 supposé.")
        if self.total == 0:
            raise ErreurLidar("Ces fichiers ne contiennent aucun point.")


class Grille:
    """Grille régulière (une maille = un sommet de la surface)."""

    def __init__(self, entete, points):
        e = np.array(entete.emprises)
        self.x0, self.y0 = math.floor(e[:, 0].min()), math.floor(e[:, 1].min())
        large, haut = e[:, 2].max() - self.x0, e[:, 3].max() - self.y0
        aire = float(((e[:, 2] - e[:, 0]) * (e[:, 3] - e[:, 1])).sum())
        if not points:
            points = min(4_000_000 * len(entete.chemins), 8_000_000)
        cellule = max(0.25, math.sqrt(max(aire, 1.0) / max(points, 1000)))
        cellule = max(cellule, math.sqrt(large * haut / MAILLES_MAX))
        self.cellule = math.ceil(cellule * 100 - 1e-6) / 100
        self.nx = max(2, int(math.ceil(large / self.cellule)))
        self.ny = max(2, int(math.ceil(haut / self.cellule)))
        # Centre local : garde la précision des nombres simples sur la carte graphique
        self.cx, self.cy = self.x0 + round(large / 2), self.y0 + round(haut / 2)
        # Zone réellement couverte par les dalles
        self.couvert = np.zeros((self.ny, self.nx), bool)
        for xa, ya, xb, yb in entete.emprises:
            i0, i1 = int((xa - self.x0) / self.cellule), int(math.ceil((xb - self.x0) / self.cellule))
            j0, j1 = int((ya - self.y0) / self.cellule), int(math.ceil((yb - self.y0) / self.cellule))
            self.couvert[j0:j1, i0:i1] = True


def lire_nuage(xp, entete, grille, progres):
    """Lit tous les points et les range dans la grille.
    Sol : position moyenne des points de la maille (réduit le bruit du laser).
    Végétation, bâtiments, ponts : point le plus haut de la maille.
    Renvoie {groupe: tableaux numpy} et le nombre de points par usage."""
    N, c = grille.nx * grille.ny, grille.cellule
    table = xp.asarray(GROUPE_DE_CLASSE)
    sol = {"n": xp.zeros(N, xp.float32), "x": xp.zeros(N, xp.float32), "y": xp.zeros(N, xp.float32),
           "z": xp.zeros(N, xp.float64), "cls": xp.zeros(N, xp.uint8)}
    hauts = {}
    couleurs = {}
    lus = ignores = 0
    zref = None

    def dernier(cle, idx):
        """Pour chaque maille touchée, un seul point : (maille, indice du point)."""
        gagnant = xp.full(N, -1, xp.int32)
        maximum_en(xp, gagnant, cle, idx)
        m = xp.nonzero(gagnant >= 0)[0]
        return m, gagnant[m]

    def ranger(ix, iy, fx, fy, z, cls, rgb, groupes, tout_sol=False):
        cle = iy * grille.nx + ix
        for g in ((SOL,) if tout_sol else (SOL, PONT, VEG, BAT)):
            s = xp.nonzero(groupes == g)[0]
            if not len(s):
                continue
            k = cle[s]
            if g == SOL:
                for nom, poids in (("n", None), ("x", fx), ("y", fy), ("z", z)):
                    sol[nom] += xp.bincount(k, None if poids is None else poids[s], N).astype(sol[nom].dtype)
                m, p = dernier(k, s.astype(xp.int32))
                sol["cls"][m] = cls[p]
            else:
                if g not in hauts:
                    hauts[g] = {"z": xp.full(N, -xp.inf, xp.float32), "x": xp.zeros(N, xp.float32),
                                "y": xp.zeros(N, xp.float32), "cls": xp.zeros(N, xp.uint8)}
                h, zs = hauts[g], z[s]
                maximum_en(xp, h["z"], k, zs)
                v = xp.nonzero(zs >= h["z"][k])[0]
                m, p = dernier(k[v], s[v].astype(xp.int32))
                h["x"][m], h["y"][m], h["cls"][m] = fx[p], fy[p], cls[p]
            if rgb is not None:
                if g not in couleurs:
                    couleurs[g] = xp.full((N, 3), 200, xp.uint8)
                couleurs[g][m] = rgb[p]

    def parcourir(tout_sol):
        nonlocal lus, ignores, zref
        lus = ignores = 0
        for chemin in entete.chemins:
            with laspy.open(chemin) as f:
                h = f.header
                (sx, sy, sz), (ox, oy, oz) = h.scales, h.offsets
                avec_rgb = "red" in set(h.point_format.dimension_names)
                # Origine entière : les soustractions se font sans perte sur des entiers
                X0, Y0 = round((grille.x0 - ox) / sx), round((grille.y0 - oy) / sy)
                rx, ry = X0 * sx + ox - grille.x0, Y0 * sy + oy - grille.y0
                if zref is None:
                    zref = float(round((h.z_min + h.z_max) / 2))
                for bloc in f.chunk_iterator(TAILLE_BLOC):
                    X = xp.asarray(np.ascontiguousarray(bloc.X))
                    Y = xp.asarray(np.ascontiguousarray(bloc.Y))
                    Z = xp.asarray(np.ascontiguousarray(bloc.Z))
                    cls = xp.asarray(np.ascontiguousarray(bloc.classification).astype(np.uint8))
                    rgb = None
                    if avec_rgb:
                        a = np.stack([np.asarray(bloc[n]) for n in ("red", "green", "blue")], 1)
                        rgb = xp.asarray((a >> 8 if a.max(initial=0) > 255 else a).astype(np.uint8))
                    fx = ((X - X0) * (sx / c) + rx / c).astype(xp.float32)
                    fy = ((Y - Y0) * (sy / c) + ry / c).astype(xp.float32)
                    ix = xp.clip(fx.astype(xp.int64), 0, grille.nx - 1)
                    iy = xp.clip(fy.astype(xp.int64), 0, grille.ny - 1)
                    fx, fy = fx - ix.astype(xp.float32) - .5, fy - iy.astype(xp.float32) - .5
                    z = (Z * sz + (oz - zref)).astype(xp.float32)
                    groupes = xp.zeros(len(cls), xp.uint8) if tout_sol else table[cls]
                    ranger(ix, iy, fx, fy, z, cls, rgb, groupes, tout_sol)
                    lus += len(cls)
                    ignores += int((groupes == IGNORE).sum())
                    progres(lus / entete.total)

    try:
        parcourir(False)
        if ignores >= 0.999 * max(lus, 1):
            print("\n  [i] Nuage non classé : tous les points sont utilisés comme sol.")
            parcourir(True)
    except (OSError, MemoryError):
        raise
    except laspy.errors.LaspyException as e:
        raise ErreurLidar(f"Lecture interrompue ({e}) : fichier sans doute incomplet.")
    except Exception as e:
        if type(e).__module__.startswith("lazrs"):
            raise ErreurLidar(f"Décompression impossible ({e}) : fichier sans doute incomplet.")
        raise

    n = xp.maximum(sol["n"], 1)
    resultat = {SOL: {"z": xp.where(sol["n"] > 0, (sol["z"] / n).astype(xp.float32), -xp.inf),
                      "x": sol["x"] / n, "y": sol["y"] / n, "cls": sol["cls"]}}
    resultat.update(hauts)
    for g, coul in couleurs.items():
        resultat[g]["rgb"] = coul
    resultat = {g: {k: vers_numpy(v) for k, v in d.items()} for g, d in resultat.items()}
    return resultat, zref, lus, ignores


# ============================================================================
#  SURFACE TRIANGULÉE
# ============================================================================
SOMMET = np.dtype([("pos", "f4", 3), ("nrm", "i2", 4), ("rgbc", "u1", 4)])       # 24 octets
FORMAT_SOMMET = "3f4 4i2 4f1"
COTE_TUILE = 128                                        # mailles par côté d'une tuile de rendu


def boucher_trous(xp, z, ok, niveaux):
    """Estime les mailles sans point à partir des voisines (pyramide de moyennes,
    puis lissage). Renvoie (z, ok) complétés."""
    pile, v, p = [], xp.where(ok, z, 0).astype(xp.float32), ok.astype(xp.float32)
    for _ in range(niveaux):
        if min(v.shape) < 2:
            break
        pile.append((v, p))
        ny, nx = v.shape
        ny2, nx2 = (ny + 1) // 2 * 2, (nx + 1) // 2 * 2
        s, w = xp.zeros((ny2, nx2), xp.float32), xp.zeros((ny2, nx2), xp.float32)
        s[:ny, :nx], w[:ny, :nx] = v * p, p
        s = s[::2, ::2] + s[1::2, ::2] + s[::2, 1::2] + s[1::2, 1::2]
        w = w[::2, ::2] + w[1::2, ::2] + w[::2, 1::2] + w[1::2, 1::2]
        v, p = xp.where(w > 0, s / xp.maximum(w, 1e-6), 0), xp.minimum(w, 1)
    while pile:
        fin, pf = pile.pop()
        ny, nx = fin.shape
        axes = []
        for n, m in ((ny, v.shape[0]), (nx, v.shape[1])):
            t = (xp.arange(n) + .5) / 2 - .5
            i = xp.floor(t).astype(xp.int64)
            axes.append((xp.clip(i, 0, m - 1), xp.clip(i + 1, 0, m - 1), (t - i).astype(xp.float32)))
        (j0, j1, tj), (i0, i1, ti) = axes
        tj = tj[:, None]
        plein = (p > 0).astype(xp.float32)

        def bilineaire(a):
            h = a[j0][:, i0] * (1 - ti) + a[j0][:, i1] * ti
            b = a[j1][:, i0] * (1 - ti) + a[j1][:, i1] * ti
            return h * (1 - tj) + b * tj
        w = bilineaire(plein)
        g = bilineaire(v * plein) / xp.maximum(w, 1e-6)
        v = xp.where(pf > 0, fin, g)
        p = xp.where(pf > 0, pf, (w > 1e-6).astype(xp.float32))
    trous = (p > 0) & ~ok
    if bool(trous.any()):                                # adoucit les raccords
        for _ in range(12):
            m = v.copy()
            m[1:-1, 1:-1] = (v[:-2, 1:-1] + v[2:, 1:-1] + v[1:-1, :-2] + v[1:-1, 2:]) / 4
            v = xp.where(trous, m, v)
    return v, p > 0


def construire_surface(xp, groupes, grille, voir_veg, voir_bat, trou_max):
    """Assemble les groupes visibles et triangule la grille.
    Renvoie un dictionnaire de tableaux numpy prêts pour la carte graphique."""
    ny, nx, c = grille.ny, grille.nx, grille.cellule
    choix = [g for g, voir in ((SOL, True), (PONT, True), (VEG, voir_veg), (BAT, voir_bat))
             if voir and g in groupes]
    z = xp.full(ny * nx, -xp.inf, xp.float32)
    fx, fy = xp.zeros(ny * nx, xp.float32), xp.zeros(ny * nx, xp.float32)
    cls = xp.zeros(ny * nx, xp.uint8)
    rgb = xp.full((ny * nx, 3), 200, xp.uint8) if any("rgb" in groupes[g] for g in choix) else None
    for g in choix:                                      # le plus haut l'emporte
        d = {k: xp.asarray(v) for k, v in groupes[g].items()}
        m = d["z"] > z
        z, fx, fy = xp.where(m, d["z"], z), xp.where(m, d["x"], fx), xp.where(m, d["y"], fy)
        cls = xp.where(m, d["cls"], cls)
        if rgb is not None and "rgb" in d:
            rgb = xp.where(m[:, None], d["rgb"], rgb)
        del d
    z, cls = z.reshape(ny, nx), cls.reshape(ny, nx)
    ok = z > -xp.inf
    if int(ok.sum()) < 3:
        raise ErreurLidar("Pas assez de points visibles pour construire une surface.")

    niveaux = max(0, int(math.ceil(math.log2(max(trou_max / c, 1)))))
    z, plein = boucher_trous(xp, z, ok, niveaux)
    plein &= xp.asarray(grille.couvert)
    # Les sommets restent près du centre de leur maille (écart ≤ 1/4 de maille,
    # sous la précision du relevé) : aucun triangle ne peut se retourner.
    fx = xp.clip(xp.where(ok, fx.reshape(ny, nx), 0), -.24, .24)
    fy = xp.clip(xp.where(ok, fy.reshape(ny, nx), 0), -.24, .24)
    px = (xp.arange(nx, dtype=xp.float32)[None, :] + .5 + fx) * c + (grille.x0 - grille.cx)
    py = (xp.arange(ny, dtype=xp.float32)[:, None] + .5 + fy) * c + (grille.y0 - grille.cy)
    px, py = px.astype(xp.float32), py.astype(xp.float32)
    # Maille vide au contact de mailles mesurées : même classe que sa voisine.
    # Plus loin (3 mailles et au-delà) : signalée comme « estimée ».
    cls, connue = xp.where(ok, cls, CLASSE_INTERPOLEE), ok
    for _ in range(3):
        c2, k2 = cls.copy(), connue.copy()
        for vers, de in (((slice(1, None),), (slice(None, -1),)), ((slice(None, -1),), (slice(1, None),)),
                         ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                         ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
            m = connue[de] & ~k2[vers]
            c2[vers], k2[vers] = xp.where(m, cls[de], c2[vers]), k2[vers] | m
        cls, connue = c2, k2

    # Normales : pente entre voisins de part et d'autre
    def voisins(a, dj, di):
        b = a.copy()
        if di > 0: b[:, :-1] = xp.where(plein[:, 1:], a[:, 1:], a[:, :-1])
        if di < 0: b[:, 1:] = xp.where(plein[:, :-1], a[:, :-1], a[:, 1:])
        if dj > 0: b[:-1] = xp.where(plein[1:], a[1:], a[:-1])
        if dj < 0: b[1:] = xp.where(plein[:-1], a[:-1], a[1:])
        return b
    ux, uy, uz = (voisins(a, 0, 1) - voisins(a, 0, -1) for a in (px, py, z))
    wx, wy, wz = (voisins(a, 1, 0) - voisins(a, -1, 0) for a in (px, py, z))
    n1, n2, n3 = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
    longueur = xp.sqrt(n1 * n1 + n2 * n2 + n3 * n3)
    nul = longueur < 1e-9
    n3, longueur = xp.where(nul, 1, n3), xp.where(nul, 1, longueur)
    nrm = [vers_numpy(xp.rint(a / longueur * 32767).astype(xp.int16)) for a in (n1, n2, n3)]
    del ux, uy, uz, wx, wy, wz, n1, n2, n3, longueur, nul, ok

    # Sommets rangés par tuile : on ne dessinera que les tuiles visibles
    ntx = -(-nx // COTE_TUILE)
    tuile = ((xp.arange(ny) // COTE_TUILE)[:, None] * ntx + (xp.arange(nx) // COTE_TUILE)[None, :]).astype(xp.int32)
    ids = xp.nonzero(plein.ravel())[0]
    ids = ids[xp.argsort(tuile.ravel()[ids], kind="stable")]
    numero = xp.full(ny * nx, -1, xp.int32)
    numero[ids] = xp.arange(len(ids), dtype=xp.int32)
    numero = numero.reshape(ny, nx)

    # Deux triangles par carré de 4 sommets, coupé selon la diagonale la plus plate
    a, b, d, e = numero[:-1, :-1], numero[:-1, 1:], numero[1:, 1:], numero[1:, :-1]
    za, zb, zd, ze = z[:-1, :-1], z[:-1, 1:], z[1:, 1:], z[1:, :-1]
    ad = xp.abs(za - zd) <= xp.abs(zb - ze)              # diagonale a-d, sinon b-e
    ad = xp.where((b < 0) | (e < 0), True, xp.where((a < 0) | (d < 0), False, ad))
    t1 = xp.stack([a, b, xp.where(ad, d, e)], -1)
    t2 = xp.stack([xp.where(ad, a, b), d, e], -1)
    F = xp.stack([t1, t2], 2).reshape(-1, 3)
    tf = xp.repeat(tuile[:-1, :-1].ravel(), 2)
    bons = xp.nonzero((F >= 0).all(1))[0]
    del a, b, d, e, za, zb, zd, ze, ad, t1, t2
    bons = bons[xp.argsort(tf[bons], kind="stable")]
    F, tf = vers_numpy(F[bons]).astype(np.uint32), vers_numpy(tf[bons])
    if not len(F):
        raise ErreurLidar("Aucun triangle : les points sont trop dispersés.")

    ids_np = vers_numpy(ids)
    S = np.empty(len(ids_np), SOMMET)
    z = vers_numpy(z)
    for k, t in enumerate((vers_numpy(px), vers_numpy(py), z)):
        S["pos"][:, k] = t.ravel()[ids_np]
    for k in range(3):
        S["nrm"][:, k] = nrm[k].ravel()[ids_np]
    S["nrm"][:, 3] = 0
    S["rgbc"][:, :3] = 200 if rgb is None else vers_numpy(rgb)[ids_np]
    S["rgbc"][:, 3] = vers_numpy(cls).ravel()[ids_np]

    # Table des tuiles : première entrée, nombre, boîte englobante
    def plages(t):
        debut = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
        return t[debut], debut, np.diff(np.r_[debut, len(t)])
    tt, debut, nombre = plages(tf)
    zt = S["pos"][:, 2][F]
    zmin = np.minimum.reduceat(zt.min(1), debut)
    zmax = np.maximum.reduceat(zt.max(1), debut)
    i, j = tt % ntx, tt // ntx
    cote = COTE_TUILE * c
    bx, by = i * cote + grille.x0 - grille.cx, j * cote + grille.y0 - grille.cy
    boites = (np.stack([bx, by, zmin], 1).astype(np.float64),
              np.stack([bx + cote + c, by + cote + c, zmax], 1).astype(np.float64))
    zg = np.where(vers_numpy(plein), z, np.nan).astype(np.float32)
    return dict(sommets=S, faces=F, debut=debut, nombre=nombre, boites=boites, altitudes=zg,
                zmin=float(np.nanpercentile(zg[::7, ::7], .5)) if zg.size > 5000 else float(np.nanmin(zg)),
                zmax=float(np.nanpercentile(zg[::7, ::7], 99.5)) if zg.size > 5000 else float(np.nanmax(zg)))


# ============================================================================
#  RÉSEAU : REQUÊTES, TUILES OPENSTREETMAP, LIEUX, CATALOGUE DES DALLES
# ============================================================================
def ouvrir_url(url, entetes=None, delai=20):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": AGENT, **(entetes or {})}), timeout=delai)


def lire_json(url, delai=30):
    with ouvrir_url(url, {"Accept": "application/json"}, delai) as r:
        return json.loads(r.read().decode("utf-8"))


def explication_reseau(e):
    if isinstance(e, urllib.error.HTTPError):
        return f"le service a répondu « {e.code} {e.reason} »"
    if isinstance(e, urllib.error.URLError):
        return f"connexion impossible ({e.reason})"
    if isinstance(e, TimeoutError):
        return "le service met trop de temps à répondre"
    return str(e) or type(e).__name__


class CacheTuiles:
    """Tuiles de carte, gardées sur le disque aussi longtemps que le serveur le
    demande (au moins 7 jours s'il ne dit rien), puis revalidées."""

    def __init__(self):
        self.url = CONFIG.lire("url_tuiles", URL_TUILES)
        nom = re.sub(r"[^a-zA-Z0-9]+", "_", urllib.parse.urlsplit(self.url).netloc) or "tuiles"
        self.dossier = CONFIG.dossier / "tuiles" / nom
        self.erreur = None

    def lire(self, z, x, y):
        """Octets PNG de la tuile, ou None si elle est inaccessible."""
        image = self.dossier / str(z) / str(x) / f"{y}.png"
        fiche = image.with_suffix(".json")
        contenu, infos = None, {}
        try:
            contenu = image.read_bytes()
            infos = json.loads(fiche.read_text())
        except (OSError, ValueError):
            pass
        if contenu and infos.get("expire", 0) > time.time():
            return contenu
        entetes = {}
        if contenu:
            if infos.get("etag"):
                entetes["If-None-Match"] = infos["etag"]
            if infos.get("modifie"):
                entetes["If-Modified-Since"] = infos["modifie"]
        try:
            with ouvrir_url(self.url.format(z=z, x=x, y=y), entetes) as r:
                contenu, h = r.read(), r.headers
        except urllib.error.HTTPError as e:
            if e.code != 304:
                self.erreur = explication_reseau(e)
                return contenu
            h = e.headers
        except Exception as e:
            self.erreur = explication_reseau(e)
            return contenu
        self.erreur = None
        infos = {"expire": self._expiration(h), "etag": h.get("ETag") or infos.get("etag"),
                 "modifie": h.get("Last-Modified") or infos.get("modifie")}
        try:
            image.parent.mkdir(parents=True, exist_ok=True)
            tmp = image.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(contenu)
            os.replace(tmp, image)
            fiche.write_text(json.dumps(infos))
        except OSError:
            pass
        return contenu

    @staticmethod
    def _expiration(h):
        m = re.search(r"max-age=(\d+)", h.get("Cache-Control") or "")
        if m:
            return time.time() + int(m.group(1))
        try:
            return parsedate_to_datetime(h.get("Expires")).timestamp()
        except Exception:
            return time.time() + 7 * 86400


def lonlat_vers_monde(lon, lat):
    """Projection des cartes web : (0,0) en haut à gauche, (1,1) en bas à droite."""
    lat = np.clip(lat, -85.0511, 85.0511)
    return ((np.asarray(lon) + 180) / 360,
            (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2)


def monde_vers_lonlat(x, y):
    return x * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y))))


def metres_par_pixel(lat, z):
    return 40075016.686 * math.cos(math.radians(lat)) / (256 * 2 ** z)


_NOMBRE = r"[-+]?\d+(?:[.,]\d+)?"


def lire_coordonnees(texte):
    """Reconnaît « 44.0356, 5.6389 », « 44,0356 5,6389 », « 44°02'08"N 5°38'20"E »
    ou des coordonnées Lambert-93. Renvoie (lon, lat) ou None."""
    t = texte.strip().replace("’", "'").replace("″", '"').replace("′", "'").replace("''", '"')
    dms = re.findall(r"(\d+(?:[.,]\d+)?)\s*°\s*(?:(\d+(?:[.,]\d+)?)\s*'\s*)?(?:(\d+(?:[.,]\d+)?)\s*\"\s*)?([NSEOWnseow])", t)
    if len(dms) == 2:
        v = {}
        for d, m, s, h in dms:
            f = [float((q or "0").replace(",", ".")) for q in (d, m, s)]
            h = h.upper()
            v["lat" if h in "NS" else "lon"] = (f[0] + f[1] / 60 + f[2] / 3600) * (-1 if h in "SOW" else 1)
        return (v["lon"], v["lat"]) if len(v) == 2 else None
    m = re.fullmatch(rf"\s*({_NOMBRE})\s*°?\s*[,;\s]\s*({_NOMBRE})\s*°?\s*", t)
    if not m:
        return None
    a, b = (float(q.replace(",", ".")) for q in m.groups())
    if 50_000 < a < 1_400_000 and 6_000_000 < b < 7_300_000:
        return Transformer.from_crs(2154, 4326, always_xy=True).transform(a, b)
    if abs(a) > 90 or abs(b) > 180:
        return None
    if -10 <= a <= 11 and 41 <= b <= 52:                 # donné dans l'ordre lon, lat
        a, b = b, a
    return b, a


_TYPES = {"housenumber": "adresse", "street": "rue", "locality": "lieu-dit", "municipality": "commune"}


def chercher_lieu(texte):
    """Lieux correspondants (sommets, lieux-dits, communes ET adresses), les
    meilleurs d'abord : [{nom, detail, lon, lat}]."""
    c = lire_coordonnees(texte)
    if c:
        return [dict(nom=f"{c[1]:.5f}, {c[0]:.5f}", detail="coordonnées", lon=c[0], lat=c[1])]
    url = CONFIG.lire("url_geocodage", URL_GEOCODAGE) + "?" + urllib.parse.urlencode(
        {"q": texte[:200], "index": "poi,address", "limit": 10}, safe=",")
    return analyser_lieux(lire_json(url), texte)


def analyser_lieux(donnees, texte=""):
    def premier(v):
        return (v[0] if v else "") if isinstance(v, list) else (v or "")
    lieux, vus = [], set()
    for f in donnees.get("features", []):
        p, (lon, lat) = f.get("properties", {}), f["geometry"]["coordinates"][:2]
        if p.get("_type") == "poi" or "toponym" in p:
            nom = p.get("toponym") or premier(p.get("name")) or texte
            detail = [premier(p.get("category")), premier(p.get("city")), premier(p.get("depcode"))]
        else:
            nom = p.get("label") or p.get("name") or texte
            detail = [_TYPES.get(p.get("type"), ""), p.get("context", "").split(",")[0].strip()]
        detail = " · ".join(dict.fromkeys(d for d in detail if d and d != nom))
        cle = (nom, detail)
        if cle not in vus:
            vus.add(cle)
            lieux.append(dict(nom=nom, detail=detail, lon=lon, lat=lat))
    return lieux


class Dalle:
    """Une dalle LiDAR HD du catalogue."""

    def __init__(self, item):
        lien = lien_laz(item.get("assets") or {})
        if not lien:
            raise ValueError("pas de fichier LAZ")
        p = item.get("properties") or {}
        self.id = item.get("id") or lien["href"].rsplit("/", 1)[-1]
        self.url = lien["href"]
        self.nom = urllib.parse.unquote(urllib.parse.urlsplit(self.url).path.rsplit("/", 1)[-1])
        self.taille = int(lien.get("file:size") or 0)
        self.points = int(p.get("pc:count") or p.get("lidarhd:nombre_points") or 0)
        self.date = str(p.get("lidarhd:date_fin_acquisition") or p.get("datetime")
                        or p.get("end_datetime") or "")[:10]
        g = item.get("geometry") or {}
        anneau = g.get("coordinates") or []
        if g.get("type") == "MultiPolygon":
            anneau = anneau[0]
        if anneau:
            self.contour = [(q[0], q[1]) for q in anneau[0]]
        else:
            x0, y0, x1, y1 = item["bbox"][0], item["bbox"][1], item["bbox"][-2], item["bbox"][-1]
            if len(item["bbox"]) == 6:
                x0, y0, x1, y1 = item["bbox"][0], item["bbox"][1], item["bbox"][3], item["bbox"][4]
            self.contour = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        m = re.search(r"_(\d{4})_(\d{4})_", self.nom)
        self.repere = f"{m.group(1)}-{m.group(2)}" if m else self.id[:22]

    def contient(self, lon, lat):
        dedans, c = False, self.contour
        for (x1, y1), (x2, y2) in zip(c, c[1:] + c[:1]):
            if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
                dedans = not dedans
        return dedans

    def chemin(self, dossier):
        """Fichier de cette dalle. Deux blocs voisins peuvent livrer le même nom
        de fichier : la taille annoncée permet de ne pas les confondre."""
        simple = dossier / self.nom
        if simple.is_file() and self.taille and simple.stat().st_size == self.taille:
            return simple
        ext = ".copc.laz" if self.nom.lower().endswith(".copc.laz") else ".laz"
        return dossier / (re.sub(r"[^\w.-]", "_", self.id) + ext)

    def presente(self, dossier):
        c = self.chemin(dossier)
        return c.is_file() and (not self.taille or c.stat().st_size == self.taille)


def lien_laz(assets):
    for a in assets.values():
        if isinstance(a, dict) and urllib.parse.urlsplit(a.get("href", "")).path.lower().endswith(".laz"):
            return a
    return None


def chercher_dalles(ouest, sud, est, nord, maximum=2000):
    """Toutes les dalles du catalogue dans ce rectangle (pages suivantes comprises)."""
    url = CONFIG.lire("url_catalogue", URL_CATALOGUE) + "?" + urllib.parse.urlencode(
        {"collections": COLLECTION, "bbox": f"{ouest:.5f},{sud:.5f},{est:.5f},{nord:.5f}",
         "limit": 100}, safe=",")
    dalles, vues = [], set()
    while url and url not in vues and len(dalles) < maximum:
        vues.add(url)
        page = lire_json(url)
        for item in page.get("features", []):
            try:
                dalles.append(Dalle(item))
            except (ValueError, KeyError, TypeError, IndexError):
                continue
        url = next((l.get("href") for l in page.get("links", [])
                    if l.get("rel") == "next" and l.get("method", "GET").upper() == "GET"), None)
    return dalles


class Annulation(Exception):
    pass


def telecharger(dalle, dossier, progres, arret):
    """Télécharge une dalle (reprend là où un essai précédent s'est arrêté).
    Le fichier ne prend son nom définitif qu'une fois complet et vérifié."""
    chemin = dalle.chemin(dossier)
    if dalle.presente(dossier):
        progres(dalle.taille)
        return chemin
    dossier.mkdir(parents=True, exist_ok=True)
    partiel = chemin.with_name(chemin.name + ".part")
    for essai in range(4):
        deja = partiel.stat().st_size if partiel.exists() else 0
        if dalle.taille and deja > dalle.taille:
            partiel.unlink()
            deja = 0
        try:
            if not (dalle.taille and deja == dalle.taille):
                with ouvrir_url(dalle.url, {"Range": f"bytes={deja}-"} if deja else None, 60) as r:
                    if r.status != 206:
                        deja = 0
                    attendu = deja + int(r.headers.get("Content-Length") or 0)
                    with open(partiel, "ab" if deja else "wb") as f:
                        while True:
                            if arret.is_set():
                                raise Annulation()
                            bloc = r.read(1 << 18)
                            if not bloc:
                                break
                            f.write(bloc)
                            deja += len(bloc)
                            progres(deja)
                if attendu and deja < attendu:
                    raise OSError("connexion coupée")
            with open(partiel, "rb") as f:
                if f.read(4) != b"LASF":
                    partiel.unlink()
                    raise ErreurLidar("le serveur n'a pas renvoyé un fichier LAZ")
            os.replace(partiel, chemin)
            return chemin
        except (Annulation, ErreurLidar):
            raise
        except Exception as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 416 and partiel.exists():
                partiel.unlink()
            elif isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410):
                raise
            elif isinstance(e, OSError) and getattr(e, "errno", None) == 28:
                raise ErreurLidar("le disque est plein")
            if essai == 3:
                raise
            if arret.wait(2 * (essai + 1)):
                raise Annulation()


# ============================================================================
#  VUE 3D — SHADERS
# ============================================================================
COULEURS_GLSL = """
vec3 couleur_classe(int c) {
    if (c == 3)                         return vec3(0.52, 0.72, 0.34);  // végétation basse
    if (c == 4)                         return vec3(0.33, 0.60, 0.27);  // végétation moyenne
    if (c == 5)                         return vec3(0.16, 0.46, 0.19);  // végétation haute
    if (c == 6 || c == 64 || c == 67)   return vec3(0.47, 0.31, 0.19);  // bâtiments : brun
    if (c == 9)                         return vec3(0.27, 0.47, 0.72);  // eau
    if (c == 17)                        return vec3(0.55, 0.55, 0.58);  // ponts
    if (c == 0)                         return vec3(0.70, 0.67, 0.61);  // estimé (pas de point)
    return vec3(0.80, 0.74, 0.63);                                      // sol : beige
}
"""

VS_SCENE = """
#version 330
uniform mat4 u_mvp;
uniform float u_zs;
uniform float u_taille;
in vec3 in_pos; in ivec4 in_nrm; in vec4 in_rgbc;
out vec3 v_p; out vec3 v_n; out vec3 v_rgb; flat out int v_cls;
void main() {
    gl_Position = u_mvp * vec4(in_pos.xy, in_pos.z * u_zs, 1.0);
    gl_PointSize = u_taille;
    v_p = in_pos;
    v_n = vec3(in_nrm.xy, float(in_nrm.z) / u_zs) / 32767.0;
    v_rgb = in_rgbc.rgb;
    v_cls = int(in_rgbc.a * 255.0 + 0.5);
}
"""

FS_SCENE = """
#version 330
uniform vec3 u_lum; uniform vec3 u_vue;
uniform int u_mode;                 // 0=photo 1=altitude 2=gris relief 3=classes
uniform int u_carte;                // 0=sans 1=carte au sol 2=carte partout
uniform float u_zmin, u_zmax;
uniform sampler2D u_tex0, u_tex1;   // carte d'ensemble, carte détaillée
uniform vec2 u_coef0[6], u_coef1[6];
uniform float u_ech;
in vec3 v_p; in vec3 v_n; in vec3 v_rgb; flat in int v_cls;
out vec4 f_col;
""" + COULEURS_GLSL + """
vec3 rampe(float t) {
    vec3 c0=vec3(0.15,0.38,0.20), c1=vec3(0.55,0.66,0.30),
         c2=vec3(0.86,0.73,0.42), c3=vec3(0.66,0.44,0.30), c4=vec3(0.96,0.96,0.97);
    t = clamp(t, 0.0, 1.0) * 4.0;
    if (t < 1.0) return mix(c0, c1, t);
    if (t < 2.0) return mix(c1, c2, t - 1.0);
    if (t < 3.0) return mix(c2, c3, t - 2.0);
    return mix(c3, c4, t - 3.0);
}
// Position locale (m) -> position dans l'image de carte : polynôme de degré 2,
// exact au millimètre près sur l'étendue d'une vue.
vec2 uv(vec2 c[6], vec2 p) {
    return c[0] + c[1]*p.x + c[2]*p.y + c[3]*p.x*p.x + c[4]*p.x*p.y + c[5]*p.y*p.y;
}
void main() {
    vec3 n = normalize(v_n);
    vec3 base;
    if      (u_mode == 0) base = v_rgb;
    else if (u_mode == 1) base = rampe((v_p.z - u_zmin) / max(u_zmax - u_zmin, 0.001));
    else if (u_mode == 3) base = couleur_classe(v_cls);
    else                  base = vec3(0.82);
    float d = max(dot(n, u_lum), 0.0);
    bool sol = v_cls <= 2 || v_cls == 9 || v_cls == 66 || v_cls == 17;
    float ambiance = (u_mode == 3 && !sol) ? 0.36 : 0.22;   // arbres et toits restent lisibles à l'ombre
    if (u_carte == 2 || (u_carte == 1 && sol)) {
        vec2 q = v_p.xy / u_ech;
        vec2 a = uv(u_coef0, q), b = uv(u_coef1, q);
        // dérivées calculées hors des branches, sinon le filtrage est faux aux bords
        vec4 t0 = texture(u_tex0, a), t1 = texture(u_tex1, b);
        vec2 e = step(vec2(0.0), b) * step(b, vec2(1.0));
        vec2 g = step(vec2(0.0), a) * step(a, vec2(1.0));
        vec4 t = t0 * (g.x * g.y);
        t = mix(t, t1, step(0.99, t1.a) * e.x * e.y);
        if (t.a > 0.5) { base = t.rgb / t.a; ambiance = 0.38; }
    }
    float s = pow(max(dot(n, normalize(u_lum + u_vue)), 0.0), 40.0) * (u_mode == 2 && u_carte == 0 ? 0.35 : 0.08);
    f_col = vec4(base * (ambiance + (1.0 - ambiance) * d) + vec3(s), 1.0);
}
"""

VS_TRAIT = """
#version 330
uniform mat4 u_mvp; uniform float u_zs;
in vec3 in_pos;
void main() { gl_Position = u_mvp * vec4(in_pos.xy, in_pos.z * u_zs, 1.0); gl_PointSize = 13.0; }
"""
FS_TRAIT = """
#version 330
out vec4 f_col;
void main() { f_col = vec4(0.90, 0.12, 0.16, 1.0); }
"""

VS_IMAGE = """
#version 330
out vec2 v_uv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""
FS_IMAGE = """
#version 330
uniform sampler2D u_image; uniform bool u_renverse;
in vec2 v_uv; out vec4 f_col;
void main() { f_col = texture(u_image, u_renverse ? vec2(v_uv.x, 1.0 - v_uv.y) : v_uv); }
"""


# ============================================================================
#  VUE 3D — OUTILS
# ============================================================================
CHAMP = 55.0                                             # angle de vue vertical (degrés)


def mat_perspective(angle, aspect, proche, loin):
    f = 1.0 / math.tan(math.radians(angle) / 2)
    M = np.zeros((4, 4))
    M[0, 0], M[1, 1] = f / max(aspect, 1e-6), f
    M[2, 2], M[2, 3] = (loin + proche) / (proche - loin), 2 * loin * proche / (proche - loin)
    M[3, 2] = -1.0
    return M


def mat_regard(oeil, cible, haut):
    avant = cible - oeil
    avant = avant / np.linalg.norm(avant)
    droite = np.cross(avant, haut)
    droite = droite / np.linalg.norm(droite)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = droite, np.cross(droite, avant), -avant
    M[:3, 3] = -M[:3, :3] @ oeil
    return M


def tuiles_visibles(M, boites):
    """Tuiles dont la boîte touche la pyramide de vision."""
    bas, haut = boites
    garde = np.ones(len(bas), bool)
    for ligne, signe in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
        p = M[3] + signe * M[ligne]
        garde &= np.where(p[:3] > 0, haut, bas) @ p[:3] + p[3] >= 0
    return garde


def deg_vers_dms(v, est_lat):
    h = ("N" if v >= 0 else "S") if est_lat else ("E" if v >= 0 else "O")
    s = round(abs(v) * 3600, 2)                          # arrondir d'abord évite « 60.00 »
    return f"{int(s // 3600)}°{int(s % 3600 // 60):02d}'{s % 60:05.2f}\" {h}"


def police(taille):
    for nom in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(nom, taille)
        except OSError:
            continue
    try:
        return ImageFont.load_default(taille)
    except TypeError:
        return ImageFont.load_default()


class Mosaique:
    """Morceau de carte OpenStreetMap assemblé dans une texture."""

    def __init__(self, ctx, vers_gps, centre, x0, y0, x1, y1, z, cote_max):
        self.z, self.zone = z, (x0, y0, x1, y1)
        bx = np.linspace(x0, x1, 5) + centre[0]
        by = np.linspace(y0, y1, 5) + centre[1]
        gx, gy = (a.ravel() for a in np.meshgrid(bx, by))
        mx, my = lonlat_vers_monde(*vers_gps.transform(gx, gy))
        n = 2 ** z
        self.tx, self.ty = int(np.floor(mx.min() * n)), int(np.floor(my.min() * n))
        self.nx = min(int(np.floor(mx.max() * n)) - self.tx + 1, cote_max)
        self.ny = min(int(np.floor(my.max() * n)) - self.ty + 1, cote_max)
        # Ajustement position locale -> texture
        ech = max(x1 - x0, y1 - y0, 1.0)
        qx, qy = (gx - centre[0]) / ech, (gy - centre[1]) / ech
        A = np.stack([np.ones_like(qx), qx, qy, qx * qx, qx * qy, qy * qy], 1)
        U = np.stack([(mx * n - self.tx) / self.nx, (my * n - self.ty) / self.ny], 1)
        coef = np.linalg.lstsq(A, U, rcond=None)[0]
        self.coef, self.ech = coef, ech
        self.tex = ctx.texture((self.nx * 256, self.ny * 256), 4, data=bytes(self.nx * self.ny * 262144))
        self.tex.repeat_x = self.tex.repeat_y = False
        self.tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.tex.anisotropy = min(16.0, ctx.max_anisotropy)
        self.attente = {(i, j) for i in range(self.nx) for j in range(self.ny)}
        self.recues, self.abandonnee = 0, False

    def coefficients(self, ech):
        """Coefficients pour des positions divisées par ech (échelle commune aux deux cartes)."""
        k = ech / self.ech
        return (self.coef * np.array([1, k, k, k * k, k * k, k * k])[:, None]).astype("f4")

    def poser(self, i, j, rgba):
        self.attente.discard((i, j))
        if rgba:
            self.tex.write(rgba, viewport=(i * 256, j * 256, 256, 256))
            self.recues += 1

    def liberer(self):
        self.abandonnee = True
        self.tex.release()


class CarteDrapee:
    """Gère la carte plaquée sur le relief : une vue d'ensemble, plus un détail
    autour du point regardé. Seules les tuiles affichées sont demandées."""
    ENSEMBLE, DETAIL = 7, 6                              # tuiles par côté au plus

    def __init__(self, ctx, vers_gps, centre, etendue):
        self.ctx, self.vers_gps, self.centre, self.etendue = ctx, vers_gps, centre, etendue
        self.cache = CacheTuiles()
        self.travail = ThreadPoolExecutor(4, thread_name_prefix="tuiles")
        self.recu = queue.Queue()
        self.ensemble = self.detail = self.futur = None
        self.t_change, self.vide = 0.0, ctx.texture((1, 1), 4, data=bytes(4))

    def _zoom(self, taille_m, cote, zmax):
        lat = self.vers_gps.transform(self.centre[0], self.centre[1])[1]
        self.lat = lat
        for z in range(zmax, 3, -1):
            if taille_m / (metres_par_pixel(lat, z) * 256) <= cote - 1:
                return z
        return 4

    def _creer(self, x0, y0, x1, y1, z, cote):
        m = Mosaique(self.ctx, self.vers_gps, self.centre, x0, y0, x1, y1, z, cote)
        cx, cy = m.nx / 2, m.ny / 2
        for i, j in sorted(m.attente, key=lambda t: (t[0] + .5 - cx) ** 2 + (t[1] + .5 - cy) ** 2):
            self.travail.submit(self._charger, m, i, j)
        return m

    def _charger(self, m, i, j):
        rgba = None
        try:
            if not m.abandonnee:
                png = self.cache.lire(m.z, (m.tx + i) % 2 ** m.z, m.ty + j)
                if png:
                    im = Image.open(BytesIO(png)).convert("RGBA")
                    rgba = (im if im.size == (256, 256) else im.resize((256, 256))).tobytes()
        except Exception as e:
            self.cache.erreur = str(e)
        self.recu.put((m, i, j, rgba))

    def actualiser(self, cible, distance, hauteur_px, t):
        """À appeler à chaque image. Renvoie True si l'affichage doit être refait."""
        x0, y0, x1, y1 = self.etendue
        if self.ensemble is None:
            self.ensemble = self._creer(x0, y0, x1, y1,
                                        self._zoom(max(x1 - x0, y1 - y0), self.ENSEMBLE, 17), self.ENSEMBLE)
        # Faut-il une carte plus fine autour du point regardé ?
        mpp = 2 * distance * math.tan(math.radians(CHAMP / 2)) / max(hauteur_px, 1)
        voulu = min(19, int(round(math.log2(156543.034 * math.cos(math.radians(self.lat)) / max(mpp, .01)))))
        if voulu > self.ensemble.z:
            demi = (self.DETAIL - 1) / 2 * 256 * metres_par_pixel(self.lat, voulu)
            a = self.futur or self.detail
            ok = (a is not None and a.z == voulu
                  and abs(cible[0] - (a.zone[0] + a.zone[2]) / 2) < demi * .45
                  and abs(cible[1] - (a.zone[1] + a.zone[3]) / 2) < demi * .45)
            souhait = (voulu, round(cible[0]), round(cible[1]))
            if ok:
                self.souhait = None
            elif souhait != getattr(self, "souhait", None):
                self.souhait, self.t_change = souhait, t  # on attend que la vue se pose
            elif t - self.t_change > .35:
                if self.futur:
                    self.futur.liberer()
                self.futur = self._creer(cible[0] - demi, cible[1] - demi, cible[0] + demi, cible[1] + demi,
                                         voulu, self.DETAIL)
        change = set()
        for _ in range(12):
            try:
                m, i, j, rgba = self.recu.get_nowait()
            except queue.Empty:
                break
            if not m.abandonnee:
                m.poser(i, j, rgba)
                if rgba:
                    change.add(m)
        for m in change:
            m.tex.build_mipmaps()
        if self.futur and not self.futur.attente:
            if self.detail:
                self.detail.liberer()
            self.detail, self.futur = self.futur, None
            return True
        return bool(change - {self.futur})

    def lier(self, prog, ech):
        for k, m in enumerate((self.ensemble, self.detail)):
            (m.tex if m else self.vide).use(k)
            prog[f"u_tex{k}"].value = k
            prog[f"u_coef{k}"].write((m.coefficients(ech) if m else np.full((6, 2), 9, "f4")).tobytes())

    @property
    def visible(self):
        return bool(self.ensemble and self.ensemble.recues)

    def panne(self):
        """Message si aucune tuile n'a pu être chargée."""
        e = self.ensemble
        return self.cache.erreur if e and not e.attente and not e.recues else None


AIDE = [("Glisser gauche", "tourner la vue"), ("Glisser droit", "déplacer"), ("Molette", "zoomer vers le curseur"),
        ("Clic molette", "coordonnées GPS du point"), ("V", "végétation"), ("B", "bâtiments"),
        ("O", "carte OpenStreetMap : au sol / partout / sans"), ("C", "couleurs : classes / altitude / relief gris"),
        ("← → ↑ ↓", "direction et hauteur du soleil"), ("+  −", "exagération du relief"),
        ("T", "surface / points"), ("F", "triangles apparents"), ("R", "recentrer"),
        ("Ctrl+P", "imprimer"), ("H", "afficher ou masquer cette aide"), ("Échap", "quitter")]


# ============================================================================
#  VUE 3D — FENÊTRE
# ============================================================================
class Visionneuse(mglw.WindowConfig):
    title = "LidarSurf"
    gl_version = (3, 3)
    window_size = (1400, 900)
    aspect_ratio = None
    resizable = True
    samples = 0                                          # l'anticrénelage est fait dans notre image
    vsync = True
    log_level = 30
    options = None

    # ---------------------------------------------------------------- départ
    def __init__(self, **kw):
        super().__init__(**kw)
        self.wnd.exit_key = None                         # Échap est traité dans _touche
        o = self.options
        self.nom = ", ".join(Path(f).name.replace(".copc.laz", "") for f in o.fichiers[:3]) + (
            f" (+{len(o.fichiers) - 3})" if len(o.fichiers) > 3 else "")
        self.voir_veg = self.voir_bat = True
        self.affiche = None                              # (veg, bat) réellement à l'écran
        self.mode, self.modes = 3, [3, 1, 2]
        self.carte, self.filaire, self.points = 1, False, False
        self.zs, self.soleil_az, self.soleil_h = 1.0, 315.0, 40.0
        self.cible, self.azimut, self.site, self.distance = np.zeros(3), 180.0, 45.0, 1000.0
        self.boutons, self.souris, self.curseur = set(), None, None
        self.a_dessiner = self.curseur_perime = True
        self.surfaces, self.surface, self.drap, self.grille = OrderedDict(), None, None, None
        self.erreur, self.etape, self.avance = None, "Ouverture…", 0.0
        self.message, self.t_message = "", 0.0
        self.aide, self.t, self._hud_cle, self._touche_t = False, 0.0, None, {}
        self.fbo_ms = self.fbo = self.tex_hud = None
        self.prog = self.ctx.program(vertex_shader=VS_SCENE, fragment_shader=FS_SCENE)
        self.prog_trait = self.ctx.program(vertex_shader=VS_TRAIT, fragment_shader=FS_TRAIT)
        self.prog_image = self.ctx.program(vertex_shader=VS_IMAGE, fragment_shader=FS_IMAGE)
        self.vao_image = self.ctx.vertex_array(self.prog_image, [])
        self.vao_repere = None
        self.resultats = queue.Queue()
        self.occupe = True
        threading.Thread(target=self._charger, daemon=True).start()

    # ------------------------------------------------ travail en arrière-plan
    def _charger(self):
        """Lecture + première surface, hors de la boucle d'affichage."""
        try:
            t0 = time.time()
            self.etape = "Préparation du calcul"
            CALCUL.initialiser(not self.options.sans_cuda)
            print(f"\nLidarSurf {VERSION} — calcul : {CALCUL.resume()}")
            entete = Entete(self.options.fichiers)
            grille = Grille(entete, self.options.points)
            print(f"  {self.nom}\n  {milliers(entete.total)} points — maille {grille.cellule:.2f} m "
                  f"({grille.nx} × {grille.ny})", flush=True)
            self.etape = f"Lecture de {milliers(entete.total)} points"

            def progres(f):
                self.avance = f
            self.groupes, self.zref, lus, ignores = CALCUL.executer(lire_nuage, entete, grille, progres)
            t1 = time.time()
            self.grille = grille
            self.rgb = entete.rgb
            self.vers_gps = Transformer.from_crs(entete.crs, CRS.from_epsg(4326), always_xy=True)
            self.vers_carte = Transformer.from_crs(CRS.from_epsg(4326), entete.crs, always_xy=True)
            self.nom_crs = "Lambert-93" if entete.crs.equals(CRS.from_epsg(2154), ignore_axis_order=True) \
                else entete.crs.name
            print(f"  Lecture : {t1 - t0:.1f} s"
                  + (f" — {100 * ignores / lus:.1f} % de points non classés ignorés" if ignores else ""))
            self._construire(True, True)
        except ErreurLidar as e:
            self.resultats.put(("erreur", str(e)))
        except MemoryError:
            self.resultats.put(("erreur", "Mémoire insuffisante : ouvrez moins de dalles à la fois, "
                                          "ou réduisez avec --points 1000000."))
        except Exception as e:
            traceback.print_exc()
            self.resultats.put(("erreur", f"{type(e).__name__} : {e}"))

    def _construire(self, veg, bat):
        t = time.time()
        self.etape, self.avance = "Construction de la surface", None
        s = CALCUL.executer(construire_surface, self.groupes, self.grille, veg, bat, self.options.arete_max)
        print(f"  Surface ({'avec' if veg else 'sans'} végétation, {'avec' if bat else 'sans'} bâtiments) : "
              f"{milliers(len(s['faces']))} triangles en {time.time() - t:.1f} s", flush=True)
        self.resultats.put(("surface", (veg, bat), s))

    def _demander_surface(self):
        """Affiche la surface voulue, en la calculant à part si besoin."""
        cle = (self.voir_veg, self.voir_bat)
        if cle in self.surfaces:
            self.surfaces.move_to_end(cle)
            self.surface, self.affiche, self.a_dessiner = self.surfaces[cle], cle, True
        elif not self.occupe:
            self.occupe = True

            def tache():
                try:
                    self._construire(*cle)
                except Exception as e:
                    self.resultats.put(("refus", str(e)))
            threading.Thread(target=tache, daemon=True).start()

    def _recevoir(self):
        try:
            r = self.resultats.get_nowait()
        except queue.Empty:
            return
        self.occupe = False
        if r[0] == "erreur":
            self.erreur = r[1]
            print(f"\n  [ERREUR] {r[1]}")
        elif r[0] == "refus":
            self.voir_veg, self.voir_bat = self.affiche
            self._dire(r[1])
        else:
            premiere = self.surface is None
            self.surfaces[r[1]] = self._envoyer(r[2])
            while len(self.surfaces) > 1 and sum(s["octets"] for s in self.surfaces.values()) > 900e6:
                _, vieille = self.surfaces.popitem(last=False)
                for b in vieille["ressources"]:
                    b.release()
            if premiere:
                self._premiere_vue(r[1])
            self._demander_surface()

    def _envoyer(self, s):
        """Copie la surface dans la mémoire de la carte graphique."""
        vbo, ibo = self.ctx.buffer(s["sommets"]), self.ctx.buffer(s["faces"])
        vao = self.ctx.vertex_array(self.prog, [(vbo, FORMAT_SOMMET, "in_pos", "in_nrm", "in_rgbc")],
                                    index_buffer=ibo, index_element_size=4)
        vao_pts = self.ctx.vertex_array(self.prog, [(vbo, FORMAT_SOMMET, "in_pos", "in_nrm", "in_rgbc")])
        return dict(vao=vao, vao_pts=vao_pts, ressources=[vao, vao_pts, vbo, ibo],
                    octets=s["sommets"].nbytes + s["faces"].nbytes,
                    **{k: s[k] for k in ("debut", "nombre", "boites", "altitudes", "zmin", "zmax")})

    def _premiere_vue(self, cle):
        self.surface = self.surfaces[cle]
        g = self.grille
        self.etendue = (g.x0 - g.cx, g.y0 - g.cy, g.x0 - g.cx + g.nx * g.cellule, g.y0 - g.cy + g.ny * g.cellule)
        if self.rgb:
            self.modes = [3, 0, 1, 2]
        self.drap = CarteDrapee(self.ctx, self.vers_gps, (g.cx, g.cy), self.etendue)
        self._recentrer()
        if self.options.repere:
            lon, lat = self.options.repere
            X, Y = self.vers_carte.transform(lon, lat)
            x, y = X - g.cx, Y - g.cy
            if self.etendue[0] < x < self.etendue[2] and self.etendue[1] < y < self.etendue[3]:
                z = self._altitude(x, y)
                h = max(self.etendue[2] - self.etendue[0], 1) * .03
                self.vao_repere = self.ctx.vertex_array(
                    self.prog_trait, [(self.ctx.buffer(np.array([[x, y, z], [x, y, z + h]], "f4")), "3f4", "in_pos")])
        print("  Touche H dans la fenêtre 3D : liste des commandes.", flush=True)

    # ------------------------------------------------------------- caméra
    def _recentrer(self):
        x0, y0, x1, y1 = self.etendue
        self.cible = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])
        self.cible[2] = self._altitude(*self.cible[:2])
        self.azimut, self.site, self.zs = 180.0, 45.0, 1.0
        self.distance = math.hypot(x1 - x0, y1 - y0) * .68
        self.a_dessiner = True

    def _altitude(self, x, y, defaut=0.0):
        """Altitude locale de la surface affichée (moyenne de quelques mailles)."""
        g, a = self.grille, self.surface["altitudes"]
        i = int(min(max((x + g.cx - g.x0) / g.cellule, 0), g.nx - 1))
        j = int(min(max((y + g.cy - g.y0) / g.cellule, 0), g.ny - 1))
        for r in (3, 40):
            v = a[max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1]
            if np.isfinite(v).any():
                return float(np.nanmean(v))
        return defaut

    def _matrices(self, aspect):
        az, si = math.radians(self.azimut), math.radians(self.site)
        sens = np.array([math.sin(az) * math.cos(si), math.cos(az) * math.cos(si), math.sin(si)])
        cible = self.cible * (1, 1, self.zs)
        oeil = cible + sens * self.distance
        x0, y0, x1, y1 = self.etendue
        if x0 < oeil[0] < x1 and y0 < oeil[1] < y1:      # ne pas passer sous le terrain
            sol = self._altitude(oeil[0], oeil[1], cible[2] / self.zs) * self.zs
            oeil[2] = max(oeil[2], sol + max(2.0, self.distance * .02))
        haut = np.array([0.0, 0.0, 1.0])
        proche = max(self.distance * .01, .2)
        loin = self.distance * 4 + 3 * math.hypot(x1 - x0, y1 - y0) + 4000
        self._vers_oeil = (oeil - cible) / np.linalg.norm(oeil - cible)
        return mat_perspective(CHAMP, aspect, proche, loin) @ mat_regard(oeil, cible, haut)

    # -------------------------------------------------------------- dessin
    def _creer_fbo(self, taille):
        n = min(4, self.ctx.max_samples)
        ms = self.ctx.framebuffer([self.ctx.renderbuffer(taille, 4, samples=n)],
                                  self.ctx.depth_renderbuffer(taille, samples=n))
        tex = self.ctx.texture(taille, 4)
        tex.filter = moderngl.NEAREST, moderngl.NEAREST
        return ms, self.ctx.framebuffer([tex], self.ctx.depth_renderbuffer(taille))

    @staticmethod
    def _liberer_fbo(*fbos):
        for f in fbos:
            if f:
                pieces = list(f.color_attachments) + [f.depth_attachment]
                f.release()
                for p in pieces:
                    p.release()

    def _scene(self, ms, simple, fond, echelle=1.0):
        """Dessine la vue dans une image à part. Renvoie la matrice utilisée."""
        largeur, hauteur = simple.size
        M = self._matrices(largeur / hauteur)
        ms.use()
        self.ctx.enable_only(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        self.ctx.clear(*fond)
        s, p = self.surface, self.prog
        mvp = M.T.astype("f4").tobytes()
        az, h = math.radians(self.soleil_az), math.radians(self.soleil_h)
        carte = self.carte if self.drap.visible else 0
        ech = max(self.etendue[2] - self.etendue[0], self.etendue[3] - self.etendue[1])
        p["u_mvp"].write(mvp)
        for nom, v in dict(u_zs=self.zs, u_taille=2.0 * echelle, u_mode=self.mode, u_carte=carte, u_ech=ech,
                           u_zmin=s["zmin"], u_zmax=s["zmax"], u_vue=tuple(self._vers_oeil),
                           u_lum=(math.sin(az) * math.cos(h), math.cos(az) * math.cos(h), math.sin(h))).items():
            p[nom].value = v
        self.drap.lier(p, ech)

        # Seulement les tuiles visibles ; les tuiles voisines sont dessinées d'un coup
        bas, haut = s["boites"]
        vus = tuiles_visibles(M, (bas * (1, 1, self.zs), haut * (1, 1, self.zs)))
        self.tri_affiches = int(s["nombre"][vus].sum())
        if self.points:
            s["vao_pts"].render(moderngl.POINTS)
        else:
            self.ctx.wireframe = self.filaire
            saut = np.flatnonzero(np.diff(np.r_[0, vus.astype(np.int8), 0]))
            for a, b in zip(saut[::2], saut[1::2]):
                premier = int(s["debut"][a])
                s["vao"].render(moderngl.TRIANGLES, first=premier * 3,
                                vertices=(int(s["debut"][b - 1] + s["nombre"][b - 1]) - premier) * 3)
            self.ctx.wireframe = False
        if self.vao_repere:
            self.prog_trait["u_mvp"].write(mvp)
            self.prog_trait["u_zs"].value = self.zs
            self.vao_repere.render(moderngl.LINES)
            self.vao_repere.render(moderngl.POINTS, vertices=1, first=1)
        self.ctx.copy_framebuffer(simple, ms)
        return M

    def _dessiner(self, t, dt):
        self.t = t
        self._recevoir()
        taille = tuple(max(int(v), 1) for v in self.wnd.buffer_size)
        if self.fbo is None or self.fbo.size != taille:
            self._liberer_fbo(self.fbo_ms, self.fbo)
            self.fbo_ms, self.fbo = self._creer_fbo(taille)
            self.a_dessiner = True
        if self.surface:
            self._soleil_continu(dt)
            if self.carte and self.drap.actualiser(self.cible, self.distance, taille[1], t):
                self.a_dessiner = True
            if self.a_dessiner:                          # rien n'a changé : on réaffiche l'image
                self._mvp_inv = np.linalg.inv(self._scene(self.fbo_ms, self.fbo, (.08, .10, .14)))
                self.a_dessiner, self.curseur_perime = False, True
        self.wnd.use()
        self.ctx.enable_only(moderngl.NOTHING)
        self.ctx.clear(.08, .10, .14)
        if self.surface:
            self.fbo.color_attachments[0].use(0)
            self.prog_image["u_image"].value, self.prog_image["u_renverse"].value = 0, False
            self.vao_image.render(moderngl.TRIANGLES, vertices=3)
        self._habillage(taille)
        self._titre(dt)

    render = on_render = lambda self, t, dt: self._dessiner(t, dt)

    # ------------------------------------------------- textes sur l'image
    def _dire(self, texte):
        self.message, self.t_message = texte, self.t
        print("  " + texte.replace("\n", " "), flush=True)

    def _habillage(self, taille):
        """Attribution de la carte, aide, progression, messages."""
        carte = bool(self.surface and self.carte and self.drap.visible)
        texte = self.message if self.t - self.t_message < 3.5 else ""
        if self.surface and self.carte and not texte and self.drap.panne():
            texte = f"Carte OpenStreetMap indisponible : {self.drap.panne()}"
        attente = None
        if self.erreur:
            attente = ("Ouverture impossible", self.erreur, None)
        elif self.surface is None:
            attente = ("LidarSurf", self.etape, None if self.avance is None else round(self.avance, 2))
        elif self.occupe and self.affiche != (self.voir_veg, self.voir_bat):
            texte = "Construction de la surface…"
        cle = (taille, carte, texte, attente, self.aide, self.surface is not None)
        if cle != self._hud_cle:
            self._hud_cle = cle
            im = self._composer(taille, carte, texte, attente)
            if self.tex_hud is None or self.tex_hud.size != taille:
                if self.tex_hud:
                    self.tex_hud.release()
                self.tex_hud = self.ctx.texture(taille, 4)
                self.tex_hud.filter = moderngl.NEAREST, moderngl.NEAREST
            self.tex_hud.write(im.tobytes())
        self.ctx.enable_only(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.tex_hud.use(0)
        self.prog_image["u_image"].value, self.prog_image["u_renverse"].value = 0, True
        self.vao_image.render(moderngl.TRIANGLES, vertices=3)

    def _composer(self, taille, carte, texte, attente):
        L, H = taille
        im = Image.new("RGBA", taille, (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        e = max(1.0, float(getattr(self.wnd, "pixel_ratio", 1) or 1), H / 1300)
        petit, normal, grand = (police(int(k * e)) for k in (13, 16, 24))
        m = int(10 * e)

        def cadre(x, y, s, f, ancre="la", fond=(18, 22, 30, 205), encre=(240, 243, 247, 255)):
            b = d.textbbox((x, y), s, font=f, anchor=ancre, align="center")
            d.rounded_rectangle((b[0] - m, b[1] - m * .6, b[2] + m, b[3] + m * .6), radius=5 * e, fill=fond)
            d.text((x, y), s, font=f, anchor=ancre, fill=encre, align="center")
        if attente:
            titre, detail, part = attente
            d.text((L / 2, H * .42), titre, font=grand, anchor="mm", fill=(240, 243, 247, 255))
            y = H * .42 + 34 * e
            for ligne in couper(detail, d, normal, L * .7):
                d.text((L / 2, y), ligne, font=normal, anchor="mm", fill=(190, 200, 212, 255))
                y += 24 * e
            if not self.erreur:
                a, b, y = L * .32, L * .68, y + 8 * e
                d.rounded_rectangle((a, y, b, y + 8 * e), radius=4 * e, fill=(52, 62, 78, 255))
                if part:
                    d.rounded_rectangle((a, y, a + max((b - a) * min(part, 1), 8 * e), y + 8 * e),
                                        radius=4 * e, fill=(92, 172, 238, 255))
            return im
        if carte:
            cadre(L - 1.6 * m, H - 1.4 * m, ATTRIBUTION, petit, "rs", (255, 255, 255, 215), (40, 40, 40, 255))
        if texte:
            cadre(L / 2, 2.4 * m, texte, normal, "ma")
        if self.aide:
            pas, l1 = 25 * e, max(d.textlength(a, font=normal) for a, _ in AIDE)
            l2 = max(d.textlength(b, font=normal) for _, b in AIDE)
            x, y = 2 * m, 2 * m
            d.rounded_rectangle((m, m, x + l1 + l2 + 5 * m, y + pas * len(AIDE) + m), radius=8 * e, fill=(18, 22, 30, 225))
            for k, (a, b) in enumerate(AIDE):
                d.text((x + m, y + m * .6 + k * pas), a, font=normal, fill=(255, 205, 110, 255))
                d.text((x + l1 + 2.5 * m, y + m * .6 + k * pas), b, font=normal, fill=(240, 243, 247, 255))
        else:
            cadre(2 * m, H - 1.4 * m, "H : aide", petit, "ls")
        return im

    def _titre(self, dt):
        if self.surface is None or self.t - getattr(self, "_t_titre", -1) < .12:
            return
        self._t_titre = self.t
        if self.curseur_perime:
            self.curseur_perime = False
            self.curseur = self._gps(*self.souris) if self.souris else None
        c = self.curseur
        ou = (f"GPS {c['lat']:.6f}°, {c['lon']:.6f}°  alt. {c['alt']:.1f} m" if c else "GPS : hors du terrain")
        titre = (f"LidarSurf  |  {ou}  |  soleil {self.soleil_az:.0f}° / {self.soleil_h:.0f}°  |  "
                 f"relief ×{self.zs:.1f}  |  {'CUDA' if CALCUL.cuda else 'CPU'}")
        if titre != getattr(self, "_titre_actuel", None):
            self._titre_actuel = self.wnd.title = titre

    # ---------------------------------------------------------------- GPS
    def _point_sous(self, x, y):
        """Point local (x, y, z) sous ce pixel de la fenêtre, ou None (ciel)."""
        L, H = self.fbo.size
        lw, hw = self.wnd.size
        px, py = int(x * L / max(lw, 1)), H - 1 - int(y * H / max(hw, 1))
        if not (0 <= px < L and 0 <= py < H):
            return None
        p = np.frombuffer(self.fbo.read(viewport=(px, py, 1, 1), components=1, attachment=-1, dtype="f4"), "f4")[0]
        if p >= 1.0:
            return None
        w = self._mvp_inv @ np.array([2 * (px + .5) / L - 1, 2 * (py + .5) / H - 1, 2 * float(p) - 1, 1.0])
        w = w[:3] / w[3]
        w[2] /= self.zs
        return w

    def _gps(self, x, y):
        w = self._point_sous(x, y)
        if w is None:
            return None
        X, Y = w[0] + self.grille.cx, w[1] + self.grille.cy
        lon, lat = self.vers_gps.transform(X, Y)
        return dict(lat=lat, lon=lon, alt=w[2] + self.zref, X=X, Y=Y)

    def _dire_gps(self, x, y):
        c = self._gps(x, y)
        if c is None:
            self._dire("Pas de terrain sous le curseur.")
            return
        self._dire(f"{c['lat']:.6f}, {c['lon']:.6f}   alt. {c['alt']:.1f} m\n"
                   f"{deg_vers_dms(c['lat'], True)}   {deg_vers_dms(c['lon'], False)}\n"
                   f"{self.nom_crs} : E {c['X']:.1f}  N {c['Y']:.1f}")

    # --------------------------------------------------------- impression
    def _page(self, ppp=300):
        """Page A4 avec la vue entière, fond blanc, marges et légende."""
        aspect = self.fbo.size[0] / self.fbo.size[1]
        a4 = (297, 210) if aspect >= 1 else (210, 297)
        mm = ppp / 25.4
        utile = ((a4[0] - 20) * mm, (a4[1] - 20 - 7) * mm)
        L = min(utile[0], utile[1] * aspect)
        k = min(1.0, 8192 / max(L, L / aspect))
        taille = (int(L * k), int(L * k / aspect))
        fbos = self._creer_fbo(taille)
        try:
            self._scene(*fbos, (1.0, 1.0, 1.0), taille[1] / self.fbo.size[1])
            vue = Image.frombytes("RGB", taille, fbos[1].read(components=3, alignment=1))
        finally:
            self._liberer_fbo(*fbos)
            self.wnd.use()
        vue = vue.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        page = Image.new("RGB", (int(a4[0] * mm), int(a4[1] * mm)), "white")
        x = (page.width - vue.width) // 2
        y = int(10 * mm + max(0, utile[1] - vue.height) / 2)
        page.paste(vue, (x, y))
        d, f = ImageDraw.Draw(page), police(int(3.1 * mm))
        lon, lat = self.vers_gps.transform(self.cible[0] + self.grille.cx, self.cible[1] + self.grille.cy)
        bas = page.height - 10 * mm
        d.text((10 * mm, bas), f"{self.nom}  —  centre {lat:.5f}, {lon:.5f}  —  données LiDAR HD © IGN",
               font=f, fill=(70, 70, 70), anchor="ls")
        if self.carte and self.drap.visible:
            d.text((page.width - 10 * mm, bas), ATTRIBUTION, font=f, fill=(70, 70, 70), anchor="rs")
        return page

    def _imprimer(self):
        try:
            chemin = Path(tempfile.gettempdir()) / f"lidarsurf_{time.strftime('%Y%m%d_%H%M%S')}.pdf"
            self._page().save(chemin, "PDF", resolution=300.0)
        except Exception as e:
            self._dire(f"Impression impossible : {e}")
            return
        finally:
            self.a_dessiner = True
        print(f"  [Impression] {chemin}")
        if os.name == "nt":
            try:
                os.startfile(str(chemin), "print")
                self._dire("Page envoyée à l'imprimante par défaut.")
                return
            except OSError:
                pass                                     # aucun logiciel n'imprime les PDF directement
        ouvrir_fichier(chemin)
        self._dire("Page A4 ouverte : lancez l'impression avec Ctrl+P.")

    # ------------------------------------------------------------- clavier
    def _touche(self, touche, action, modif):
        k = self.wnd.keys
        if action != k.ACTION_PRESS:
            self._touche_t.pop(touche, None)
            return
        if touche == k.ESCAPE:
            self.wnd.is_closing = True                   # la boucle s'arrête proprement
            return
        if touche == k.H:
            self.aide = not self.aide
            return
        if self.surface is None:
            return
        if touche in (k.V, k.B):
            if touche == k.V:
                self.voir_veg = not self.voir_veg
            else:
                self.voir_bat = not self.voir_bat
            self._demander_surface()
        elif touche == k.O:
            self.carte = (self.carte + 1) % 3
            self._dire(("Carte OpenStreetMap : masquée", "Carte OpenStreetMap : au sol",
                        "Carte OpenStreetMap : partout")[self.carte])
        elif touche == k.C:
            self.mode = self.modes[(self.modes.index(self.mode) + 1) % len(self.modes)]
            self._dire("Couleurs : " + ("photo", "altitude", "relief gris", "classes")[self.mode]
                       + (" (O pour enlever la carte)" if self.carte else ""))
        elif touche == k.T:
            self.points = not self.points
        elif touche == k.F:
            self.filaire = not self.filaire
        elif touche == k.R:
            self._recentrer()
        elif touche == k.P and getattr(modif, "ctrl", False):
            self._imprimer()
        elif touche in (k.LEFT, k.RIGHT, k.UP, k.DOWN):
            self._touche_t[touche] = self.t
            self._soleil(touche, 5.0)
        self.a_dessiner = True

    def _soleil(self, touche, pas):
        k = self.wnd.keys
        if touche in (k.LEFT, k.RIGHT):
            self.soleil_az = (self.soleil_az + (pas if touche == k.RIGHT else -pas)) % 360
        else:
            self.soleil_h = min(89.0, max(1.0, self.soleil_h + (pas if touche == k.UP else -pas)))
        self.a_dessiner = True

    def _soleil_continu(self, dt):
        """Flèche maintenue : le soleil tourne de façon continue."""
        for touche, depuis in self._touche_t.items():
            if self.t - depuis > .3:
                self._soleil(touche, 60.0 * min(dt, .1))

    def _caractere(self, car):
        if self.surface and car in "+-":
            self.zs = min(10.0, self.zs * 1.15) if car == "+" else max(.2, self.zs / 1.15)
            self.a_dessiner = True

    # -------------------------------------------------------------- souris
    def _presse(self, x, y, bouton):
        self.boutons.add(bouton)
        if bouton == 3 and self.surface:
            self._dire_gps(x, y)

    def _bouge(self, x, y, dx, dy):
        self.souris, self.curseur_perime = (x, y), True
        if self.surface is None or not self.boutons:
            return
        if 1 in self.boutons:                            # gauche : tourner
            self.azimut = (self.azimut + dx * .35) % 360
            self.site = min(89.0, max(-20.0, self.site + dy * .35))
        elif 2 in self.boutons:                          # droit : déplacer, le terrain suit la souris
            a = math.radians(self.azimut)
            v = 2 * self.distance * math.tan(math.radians(CHAMP / 2)) / max(self.wnd.size[1], 1)
            w = v / max(math.sin(math.radians(abs(self.site))), .35)
            self.cible[0] += math.cos(a) * dx * v - math.sin(a) * dy * w
            self.cible[1] += -math.sin(a) * dx * v - math.cos(a) * dy * w
            self._borner()
        else:
            return
        self.a_dessiner = True

    def _borner(self):
        """Garde le point regardé sur la zone chargée et à l'altitude du terrain."""
        x0, y0, x1, y1 = self.etendue
        self.cible[0], self.cible[1] = min(max(self.cible[0], x0), x1), min(max(self.cible[1], y0), y1)
        self.cible[2] = self._altitude(self.cible[0], self.cible[1], self.cible[2])

    def _molette(self, dx, dy):
        if self.surface is None:
            return
        nouvelle = min(max(self.distance * .88 ** dy, 3.0), 60000.0)
        vise = self._point_sous(*self.souris) if self.souris and not self.a_dessiner and dy > 0 else None
        if vise is not None:                             # on s'approche de ce qu'on montre
            self.cible += (vise - self.cible) * (1 - nouvelle / self.distance)
            self._borner()
        self.distance, self.a_dessiner = nouvelle, True

    # Noms attendus par moderngl-window 2.x et 3.x
    key_event = on_key_event = lambda self, t, a, m: self._touche(t, a, m)
    unicode_char_entered = on_unicode_char_entered = lambda self, c: self._caractere(c)
    mouse_press_event = on_mouse_press_event = lambda self, x, y, b: self._presse(x, y, b)
    mouse_release_event = on_mouse_release_event = lambda self, x, y, b: self.boutons.discard(b)
    mouse_position_event = on_mouse_position_event = lambda self, x, y, dx, dy: self._bouge(x, y, dx, dy)
    mouse_drag_event = on_mouse_drag_event = lambda self, x, y, dx, dy: self._bouge(x, y, dx, dy)
    mouse_scroll_event = on_mouse_scroll_event = lambda self, dx, dy: self._molette(dx, dy)


def couper(texte, dessin, f, largeur):
    lignes, ligne = [], ""
    for mot in texte.split():
        essai = (ligne + " " + mot).strip()
        if ligne and dessin.textlength(essai, font=f) > largeur:
            lignes.append(ligne)
            essai = mot
        ligne = essai
    return lignes + [ligne]


def ouvrir_fichier(chemin):
    try:
        if os.name == "nt":
            os.startfile(str(chemin))
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(chemin)])
    except OSError as e:
        print(f"  Ouvrez ce fichier vous-même : {chemin} ({e})")


# ============================================================================
#  LA CARTE : CHOISIR LES DALLES SUR OPENSTREETMAP
# ============================================================================
ZOOM_DALLES = 13                                         # en dessous, trop de dalles à dessiner
BLOC_LON, BLOC_LAT = .08, .05                            # le catalogue est interrogé par blocs


def lancer_carte():
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)     # textes nets sur les écrans récents
        except Exception:
            pass
    import tkinter as tk
    import webbrowser
    from tkinter import filedialog, messagebox, ttk

    class Carte(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("LidarSurf — choisir les dalles LiDAR HD")
            e = self.ech = max(1.0, self.winfo_fpixels("1i") / 96)
            self.geometry(f"{min(int(1240 * e), self.winfo_screenwidth() - 60)}x"
                          f"{min(int(800 * e), self.winfo_screenheight() - 110)}")
            self.minsize(int(820 * e), int(520 * e))
            self.dossier = Path(CONFIG.lire("dossier_dalles") or Path.home() / "Downloads" / "dalles_lidar_ign")
            vue = CONFIG.lire("vue") or [2.6, 46.6, 6]
            self.mx, self.my = (float(v) for v in lonlat_vers_monde(vue[0], vue[1]))
            self.z = int(vue[2])
            self.cache = CacheTuiles()
            self.images, self.a_charger, self.voulues, self.echecs = OrderedDict(), queue.LifoQueue(), set(), {}
            self.catalogue, self.blocs, self.choisies = {}, {}, OrderedDict()
            self.repere = None
            self.taches = queue.Queue()                  # tout ce qui touche l'interface passe par ici
            self.ouvriers = ThreadPoolExecutor(3, thread_name_prefix="catalogue")
            self.arret, self.en_cours = threading.Event(), False
            self.dessin_prevu = self.repos_prevu = None
            self.glisse = None
            self._interface()
            for _ in range(4):
                threading.Thread(target=self._ouvrier_tuiles, daemon=True).start()
            self.protocol("WM_DELETE_WINDOW", self._fermer)
            self.after(30, self._vider)

        # ------------------------------------------------------- interface
        def _interface(self):
            e = self.ech
            st = ttk.Style(self)
            st.configure("Treeview", rowheight=int(22 * e))
            st.configure("Grand.TButton", padding=(10, 9), font=("TkDefaultFont", 10, "bold"))
            cote = ttk.Frame(self, padding=int(10 * e), width=int(390 * e))
            cote.pack(side="right", fill="y")
            cote.pack_propagate(False)
            self.toile = tk.Canvas(self, bg="#e8e6e1", highlightthickness=0, cursor="crosshair")
            self.toile.pack(side="left", fill="both", expand=True)

            ttk.Label(cote, text="Lieu, adresse ou coordonnées GPS").pack(anchor="w")
            ligne = ttk.Frame(cote)
            ligne.pack(fill="x", pady=(3, 4))
            self.champ = ttk.Entry(ligne)
            self.champ.pack(side="left", fill="x", expand=True)
            self.champ.bind("<Return>", lambda ev: self._chercher())
            ttk.Button(ligne, text="Chercher", command=self._chercher).pack(side="left", padx=(6, 0))
            self.liste = tk.Listbox(cote, height=6, activestyle="none", exportselection=False,
                                    relief="flat", highlightthickness=1, highlightbackground="#c8c8c8")
            self.liste.pack(fill="x")
            self.liste.bind("<<ListboxSelect>>", lambda ev: self._aller_au_lieu())
            self.lieux = []

            ttk.Label(cote, text="Cliquez les dalles voulues sur la carte :").pack(anchor="w", pady=(12, 3))
            cadre = ttk.Frame(cote)
            cadre.pack(fill="both", expand=True)
            self.table = ttk.Treeview(cadre, columns=("date", "taille", "etat"), height=5, selectmode="extended")
            for col, titre, larg in (("#0", "Dalle", 100), ("date", "Relevé", 92), ("taille", "Taille", 66),
                                     ("etat", "État", 90)):
                self.table.heading(col, text=titre)
                self.table.column(col, width=int(larg * e), stretch=col == "etat",
                                  anchor="e" if col == "taille" else "w")
            barre = ttk.Scrollbar(cadre, command=self.table.yview)
            self.table.configure(yscrollcommand=barre.set)
            barre.pack(side="right", fill="y")
            self.table.pack(side="left", fill="both", expand=True)
            self.table.bind("<Delete>", lambda ev: self._retirer(self.table.selection()))
            self.table.bind("<Double-1>", lambda ev: self._montrer_dalle())
            ligne = ttk.Frame(cote)
            ligne.pack(fill="x", pady=(4, 0))
            self.total = ttk.Label(ligne, text="")
            self.total.pack(side="left")
            ttk.Button(ligne, text="Tout enlever", command=lambda: self._retirer(list(self.choisies))).pack(side="right")

            self.bouton = ttk.Button(cote, style="Grand.TButton", command=self._principal)
            self.bouton.pack(fill="x", pady=(12, 4))
            self.barre = ttk.Progressbar(cote, maximum=1.0)
            self.barre.pack(fill="x")
            self.etat = ttk.Label(cote, text="", wraplength=int(365 * e), justify="left")
            self.etat.pack(fill="x", pady=(4, 8))
            ttk.Separator(cote).pack(fill="x", pady=4)
            ttk.Button(cote, text="Ouvrir des fichiers LAZ déjà sur ce PC…", command=self._ouvrir_local).pack(fill="x", pady=2)
            ttk.Button(cote, text="Changer le dossier des dalles…", command=self._changer_dossier).pack(fill="x", pady=2)
            ttk.Button(cote, text="Site officiel de l'IGN", command=lambda: webbrowser.open(URL_SITE_IGN)).pack(fill="x", pady=2)

            t = self.toile
            t.bind("<Configure>", lambda ev: self._redessiner())
            t.bind("<ButtonPress-1>", self._appuie)
            t.bind("<B1-Motion>", self._tire)
            t.bind("<ButtonRelease-1>", self._lache)
            t.bind("<Motion>", self._survole)
            t.bind("<Leave>", lambda ev: self.toile.itemconfigure("info", text=""))
            t.bind("<MouseWheel>", self._molette)
            t.bind("<Button-4>", lambda ev: self._zoomer(1, ev.x, ev.y))
            t.bind("<Button-5>", lambda ev: self._zoomer(-1, ev.x, ev.y))
            t.bind("<Double-1>", lambda ev: None)
            t.tag_bind("attribution", "<Button-1>", lambda ev: webbrowser.open(URL_ATTRIBUTION))
            self.champ.focus_set()
            self._actualiser_liste()

        # ---------------------------------------- liaison threads -> interface
        def _vider(self):
            for _ in range(60):
                try:
                    f = self.taches.get_nowait()
                except queue.Empty:
                    break
                f()
            self.after(30, self._vider)

        def _en_fond(self, travail, suite):
            """travail() dans un thread, puis suite(resultat, erreur) dans l'interface."""
            def tache():
                try:
                    r, err = travail(), None
                except Exception as ex:
                    r, err = None, ex
                self.taches.put(lambda: suite(r, err))
            return self.ouvriers.submit(tache)

        # ------------------------------------------------------------ carte
        def _coin(self):
            n = 256 * 2 ** self.z
            return self.mx * n - self.toile.winfo_width() / 2, self.my * n - self.toile.winfo_height() / 2

        def _vers_ecran(self, lon, lat):
            x, y = lonlat_vers_monde(lon, lat)
            n, (cx, cy) = 256 * 2 ** self.z, self._coin()
            return float(x) * n - cx, float(y) * n - cy

        def _vers_lonlat(self, x, y):
            n, (cx, cy) = 256 * 2 ** self.z, self._coin()
            return monde_vers_lonlat((x + cx) / n, (y + cy) / n)

        def _redessiner(self):
            if self.dessin_prevu is None:
                self.dessin_prevu = self.after_idle(self._dessiner)
            if self.repos_prevu:
                self.after_cancel(self.repos_prevu)
            self.repos_prevu = self.after(350, self._au_repos)

        def _dessiner(self):
            self.dessin_prevu = None
            t, z = self.toile, self.z
            L, H = t.winfo_width(), t.winfo_height()
            if L < 10:
                return
            t.delete("all")
            n, (cx, cy) = 2 ** z, self._coin()
            milieu = ((cx + L / 2) / 256, (cy + H / 2) / 256)
            cles = [(z, i, j) for i in range(int(cx // 256), int((cx + L) // 256) + 1)
                    for j in range(max(0, int(cy // 256)), min(n - 1, int((cy + H) // 256)) + 1)]
            # Mis à jour avant de remplir la file : les ouvriers s'y réfèrent aussitôt
            avant, self.voulues = self.voulues, {(z, i % n, j) for _, i, j in cles}
            # LIFO : la dernière demandée (la plus centrale) est servie d'abord
            for c in sorted(cles, key=lambda k: -abs(k[1] + .5 - milieu[0]) - abs(k[2] + .5 - milieu[1])):
                cle = (z, c[1] % n, c[2])
                img = self.images.get(cle)
                if img:
                    self.images.move_to_end(cle)
                    t.create_image(round(c[1] * 256 - cx), round(c[2] * 256 - cy), image=img, anchor="nw")
                elif cle not in avant and time.time() - self.echecs.get(cle, 0) > 20:
                    self.a_charger.put(cle)
            if z >= ZOOM_DALLES:
                o, no = self._vers_lonlat(0, 0)
                es, s = self._vers_lonlat(L, H)
                for d in self.catalogue.values():
                    lo, la = d.contour[0]
                    if o - .03 < lo < es + .03 and s - .03 < la < no + .03:
                        self._tracer(d)
            for d in self.choisies.values():
                self._tracer(d, True)
            if self.repere:
                x, y = self._vers_ecran(*self.repere)
                t.create_line(x, y, x, y - 26, width=3, fill="#c4122f")
                t.create_oval(x - 8, y - 40, x + 8, y - 24, fill="#e02040", outline="white", width=2)
            self._legende(L, H)

        def _tracer(self, d, choisie=False):
            pts = [v for q in d.contour for v in self._vers_ecran(*q)]
            present = d.presente(self.dossier)
            if choisie:
                self.toile.create_polygon(pts, outline="#c2410c", fill="#f97316", stipple="gray25", width=3)
            else:
                self.toile.create_polygon(pts, outline="#15803d" if present else "#1d4ed8", fill="",
                                          width=2 if present else 1)
            if self.z >= 15:
                x, y = sum(pts[::2]) / len(pts[::2]), sum(pts[1::2]) / len(pts[1::2])
                self.toile.create_text(x, y, text=f"{d.repere}\n{d.taille / 1e6:.0f} Mo", justify="center",
                                       fill="#7c2d12" if choisie else "#1e3a8a", font=("TkDefaultFont", 10, "bold"))

        def _legende(self, L, H):
            t, e = self.toile, self.ech

            def etiquette(x, y, texte, ancre, tags=(), taille=9, fond="#ffffff", encre="#333333"):
                i = t.create_text(x, y, text=texte, anchor=ancre, font=("TkDefaultFont", taille), fill=encre, tags=tags)
                b = t.bbox(i)
                if b:
                    r = t.create_rectangle(b[0] - 5, b[1] - 3, b[2] + 5, b[3] + 3, fill=fond, outline="", tags=tags)
                    t.tag_raise(i, r)
            etiquette(L - 8, H - 7, ATTRIBUTION, "se", ("attribution",))
            if self.z < ZOOM_DALLES:
                etiquette(L / 2, 18 * e, "Zoomez (molette) pour voir les dalles disponibles", "n", taille=11,
                          fond="#1f2937", encre="#ffffff")
            elif any(v == "attente" for v in self.blocs.values()):
                etiquette(L / 2, 18 * e, "Recherche des dalles…", "n", taille=10)
            elif self._blocs_en_panne():
                etiquette(L / 2, 18 * e, "Catalogue des dalles injoignable — déplacez la carte pour réessayer", "n",
                          taille=10, fond="#991b1b", encre="#ffffff")
            mpp = metres_par_pixel(self._vers_lonlat(L / 2, H / 2)[1], self.z)
            brut = 110 * e * mpp
            p = 10 ** math.floor(math.log10(brut))
            d = max(k * p for k in (1, 2, 5) if k * p <= brut)
            x, y = 14, H - 14
            t.create_line(x, y - 6, x, y, x + d / mpp, y, x + d / mpp, y - 6, width=2, fill="#222")
            t.create_text(x + 5, y - 5, anchor="sw", text=f"{d / 1000:g} km" if d >= 1000 else f"{d:g} m",
                          font=("TkDefaultFont", 9), fill="#222")
            if self.cache.erreur and not any(c in self.images for c in self.voulues):
                etiquette(L / 2, H / 2, f"Carte OpenStreetMap indisponible\n{self.cache.erreur}", "center", taille=11)

        def _ouvrier_tuiles(self):
            while True:
                cle = self.a_charger.get()
                if cle not in self.voulues:              # la carte a bougé entre-temps
                    continue
                png = self.cache.lire(*cle)
                self.taches.put(lambda c=cle, p=png: self._poser_tuile(c, p))

        def _poser_tuile(self, cle, png):
            try:
                self.images[cle] = tk.PhotoImage(data=png, format="png")
                self.echecs.pop(cle, None)
            except Exception:
                self.echecs[cle] = time.time()
            while len(self.images) > 500:
                self.images.popitem(last=False)
            if cle in self.voulues and self.dessin_prevu is None:
                self.dessin_prevu = self.after(25, self._dessiner)

        # ------------------------------------------------ catalogue des dalles
        def _blocs_visibles(self):
            o, n = self._vers_lonlat(0, 0)
            es, s = self._vers_lonlat(self.toile.winfo_width(), self.toile.winfo_height())
            return [(i, j) for i in range(math.floor(o / BLOC_LON), math.floor(es / BLOC_LON) + 1)
                    for j in range(math.floor(s / BLOC_LAT), math.floor(n / BLOC_LAT) + 1)]

        def _blocs_en_panne(self):
            return self.z >= ZOOM_DALLES and any(self.blocs.get(b) == "panne" for b in self._blocs_visibles())

        def _au_repos(self):
            """La carte ne bouge plus : on demande les dalles qui manquent."""
            self.repos_prevu = None
            lon, lat = monde_vers_lonlat(self.mx, self.my)
            CONFIG.valeurs["vue"] = [round(lon, 5), round(lat, 5), self.z]
            if self.z < ZOOM_DALLES:
                return
            for b in self._blocs_visibles():
                if self.blocs.get(b) in (None, "panne"):
                    self.blocs[b] = "attente"
                    self._en_fond(lambda b=b: chercher_dalles(b[0] * BLOC_LON, b[1] * BLOC_LAT,
                                                              (b[0] + 1) * BLOC_LON, (b[1] + 1) * BLOC_LAT),
                                  lambda r, err, b=b: self._recevoir_bloc(b, r, err))
            if self.dessin_prevu is None:
                self.dessin_prevu = self.after_idle(self._dessiner)

        def _recevoir_bloc(self, b, dalles, err):
            self.blocs[b] = "panne" if err else "ok"
            if err:
                self._statut(f"Catalogue des dalles : {explication_reseau(err)}.")
            for d in dalles or []:
                self.catalogue.setdefault(d.id, d)
            if self.attendue and not any(v == "attente" for v in self.blocs.values()):
                lon, lat = self.attendue
                self.attendue = None
                trouvees = self._dalles_en(lon, lat)
                if trouvees and not self.choisies:
                    self._basculer(trouvees, garder_message=True)
                elif not trouvees and not err:
                    self._statut("Pas de dalle LiDAR HD disponible à cet endroit pour l'instant.")
            if self.dessin_prevu is None:
                self.dessin_prevu = self.after_idle(self._dessiner)

        attendue = None

        def _dalles_en(self, lon, lat):
            return [d for d in self.catalogue.values() if d.contient(lon, lat)]

        # ----------------------------------------------------------- souris
        def _appuie(self, ev):
            if "attribution" in self.toile.gettags("current"):
                self.glisse = None
                return
            self.glisse = [ev.x, ev.y, self.mx, self.my, False]

        def _tire(self, ev):
            if not self.glisse:
                return
            dx, dy = ev.x - self.glisse[0], ev.y - self.glisse[1]
            if self.glisse[4] or math.hypot(dx, dy) > 4 * self.ech:
                self.glisse[4] = True
                n = 256 * 2 ** self.z
                self.mx, self.my = self.glisse[2] - dx / n, min(max(self.glisse[3] - dy / n, 0), 1)
                self._redessiner()

        def _lache(self, ev):
            g, self.glisse = self.glisse, None
            if not g or g[4]:
                return
            if self.z < ZOOM_DALLES:                     # vue d'ensemble : un clic rapproche
                lon, lat = self._vers_lonlat(ev.x, ev.y)
                self._aller(lon, lat, min(self.z + 3, ZOOM_DALLES))
                return
            trouvees = self._dalles_en(*self._vers_lonlat(ev.x, ev.y))
            if trouvees:
                self._basculer(trouvees)
            else:
                self._statut("Pas de dalle LiDAR HD disponible à cet endroit.")

        def _survole(self, ev):
            lon, lat = self._vers_lonlat(ev.x, ev.y)
            texte = f"{lat:.5f}, {lon:.5f}"
            if self.z >= ZOOM_DALLES:
                for d in self._dalles_en(lon, lat)[:2]:
                    texte += (f"   |   dalle {d.repere} · {d.taille / 1e6:.0f} Mo · {d.points / 1e6:.0f} M points"
                              f" · {d.date}" + (" · déjà téléchargée" if d.presente(self.dossier) else ""))
            t = self.toile
            t.delete("info")
            i = t.create_text(12, 10, anchor="nw", text=texte, font=("TkDefaultFont", 10), fill="#111", tags="info")
            b = t.bbox(i)
            t.create_rectangle(b[0] - 6, b[1] - 4, b[2] + 6, b[3] + 4, fill="white", outline="#bbb", tags="info")
            t.tag_raise(i)

        cran = 0

        def _molette(self, ev):
            self.cran += ev.delta                        # un pavé tactile envoie des fractions de cran
            if abs(self.cran) >= 120 or sys.platform == "darwin":
                sens, self.cran = (1 if self.cran > 0 else -1), 0
                self._zoomer(sens, ev.x, ev.y)

        def _zoomer(self, sens, x, y):
            z = min(max(self.z + sens, 5), 19)
            if z == self.z:
                return
            n, (cx, cy) = 256 * 2 ** self.z, self._coin()
            px, py = (x + cx) / n, (y + cy) / n          # ce point reste sous le curseur
            k = 2.0 ** (self.z - z)
            self.mx, self.my, self.z = px + (self.mx - px) * k, py + (self.my - py) * k, z
            self._redessiner()

        def _aller(self, lon, lat, z):
            self.mx, self.my = (float(v) for v in lonlat_vers_monde(lon, lat))
            self.z = z
            self._redessiner()

        # -------------------------------------------------------- recherche
        def _chercher(self):
            texte = self.champ.get().strip()
            if not texte:
                return
            self._statut("Recherche du lieu…")
            self._en_fond(lambda: chercher_lieu(texte), lambda r, err: self._montrer_lieux(texte, r, err))

        def _montrer_lieux(self, texte, lieux, err):
            self.liste.delete(0, "end")
            self.lieux = lieux or []
            if err:
                self._statut(f"Recherche impossible : {explication_reseau(err)}.")
                return
            if not lieux:
                self._statut(f"Aucun lieu trouvé pour « {texte} ». Vous pouvez aussi vous déplacer sur la carte.")
                return
            for l in lieux:
                self.liste.insert("end", l["nom"] + (f"  ({l['detail']})" if l["detail"] else ""))
            self.liste.selection_set(0)
            self._aller_au_lieu()
            self._statut("" if len(lieux) == 1 else
                         "Ce n'est pas le bon endroit ? Choisissez dans la liste, ou déplacez la carte.")

        def _aller_au_lieu(self):
            s = self.liste.curselection()
            if not s:
                return
            l = self.lieux[s[0]]
            self.repere = (l["lon"], l["lat"])
            self.attendue = self.repere if not self.choisies else None
            self._aller(l["lon"], l["lat"], 15)

        # --------------------------------------------------------- sélection
        def _basculer(self, dalles, garder_message=False):
            if self.en_cours:
                return
            if all(d.id in self.choisies for d in dalles):
                for d in dalles:
                    del self.choisies[d.id]
            else:
                for d in dalles:
                    self.choisies[d.id] = d
            if not garder_message:
                self._statut("")
            self._actualiser_liste()
            self._redessiner()

        def _retirer(self, ids):
            if not self.en_cours:
                for i in ids:
                    self.choisies.pop(i, None)
                self._actualiser_liste()
                self._redessiner()

        def _montrer_dalle(self):
            s = self.table.selection()
            if s and s[0] in self.choisies:
                c = self.choisies[s[0]].contour
                self._aller(sum(q[0] for q in c[:4]) / 4, sum(q[1] for q in c[:4]) / 4, 15)

        def _actualiser_liste(self):
            self.table.delete(*self.table.get_children())
            manque = 0
            for d in self.choisies.values():
                la = d.presente(self.dossier)
                manque += 0 if la else d.taille
                self.table.insert("", "end", iid=d.id, text=d.repere,
                                  values=(d.date, f"{d.taille / 1e6:.0f} Mo", "sur ce PC" if la else "à télécharger"))
            n = len(self.choisies)
            self.total.configure(text=f"{n} dalle{'s' if n > 1 else ''}"
                                      + (f" · {manque / 1e6:.0f} Mo à télécharger" if manque else "") if n else
                                 "Aucune dalle choisie")
            self.bouton.configure(text="Annuler le téléchargement" if self.en_cours else
                                  "Télécharger et voir en 3D" if manque else "Voir en 3D",
                                  state="normal" if n else "disabled")

        def _statut(self, texte):
            self.etat.configure(text=texte)

        # ----------------------------------------------------- téléchargement
        def _principal(self):
            if self.en_cours:
                self.arret.set()
                self._statut("Arrêt en cours…")
                return
            dalles = list(self.choisies.values())
            manque = [d for d in dalles if not d.presente(self.dossier)]
            reste = sum(d.taille for d in manque)
            if reste > 2e9 and not messagebox.askokcancel(
                    "Gros téléchargement", f"{len(manque)} dalles, {reste / 1e9:.1f} Go à télécharger.\nContinuer ?"):
                return
            if not manque:
                self._voir([d.chemin(self.dossier) for d in dalles])
                return
            self.en_cours = True
            self.arret.clear()
            self._actualiser_liste()
            total = max(reste, 1)
            dernier = [0.0]

            def travail():
                fait = 0
                for k, d in enumerate(manque, 1):
                    def progres(o, base=fait, k=k, d=d):
                        if time.time() - dernier[0] > .15:
                            dernier[0] = time.time()
                            s = f"Dalle {d.repere} ({k}/{len(manque)}) — {o / 1e6:.0f} / {d.taille / 1e6:.0f} Mo"
                            self.taches.put(lambda: (self.barre.configure(value=(base + o) / total), self._statut(s)))
                    telecharger(d, self.dossier, progres, self.arret)
                    fait += d.taille
                    self.taches.put(self._actualiser_liste)

            def suite(_, err):
                self.en_cours = False
                self.barre.configure(value=0)
                self._actualiser_liste()
                self._redessiner()
                if isinstance(err, Annulation):
                    self._statut("Téléchargement arrêté. Il reprendra au même endroit la prochaine fois.")
                elif err:
                    self._statut(f"Téléchargement interrompu : {explication_reseau(err)}. "
                                 "Recliquez pour reprendre où il s'est arrêté.")
                else:
                    self._voir([d.chemin(self.dossier) for d in dalles])
            threading.Thread(target=lambda: self._executer(travail, suite), daemon=True).start()

        def _executer(self, travail, suite):
            try:
                travail()
                err = None
            except Exception as ex:
                err = ex
            self.taches.put(lambda: suite(None, err))

        # --------------------------------------------------------- vue 3D
        def _voir(self, fichiers):
            """La vue 3D tourne à part : la carte reste ouverte pour d'autres dalles."""
            cmd = [sys.executable] + ([] if getattr(sys, "frozen", False) else [str(Path(__file__).resolve())])
            cmd += [str(f) for f in fichiers]
            if self.repere:
                cmd += [f"--repere={self.repere[1]:.6f},{self.repere[0]:.6f}"]
            try:
                # La variable donne à la vue 3D sa propre copie quand le programme est un .exe
                p = subprocess.Popen(cmd, env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"})
            except OSError as ex:
                messagebox.showerror("Vue 3D", f"Impossible d'ouvrir la vue 3D :\n{ex}")
                return
            self._statut("La vue 3D s'ouvre dans une autre fenêtre.")
            self.after(1500, lambda: self._surveiller(p))

        def _surveiller(self, p):
            if p.poll() is None:
                self.after(1500, lambda: self._surveiller(p))
            elif p.returncode:
                self._statut("La vue 3D s'est fermée sur une erreur : le détail est dans la fenêtre noire (console).")

        def _ouvrir_local(self):
            f = filedialog.askopenfilenames(parent=self, title="Choisir une ou plusieurs dalles",
                                            initialdir=self.dossier if self.dossier.is_dir() else None,
                                            filetypes=[("Nuages de points", "*.laz *.las"), ("Tous", "*.*")])
            if f:
                repere, self.repere = self.repere, None
                self._voir(list(f))
                self.repere = repere

        def _changer_dossier(self):
            d = filedialog.askdirectory(parent=self, title="Dossier où ranger les dalles",
                                        initialdir=self.dossier if self.dossier.is_dir() else None)
            if d:
                self.dossier = Path(d)
                CONFIG.ecrire(dossier_dalles=d)
                self._actualiser_liste()
                self._redessiner()
                self._statut(f"Dalles rangées dans {d}")

        def _fermer(self):
            self.arret.set()
            CONFIG.ecrire()
            self.destroy()

    app = Carte()
    if os.environ.get("LIDARSURF_TEST"):                 # utilisé par les tests automatiques
        return app
    app.mainloop()
    os._exit(0)                                          # n'attend pas les requêtes réseau en cours


# ============================================================================
#  DIAGNOSTIC ET DÉMARRAGE
# ============================================================================
def diagnostic():
    from importlib.metadata import PackageNotFoundError, version
    print(f"\nLidarSurf {VERSION} — diagnostic")
    print(f"  Python {sys.version.split()[0]} : {sys.executable}")
    fige = getattr(sys, "frozen", False)
    for p in [] if fige else list(_MODULES.values()) + ["cupy-cuda12x", "nvidia-cuda-nvrtc-cu12"]:
        try:
            print(f"  {p:24s} {version(p)}")
        except PackageNotFoundError:
            print(f"  {p:24s} absent")
    try:
        import tkinter
        print(f"  {'tkinter':24s} {tkinter.TkVersion}")
    except ImportError:
        print("  tkinter                  ABSENT : la carte ne pourra pas s'ouvrir")
    CALCUL.initialiser()
    if fige:
        CALCUL.raison = "la version .exe n'embarque pas CUDA"
    if CALCUL.cuda:
        # Même enchaînement que pour une vraie dalle, sur un petit terrain
        try:
            xp = CALCUL.xp
            k = xp.asarray(np.array([0, 1, 1, 3]))
            c = xp.zeros(4, xp.float32)
            maximum_en(xp, c, k, xp.asarray(np.array([1, 2, 5, 3], np.float32)))
            xp.bincount(k, xp.asarray(np.ones(4, np.float32)), 4)
            assert vers_numpy(c).tolist() == [1, 5, 0, 3]
            z = xp.asarray(np.random.default_rng(0).random((64, 64), np.float32))
            boucher_trous(xp, z, z > .3, 4)
        except Exception as e:
            print(f"\n  CUDA : carte vue ({CALCUL.nom}) mais calcul refusé : {type(e).__name__} : {e}")
            return 1
    print(f"\n  Calcul : {CALCUL.resume()}")
    if not CALCUL.cuda:
        print("  (LidarSurf fonctionne quand même : seule la préparation est un peu plus lente.)")
    return 0


def lire_arguments(args=None):
    a = argparse.ArgumentParser(prog="lidar_surf", description="LiDAR HD de l'IGN : carte des dalles et vue 3D.")
    a.add_argument("fichiers", nargs="*", help="dalles .laz / .las à ouvrir directement en 3D")
    a.add_argument("--points", type=int, default=0, help="nombre de mailles visé")
    a.add_argument("--arete-max", type=float, default=100.0, help="trous plus larges laissés vides (m)")
    a.add_argument("--repere", type=lambda s: tuple(float(v) for v in reversed(s.split(","))), default=None,
                   help="lat,lon d'un point à marquer")
    a.add_argument("--sans-cuda", action="store_true", help="calcul sur le processeur uniquement")
    a.add_argument("--diagnostic", action="store_true", help="vérifie l'installation")
    return a.parse_args(args)


def principal():
    options = lire_arguments()
    if options.diagnostic:
        return diagnostic()
    if options.fichiers:
        Visionneuse.options = options
        # Chargés par leur nom à l'exécution : les citer ici suffit à PyInstaller
        import glcontext, lazrs                                                    # noqa: F401,E401
        import moderngl_window.context.pyglet.window                               # noqa: F401
        sys.argv = sys.argv[:1]                          # moderngl-window relit ces arguments
        mglw.run_window_config(Visionneuse)
        sys.stdout.flush()
        os._exit(0)                                      # un calcul en cours ne bloque pas la fermeture
    try:
        lancer_carte()
    except ImportError as e:
        if "tkinter" not in str(e):
            raise
        print("Tkinter manque dans ce Python : réinstallez Python depuis python.org en gardant "
              "l'option « tcl/tk and IDLE ».")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(principal())
