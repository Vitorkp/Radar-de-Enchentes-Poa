"""Atributos do terreno usados pelo modelo.

Tudo sai de dois rasters do Copernicus GLO-30 (relevo e máscara de água), na
mesma grade de ~30 m. O cálculo leva poucos segundos, então não guardamos os
atributos em disco: o treino e o app recalculam a partir dos rasters.
"""
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.transform import Affine, rowcol
from scipy import ndimage
from skimage.morphology import reconstruction

from . import config

# ordem das colunas que o modelo recebe
COLUNAS = [
    "nivel",          # nível do Guaíba no cenário (m, régua do Cais Mauá)
    "elevacao",       # elevação do pixel (m, Copernicus)
    "declividade",    # graus
    "tpi_300",        # elevação menos a média num raio de ~300 m
    "rel_min_900",    # elevação menos o mínimo num raio de ~900 m
    "dist_agua",      # distância até rio/lago (m)
    "cota_fisica",    # nível mínimo que conecta o pixel à água (m, mesma referência da elevação)
    "margem_fisica",  # nivel + ajuste - cota_fisica
    "margem_elev",    # nivel + ajuste - elevacao
]


@dataclass
class Grade:
    transform: Affine
    crs: object
    elevacao: np.ndarray
    agua: np.ndarray
    declividade: np.ndarray
    tpi_300: np.ndarray
    rel_min_900: np.ndarray
    dist_agua: np.ndarray
    cota_fisica: np.ndarray

    @property
    def shape(self):
        return self.elevacao.shape

    def indice(self, lat: float, lon: float) -> tuple[int, int] | None:
        lin, col = rowcol(self.transform, lon, lat)
        if 0 <= lin < self.shape[0] and 0 <= col < self.shape[1]:
            return int(lin), int(col)
        return None

    def estaticos(self, lin, col) -> dict:
        """Atributos que não dependem do nível do rio, para um ou vários pixels."""
        return {
            "elevacao": self.elevacao[lin, col],
            "declividade": self.declividade[lin, col],
            "tpi_300": self.tpi_300[lin, col],
            "rel_min_900": self.rel_min_900[lin, col],
            "dist_agua": self.dist_agua[lin, col],
            "cota_fisica": self.cota_fisica[lin, col],
        }


def _tamanho_pixel(transform: Affine, lat_media: float) -> tuple[float, float]:
    """Tamanho do pixel em metros (dx, dy) numa grade em graus."""
    dy = abs(transform.e) * 111_320
    dx = abs(transform.a) * 111_320 * np.cos(np.radians(lat_media))
    return dx, dy


def calcular_grade() -> Grade:
    with rasterio.open(config.RELEVO_TIF) as r:
        z = r.read(1).astype("float32")
        transform, crs = r.transform, r.crs
    with rasterio.open(config.AGUA_TIF) as r:
        agua = r.read(1) > 0

    lat_media = transform.f + transform.e * z.shape[0] / 2
    dx, dy = _tamanho_pixel(transform, lat_media)

    # declividade em graus
    gy, gx = np.gradient(z, dy, dx)
    declividade = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")

    # posição relativa no relevo (vizinhança de ~300 m e ~900 m)
    tpi_300 = (z - ndimage.uniform_filter(z, size=11)).astype("float32")
    rel_min_900 = (z - ndimage.minimum_filter(z, size=31)).astype("float32")

    # distância até a água mais próxima, em metros
    dist_agua = ndimage.distance_transform_edt(~agua, sampling=(dy, dx)).astype("float32")

    # "cota física": menor nível de água que alcança o pixel partindo do rio,
    # passando só por terreno mais baixo que esse nível (método da banheira
    # com conectividade). É uma reconstrução morfológica por erosão.
    semente = np.where(agua, z, z.max()).astype("float32")
    cota_fisica = reconstruction(semente, z, method="erosion").astype("float32")

    return Grade(
        transform=transform,
        crs=crs,
        elevacao=z,
        agua=agua,
        declividade=declividade,
        tpi_300=tpi_300,
        rel_min_900=rel_min_900,
        dist_agua=dist_agua,
        cota_fisica=cota_fisica,
    )


def montar_tabela(estaticos: dict, niveis: np.ndarray, ajuste: float):
    """Monta a matriz de entrada do modelo cruzando pixels x níveis.

    `estaticos` vem de Grade.estaticos (arrays de mesmo tamanho n).
    `niveis` pode ser um escalar ou um array de tamanho n.
    """
    import pandas as pd

    df = pd.DataFrame({k: np.asarray(v, dtype="float32").ravel() for k, v in estaticos.items()})
    df["nivel"] = np.broadcast_to(np.asarray(niveis, dtype="float32"), len(df))
    agua_dem = df["nivel"] + ajuste
    df["margem_fisica"] = agua_dem - df["cota_fisica"]
    df["margem_elev"] = agua_dem - df["elevacao"]
    return df[COLUNAS]
