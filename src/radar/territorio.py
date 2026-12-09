"""Bairros, geocodificação de endereços e estatísticas por bairro."""
from __future__ import annotations

import io
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import rasterize
from shapely.geometry import Point

from . import config

URL_NOMINATIM = "https://nominatim.openstreetmap.org/search"
# caixa de Porto Alegre para restringir a busca (lon/lat)
VIEWBOX = "-51.32,-29.92,-51.00,-30.28"


@dataclass
class Local:
    lat: float
    lon: float
    descricao: str


def geocodificar(endereco: str, timeout: float = 10) -> list[Local]:
    """Busca o endereço no OpenStreetMap (Nominatim), só dentro de Porto Alegre."""
    consulta = endereco if "porto alegre" in endereco.lower() else f"{endereco}, Porto Alegre, RS"
    params = {
        "q": consulta, "format": "jsonv2", "limit": 5, "countrycodes": "br",
        "viewbox": VIEWBOX, "bounded": 1, "accept-language": "pt-BR",
    }
    headers = {"User-Agent": "radar-enchentes-poa/1.0 (projeto academico)"}
    try:
        r = requests.get(URL_NOMINATIM, params=params, headers=headers, timeout=timeout)
        r.raise_for_status()
        return [Local(float(x["lat"]), float(x["lon"]), x.get("display_name", "")) for x in r.json()]
    except (requests.RequestException, ValueError, KeyError):
        return []


class Territorio:
    """Bairros + raster de cota de corte, para consultas rápidas no app."""

    def __init__(self):
        self.bairros = gpd.read_file(config.BAIRROS_GEOJSON)
        self.bairros["id"] = np.arange(1, len(self.bairros) + 1)
        with rasterio.open(config.COTA_TIF) as r:
            self.cota = r.read(1)
            self.transform = r.transform
            self.bounds = r.bounds
        self.id_bairro = rasterize(
            [(g, i) for g, i in zip(self.bairros.geometry, self.bairros["id"])],
            out_shape=self.cota.shape, transform=self.transform, fill=0, dtype="int16",
        )
        protegidos = self.bairros.loc[self.bairros["protegido"], "id"].to_numpy()
        self.px_protegido = np.isin(self.id_bairro, protegidos)
        self.px_validos = self.id_bairro > 0
        self.n_px = np.bincount(self.id_bairro.ravel(), minlength=len(self.bairros) + 1)

    def bairro_em(self, lat: float, lon: float) -> pd.Series | None:
        hit = self.bairros[self.bairros.contains(Point(lon, lat))]
        return None if hit.empty else hit.iloc[0]

    def cota_efetiva(self, sistema_funciona: bool) -> np.ndarray:
        """Cota de corte considerando (ou não) o sistema de proteção contra cheias.

        Com o sistema funcionando, a água só entra nos bairros protegidos se o
        rio passar da altura de projeto do sistema (~6 m).
        """
        if not sistema_funciona:
            return self.cota
        return np.where(self.px_protegido, np.maximum(self.cota, config.COTA_PROTECAO), self.cota)

    def estatisticas(self, nivel: float, sistema_funciona: bool) -> pd.DataFrame:
        cota = self.cota_efetiva(sistema_funciona)
        alaga = self.px_validos & (cota <= nivel)
        ids = self.id_bairro[alaga]
        n = len(self.bairros) + 1
        frac = np.bincount(ids, minlength=n) / np.maximum(self.n_px, 1)
        # lâmina d'água: quanto o rio passou da cota de corte de cada pixel
        lamina = np.clip(nivel - self.cota[alaga], 0.05, None)
        prof_media = np.bincount(ids, weights=lamina, minlength=n) / np.maximum(np.bincount(ids, minlength=n), 1)

        df = self.bairros.drop(columns="geometry").copy()
        df["area_alagada_pct"] = (frac[df["id"]] * 100).round(1)
        df["profundidade_media_m"] = np.where(frac[df["id"]] > 0, prof_media[df["id"]], 0).round(2)
        # supõe população distribuída por igual na área do bairro
        df["pessoas_expostas"] = (df["populacao"] * frac[df["id"]]).round().astype(int)
        df["idosos_expostos"] = (df["idosos_60mais"].fillna(0) * frac[df["id"]]).round().astype(int)
        df["criancas_expostas"] = (df["criancas_0a14"].fillna(0) * frac[df["id"]]).round().astype(int)
        df["vulneraveis_expostos"] = df["idosos_expostos"] + df["criancas_expostas"]
        return df

    def imagem_mancha(self, nivel: float, sistema_funciona: bool) -> bytes:
        """PNG transparente com os pixels que alagam no nível escolhido."""
        from PIL import Image

        cota = self.cota_efetiva(sistema_funciona)
        alaga = self.px_validos & (cota <= nivel)
        rgba = np.zeros((*alaga.shape, 4), dtype="uint8")
        rgba[alaga] = (33, 113, 181, 170)
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    @property
    def limites_folium(self):
        b = self.bounds
        return [[b.bottom, b.left], [b.top, b.right]]
