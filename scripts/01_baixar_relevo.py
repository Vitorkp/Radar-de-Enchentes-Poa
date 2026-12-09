"""Baixa o modelo digital de elevação Copernicus GLO-30 para Porto Alegre.

Usa os dois tiles de 1x1 grau que cobrem a cidade (S30 e S31, W052), lê só a
janela da cidade (os arquivos são COG, então o download é parcial) e salva:

  data/processed/relevo_poa.tif   -> elevação (m), float32
  data/processed/agua_poa.tif     -> máscara de água (WBM) do próprio Copernicus

Fonte: Copernicus DEM GLO-30, © DLR e Airbus, distribuído pela ESA / AWS Open Data.
"""
from pathlib import Path

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.windows import from_bounds

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "data" / "processed"

BASE = "https://copernicus-dem-30m.s3.amazonaws.com"
TILES = ["S30_00_W052_00", "S31_00_W052_00"]

# caixa de Porto Alegre com folga (lon_min, lat_min, lon_max, lat_max)
CAIXA = (-51.32, -30.28, -51.00, -29.92)


def url(tile: str, aux: str | None = None) -> str:
    pasta = f"Copernicus_DSM_COG_10_{tile}_DEM"
    if aux is None:
        return f"{BASE}/{pasta}/{pasta}.tif"
    return f"{BASE}/{pasta}/AUXFILES/Copernicus_DSM_COG_10_{tile}_{aux}.tif"


def recortar(urls: list[str], destino: Path, dtype: str) -> None:
    fontes = [rasterio.open(u) for u in urls]
    mosaico, transform = merge(fontes, bounds=CAIXA)
    perfil = fontes[0].profile.copy()
    perfil.update(
        driver="GTiff",
        height=mosaico.shape[1],
        width=mosaico.shape[2],
        transform=transform,
        dtype=dtype,
        compress="deflate",
        predictor=2 if dtype != "float32" else 3,
        tiled=False,
    )
    perfil.pop("blockxsize", None)
    perfil.pop("blockysize", None)
    with rasterio.open(destino, "w", **perfil) as dst:
        dst.write(mosaico.astype(dtype))
    for f in fontes:
        f.close()
    print(f"salvo {destino.relative_to(RAIZ)} {mosaico.shape[1:]} ")


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        recortar([url(t) for t in TILES], SAIDA / "relevo_poa.tif", "float32")
        recortar([url(t, "WBM") for t in TILES], SAIDA / "agua_poa.tif", "uint8")

    with rasterio.open(SAIDA / "relevo_poa.tif") as r:
        z = r.read(1)
        print("elevação min/mediana/max:", np.nanmin(z), np.nanmedian(z), np.nanmax(z))


if __name__ == "__main__":
    main()
