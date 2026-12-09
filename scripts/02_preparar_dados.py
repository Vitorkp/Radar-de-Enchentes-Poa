"""Prepara bairros (limites + Censo 2022) e manchas de inundação da UFRGS.

Entradas (data/raw):
  bairros_vigentes/          limites oficiais dos 94 bairros (ObservaPOA, LC 12.112/2016)
  censo2022_bairros.csv      população, domicílios e faixas etárias por bairro (Censo 2022 / ObservaPOA)
  abrigos_2024_por_bairro.csv  abrigos e pessoas abrigadas em maio de 2024 (base UFRGS)
  ufrgs_manchas.geojson      manchas simuladas por nível e mancha observada em 06/05/2024 (UFRGS, CC-BY-4.0)

Saídas (data/processed):
  bairros.geojson
  manchas_ufrgs.geojson
"""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.validation import make_valid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radar import config  # noqa: E402

# nomes que diferem entre o shapefile e as tabelas
ACERTOS = {
    "CEL. APARICIO BORGES": "CORONEL APARÍCIO BORGES",
    "MONTSERRAT": "MONT'SERRAT",
    "VILA  ASSUNÇÃO": "VILA ASSUNÇÃO",
    "PASSO D'AREIA": "PASSO DA AREIA",
}


def chave(nome: str) -> str:
    nome = " ".join(str(nome).upper().split())
    return ACERTOS.get(nome, nome)


def preparar_bairros() -> gpd.GeoDataFrame:
    b = gpd.read_file(config.DADOS_BRUTOS / "bairros_vigentes" / "bairros_vigentes.shp")
    b["chave"] = b["NOME"].map(chave)
    b["geometry"] = b.geometry.map(make_valid)
    # o Arquipélago vem em várias partes (ilhas): junta tudo num polígono só
    b = b.dissolve(by="chave", as_index=False)[["chave", "geometry"]]

    censo = pd.read_csv(config.DADOS_BRUTOS / "censo2022_bairros.csv")
    censo["chave"] = censo["bairro"].map(chave)
    censo = censo[[
        "chave", "bairro", "area_km2_tm_poa", "populacao_censo_2022", "dppo_2022",
        "pop_0a14_2022", "pop_60mais_2022",
    ]].rename(columns={
        "area_km2_tm_poa": "area_km2",
        "populacao_censo_2022": "populacao",
        "dppo_2022": "domicilios",
        "pop_0a14_2022": "criancas_0a14",
        "pop_60mais_2022": "idosos_60mais",
    })

    abrigos = pd.read_csv(config.DADOS_BRUTOS / "abrigos_2024_por_bairro.csv")
    abrigos["chave"] = abrigos["bairro"].map(chave)
    abrigos = abrigos.drop(columns="bairro").rename(columns={
        "abrigos": "abrigos_2024", "pessoas_abrigadas": "abrigados_2024",
    })

    b = b.merge(censo, on="chave", how="left").merge(abrigos, on="chave", how="left")
    faltando = b[b["bairro"].isna()]["chave"].tolist()
    if faltando:
        raise SystemExit(f"bairros sem dados do Censo: {faltando}")

    b[["abrigos_2024", "abrigados_2024"]] = b[["abrigos_2024", "abrigados_2024"]].fillna(0).astype(int)
    b["protegido"] = b["chave"].isin(config.BAIRROS_PROTEGIDOS)

    # simplifica em metros (tolerância de 5 m) e salva em lat/lon para o mapa
    b = b.to_crs(31982)
    b["geometry"] = b.geometry.simplify(5)
    b = b.to_crs(4326)
    return b


def preparar_manchas() -> gpd.GeoDataFrame:
    m = gpd.read_file(config.DADOS_BRUTOS / "ufrgs_manchas.geojson")
    m["geometry"] = m.geometry.map(make_valid)
    return m[["camada", "rotulo", "nivel_m", "tipo", "geometry"]]


def main() -> None:
    config.DADOS.mkdir(parents=True, exist_ok=True)
    b = preparar_bairros()
    b.to_file(config.BAIRROS_GEOJSON, driver="GeoJSON")
    print(f"{len(b)} bairros, {int(b['populacao'].sum()):,} habitantes, {int(b['protegido'].sum())} protegidos por diques")

    m = preparar_manchas()
    m.to_file(config.MANCHAS_GEOJSON, driver="GeoJSON")
    print(m[["rotulo", "nivel_m", "tipo"]].to_string(index=False))


if __name__ == "__main__":
    main()
