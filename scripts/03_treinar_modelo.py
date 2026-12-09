"""Treina o modelo LightGBM que estima se um ponto da cidade alaga para um
determinado nível do Guaíba, e gera o mapa de "cota de corte" da cidade.

Rótulos: manchas simuladas pela UFRGS para 11 níveis do Guaíba (2,94 m a 7,00 m).
Entradas: atributos do terreno calculados do Copernicus GLO-30 + o nível.

Validação: GroupKFold por bairro (o modelo é avaliado em bairros que ele não viu
no treino), comparando com a regra física pura ("banheira" com conectividade).
Validação externa: mancha observada por satélite em 06/05/2024.

Saídas:
  models/lgbm_inundacao.txt     modelo
  models/metadados.json         ajuste de referência, métricas, importância
  data/processed/cota_corte_poa.tif  nível do Guaíba a partir do qual cada pixel alaga
"""
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import rasterio
from rasterio.features import rasterize
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radar import atributos, config  # noqa: E402
from radar.modelo import cota_de_corte_lote  # noqa: E402

SEMENTE = 42
N_PIXELS = 150_000

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    # quanto mais alto o rio, maior a chance de alagar: o modelo é obrigado a respeitar isso
    "monotone_constraints": [1 if c in ("nivel", "margem_fisica", "margem_elev") else 0 for c in atributos.COLUNAS],
    "monotone_constraints_method": "advanced",
    "verbose": -1,
    "seed": SEMENTE,
}
RODADAS = 400


def iou(a: np.ndarray, b: np.ndarray) -> float:
    uniao = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / uniao) if uniao else 1.0


def main() -> None:
    t0 = time.time()
    grade = atributos.calcular_grade()
    print(f"grade {grade.shape} pronta em {time.time() - t0:.1f}s")

    bairros = gpd.read_file(config.BAIRROS_GEOJSON).to_crs(grade.crs)
    id_bairro = rasterize(
        [(g, i + 1) for i, g in enumerate(bairros.geometry)],
        out_shape=grade.shape, transform=grade.transform, fill=0, dtype="int16",
    )
    cidade = (id_bairro > 0) & ~grade.agua
    print(f"{cidade.sum():,} pixels de terra dentro de Porto Alegre")

    manchas = gpd.read_file(config.MANCHAS_GEOJSON).to_crs(grade.crs)
    simuladas = manchas[manchas["tipo"] == "simulada"].sort_values("nivel_m")
    observada = manchas[manchas["tipo"] == "observada"].iloc[0]
    niveis = simuladas["nivel_m"].to_numpy(dtype="float32")
    rotulos = np.stack([
        rasterize([(g, 1)], out_shape=grade.shape, transform=grade.transform, fill=0, dtype="uint8")
        for g in simuladas.geometry
    ]).astype(bool)
    obs_2024 = rasterize([(observada.geometry, 1)], out_shape=grade.shape,
                         transform=grade.transform, fill=0, dtype="uint8").astype(bool)

    # 1) ajuste entre a régua do Cais Mauá e a altitude do Copernicus:
    #    o deslocamento que faz a "banheira" bater melhor com as manchas da UFRGS
    cota_c = grade.cota_fisica[cidade]
    lab_c = rotulos[:, cidade]
    melhor = (-1.0, 0.0)
    for ajuste in np.arange(-3.0, 6.0, 0.05):
        m = np.mean([iou(cota_c <= n + ajuste, lab_c[i]) for i, n in enumerate(niveis)])
        if m > melhor[0]:
            melhor = (m, float(ajuste))
    ajuste = round(melhor[1], 2)
    print(f"ajuste régua -> altitude: {ajuste:+.2f} m (IoU médio da banheira = {melhor[0]:.3f})")

    # 2) amostra de pixels x níveis
    rng = np.random.default_rng(SEMENTE)
    lin_all, col_all = np.nonzero(cidade)
    pega = rng.choice(len(lin_all), size=min(N_PIXELS, len(lin_all)), replace=False)
    lin, col = lin_all[pega], col_all[pega]
    est = grade.estaticos(lin, col)
    n_px, n_niv = len(lin), len(niveis)
    X = atributos.montar_tabela({k: np.tile(v, n_niv) for k, v in est.items()},
                                np.repeat(niveis, n_px), ajuste)
    y = rotulos[:, lin, col].reshape(-1).astype(int)
    grupos = np.tile(id_bairro[lin, col], n_niv)
    print(f"tabela de treino: {len(X):,} linhas, {y.mean():.1%} alagadas")

    # 3) validação cruzada por bairro
    base = (X["margem_fisica"] >= 0).astype(int).to_numpy()
    prev = np.zeros(len(X))
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, grupos)):
        m = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], y[tr]), RODADAS)
        prev[te] = m.predict(X.iloc[te])
        print(f"  dobra {k + 1}: F1 = {f1_score(y[te], prev[te] >= 0.5):.3f}")

    pred = (prev >= 0.5).astype(int)
    metricas = {
        "modelo": {
            "acuracia": float((pred == y).mean()),
            "f1": float(f1_score(y, pred)),
            "iou": iou(pred.astype(bool), y.astype(bool)),
            "auc": float(roc_auc_score(y, prev)),
        },
        "banheira": {
            "acuracia": float((base == y).mean()),
            "f1": float(f1_score(y, base)),
            "iou": iou(base.astype(bool), y.astype(bool)),
        },
    }
    print(json.dumps(metricas, indent=2))

    # 4) modelo final com todos os dados
    modelo = lgb.train(PARAMS, lgb.Dataset(X, y), RODADAS)
    config.MODELOS.mkdir(parents=True, exist_ok=True)
    modelo.save_model(str(config.MODELO_TXT))

    # 5) cota de corte da cidade inteira
    lin_c, col_c = np.nonzero(cidade)
    cota_px = cota_de_corte_lote(modelo, grade.estaticos(lin_c, col_c), ajuste)
    cota = np.full(grade.shape, np.nan, dtype="float32")
    cota[lin_c, col_c] = cota_px
    perfil = {
        "driver": "GTiff", "height": grade.shape[0], "width": grade.shape[1], "count": 1,
        "dtype": "float32", "crs": grade.crs, "transform": grade.transform,
        "nodata": np.nan, "compress": "deflate", "predictor": 3,
    }
    with rasterio.open(config.COTA_TIF, "w", **perfil) as dst:
        dst.write(cota, 1)

    # 6) validação externa: mancha observada em 06/05/2024 (Guaíba em ~5,3 m)
    obs_c = obs_2024[cidade]
    alaga_modelo = cota_px <= 5.30
    alaga_banheira = cota_c <= 5.30 + ajuste
    metricas["observada_2024"] = {
        "iou_modelo": iou(alaga_modelo, obs_c),
        "iou_banheira": iou(alaga_banheira, obs_c),
        "acuracia_modelo": float((alaga_modelo == obs_c).mean()),
        "acuracia_banheira": float((alaga_banheira == obs_c).mean()),
    }
    print("validação com a mancha observada de 2024:", metricas["observada_2024"])

    importancia = dict(zip(atributos.COLUNAS, modelo.feature_importance("gain").round(1).tolist()))
    meta = {
        "ajuste_regua_altitude_m": ajuste,
        "niveis_treino": niveis.tolist(),
        "n_pixels_amostrados": int(n_px),
        "n_linhas_treino": int(len(X)),
        "metricas": metricas,
        "importancia_ganho": importancia,
        "colunas": atributos.COLUNAS,
    }
    config.MODELO_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"pronto em {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
