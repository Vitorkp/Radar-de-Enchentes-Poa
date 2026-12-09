"""Uso do modelo treinado: probabilidade de alagar e cota de corte."""
import json
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from . import atributos, config

NIVEIS = np.round(np.arange(config.NIVEL_MIN, config.NIVEL_MAX + 1e-9, config.PASSO_NIVEL), 2).astype("float32")


def carregar():
    # lê como texto e normaliza as quebras de linha: no Windows o git pode
    # converter o arquivo para CRLF, e o LightGBM não aceita esse formato
    texto = config.MODELO_TXT.read_bytes().decode("utf-8").replace("\r\n", "\n")
    modelo = lgb.Booster(model_str=texto)
    meta = json.loads(config.MODELO_META.read_text())
    return modelo, meta


def cota_de_corte_lote(modelo, estaticos: dict, ajuste: float, limiar: float = 0.5) -> np.ndarray:
    """Menor nível (em NIVEIS) com probabilidade >= limiar, para muitos pixels.

    O modelo é monotônico no nível, então dá para fazer busca binária em vez de
    testar todos os níveis. Pixels que não alagam nem no nível máximo recebem inf.
    """
    n = len(next(iter(estaticos.values())))
    lo = np.zeros(n, dtype=int)
    hi = np.full(n, len(NIVEIS), dtype=int)  # hi == len -> não alaga na faixa
    while True:
        ativo = lo < hi
        if not ativo.any():
            break
        meio = (lo + hi) // 2
        idx = np.nonzero(ativo)[0]
        X = atributos.montar_tabela({k: np.asarray(v)[idx] for k, v in estaticos.items()},
                                    NIVEIS[meio[idx]], ajuste)
        alaga = modelo.predict(X) >= limiar
        hi[idx[alaga]] = meio[idx[alaga]]
        lo[idx[~alaga]] = meio[idx[~alaga]] + 1
    cota = np.full(n, np.inf, dtype="float32")
    ok = lo < len(NIVEIS)
    cota[ok] = NIVEIS[lo[ok]]
    return cota


@dataclass
class Diagnostico:
    lat: float
    lon: float
    elevacao: float
    distancia_agua: float
    cota_corte: float          # nível do Guaíba a partir do qual o ponto alaga (inf = não alaga até 8 m)
    cota_fisica: float         # mesma ideia, pela regra física pura (banheira)
    niveis: np.ndarray
    probabilidades: np.ndarray

    def probabilidade(self, nivel: float) -> float:
        return float(np.interp(nivel, self.niveis, self.probabilidades))

    def profundidade(self, nivel: float) -> float:
        """Lâmina d'água estimada (m) se o rio chegar em `nivel`.

        Supõe a superfície da água plana: a lâmina é o quanto o rio passou da
        cota de corte do ponto. É uma estimativa grosseira.
        """
        if not np.isfinite(self.cota_corte) or nivel < self.cota_corte:
            return 0.0
        return float(nivel - self.cota_corte)


def diagnosticar(modelo, meta: dict, grade, lat: float, lon: float) -> Diagnostico | None:
    pos = grade.indice(lat, lon)
    if pos is None:
        return None
    lin, col = pos
    ajuste = meta["ajuste_regua_altitude_m"]

    # usa a mediana de uma janela 3x3 para não depender de um único pixel
    # (o Copernicus é um modelo de superfície e pega telhados e árvores)
    l0, l1 = max(0, lin - 1), min(grade.shape[0], lin + 2)
    c0, c1 = max(0, col - 1), min(grade.shape[1], col + 2)
    est = {k: np.array([np.median(v)], dtype="float32") for k, v in grade.estaticos(
        np.s_[l0:l1], np.s_[c0:c1]).items()}

    X = atributos.montar_tabela({k: np.repeat(v, len(NIVEIS)) for k, v in est.items()}, NIVEIS, ajuste)
    prob = modelo.predict(X)
    acima = np.nonzero(prob >= 0.5)[0]
    cota = float(NIVEIS[acima[0]]) if len(acima) else float("inf")

    return Diagnostico(
        lat=lat, lon=lon,
        elevacao=float(est["elevacao"][0]),
        distancia_agua=float(est["dist_agua"][0]),
        cota_corte=cota,
        cota_fisica=float(est["cota_fisica"][0] - ajuste),
        niveis=NIVEIS,
        probabilidades=prob,
    )
