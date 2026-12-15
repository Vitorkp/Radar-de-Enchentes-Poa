"""Nível do Guaíba e cenários de previsão.

O nível atual vem da telemetria da ANA (estação Cais Mauá, a mesma régua usada
pela Defesa Civil de Porto Alegre). Se o serviço não responder, o app pede o
valor manualmente, que é o que se faz olhando o boletim do dia.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
import xml.etree.ElementTree as ET

import numpy as np
import requests

ESTACAO_CAIS_MAUA = "87450004"
URL_ANA = "https://telemetriaws1.ana.gov.br/ServiceANA.asmx/DadosHidrometeorologicos"


@dataclass
class Leitura:
    nivel_m: float # Nível do Guaíba em metros.
    quando: datetime  # Data e horário em que a medição foi realizada.
    fonte: str  # Identifica a origem da informação, neste caso, a telemtria da ANA.

# Função responsável por buscar o nível atual do Guaíba.
# timeout=10 significa que a requisição terá até 10 segundos para responder.
def nivel_atual(timeout: float = 10) -> Leitura | None:
    """Última leitura de nível da estação do Cais Mauá. None se não der."""
    fim = datetime.now()
    ini = fim - timedelta(days=2)
    params = {
        "codEstacao": ESTACAO_CAIS_MAUA,
        "dataInicio": ini.strftime("%d/%m/%Y"),
        "dataFim": fim.strftime("%d/%m/%Y"),
    }
    try:
        r = requests.get(URL_ANA, params=params, timeout=timeout)  # Tenta acessar o serviço da ANA e interpretar a resposta.
        r.raise_for_status()   # Verifica se a resposta HTTP foi bem-sucedida.
        raiz = ET.fromstring(r.content)   # Interpreta o conteúdo XML recebido da ANA.
    except (requests.RequestException, ET.ParseError):
        return None

    leituras = []
    for reg in raiz.iter():
        if not reg.tag.endswith("DadosHidrometereologicos"): # Procura os registros que contêm dados hidrometeorológicos.
            continue
        campos = {filho.tag.split("}")[-1]: (filho.text or "").strip() for filho in reg}
        nivel, data = campos.get("Nivel"), campos.get("DataHora")
        if not nivel or not data:
            continue
        try:
            quando = datetime.strptime(data[:19], "%Y-%m-%d %H:%M:%S")
            leituras.append((quando, float(nivel) / 100))  # a ANA informa em cm
        except ValueError:
            continue
    if not leituras:
        return None
    quando, nivel = max(leituras)
    return Leitura(nivel_m=round(nivel, 2), quando=quando, fonte="ANA / telemetria Cais Mauá")


def cenarios(minimo: float, maximo: float, n: int = 500, semente: int = 0) -> np.ndarray:
    """Gera cenários de pico a partir de uma faixa de previsão (ex.: boletim
    do IPH/UFRGS ou da Defesa Civil diz "entre 4,2 m e 4,8 m").

    Distribuição triangular com moda no meio da faixa: os extremos são menos
    prováveis que o centro.
    """
    minimo, maximo = sorted((float(minimo), float(maximo)))
    if maximo - minimo < 1e-6:
        return np.full(n, minimo)
    rng = np.random.default_rng(semente)
    return rng.triangular(minimo, (minimo + maximo) / 2, maximo, size=n)


def chance_de_alagar(cota_corte: float, cenarios_pico: np.ndarray) -> float:
    """Fração dos cenários em que o pico passa da cota de corte do endereço."""
    if not np.isfinite(cota_corte):
        return 0.0
    return float((cenarios_pico >= cota_corte).mean())
