from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DADOS_BRUTOS = RAIZ / "data" / "raw"
DADOS = RAIZ / "data" / "processed"
MODELOS = RAIZ / "models"
CONHECIMENTO = RAIZ / "conhecimento"

RELEVO_TIF = DADOS / "relevo_poa.tif"
AGUA_TIF = DADOS / "agua_poa.tif"
COTA_TIF = DADOS / "cota_corte_poa.tif"
BAIRROS_GEOJSON = DADOS / "bairros.geojson"
MANCHAS_GEOJSON = DADOS / "manchas_ufrgs.geojson"
RISCO_BAIRROS_CSV = DADOS / "risco_por_bairro.csv"

MODELO_TXT = MODELOS / "lgbm_inundacao.txt"
MODELO_META = MODELOS / "metadados.json"

# Faixa de níveis que o app trabalha (régua do Cais Mauá, em metros)
NIVEL_MIN = 2.0
NIVEL_MAX = 8.0
PASSO_NIVEL = 0.05

# Referências da régua do Cais Mauá usadas pela Defesa Civil de Porto Alegre
COTA_ALERTA = 2.50
COTA_INUNDACAO = 3.00
# Altura de projeto do sistema de proteção (Muro da Mauá + diques)
COTA_PROTECAO = 6.00
# Pico de maio de 2024
PICO_2024 = 5.35

# Bairros que ficam atrás do sistema de proteção contra cheias (diques, Muro
# da Mauá e casas de bombas), no todo ou em parte. É uma aproximação por bairro:
# o traçado exato dos diques não está nos dados abertos que usamos.
BAIRROS_PROTEGIDOS = {
    "CENTRO HISTÓRICO", "FLORESTA", "SÃO GERALDO", "NAVEGANTES", "HUMAITÁ",
    "FARRAPOS", "ANCHIETA", "SÃO JOÃO", "SARANDI", "MENINO DEUS",
    "PRAIA DE BELAS", "CIDADE BAIXA", "AZENHA", "CRISTAL",
}
