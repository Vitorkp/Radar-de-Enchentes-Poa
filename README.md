
# 🌊 Radar de Enchentes POA — Previsão para Risco e Plano de Ação por Endereço

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![ODS 11](https://img.shields.io/badge/ONU-ODS%2011.5-FD9D24)
![ODS 13](https://img.shields.io/badge/ONU-ODS%2013.1%20%7C%2013.3-3F7E44)

> **"Os mapas existentes mostram onde a água pode chegar. O nosso diz o que você precisa fazer no seu endereço."**

Sistema web interativo desenvolvido para avaliar o risco de inundação por endereço e bairro em **Porto Alegre (RS)**, combinando **Machine Learning Geoespacial** e **IA Generativa com RAG** sobre cartilhas oficiais da Defesa Civil.

🔗 **Acesse a aplicação online:** `[por enquanto não temos]`

---

## 👥 Integrantes
* **[Vitor Kannã]** — `(https://github.com/Vitorkp)`
* **[Enzo Nozari]** — `(https://github.com/nozari-enzo)`

---

## 🎯 Alinhamento com as ODS da ONU

Este projeto atende diretamente à **Agenda 2030 da ONU**:

* **ODS 11 — Cidades e Comunidades Sustentáveis (Principal):**
  * **Meta 11.5:** *Até 2030, reduzir significativamente o número de mortes e o número de pessoas afetadas por desastres e substancialmente diminuir as perdas econômicas diretas causadas por eles, incluindo os desastres relacionados à água, com o foco em proteger os pobres e as pessoas em situação de vulnerabilidade.*
* **ODS 13 — Ação Contra a Mudança Global do Clima (Complementar):**
  * **Meta 13.1:** *Reforçar a resiliência e a capacidade de adaptação a riscos relacionados ao clima e às catástrofes naturais.*
  * **Meta 13.3:** *Melhorar a educação, aumentar a conscientização e a capacidade humana e institucional sobre mitigação, adaptação, redução de impacto e alerta precoce da mudança do clima.*

---

## 📋 Justificativa do Projeto

### 1. Qual é o problema, quem é afetado e por que importa?
Durante as enchentes históricas de maio de 2024 no Rio Grande do Sul, ficou evidente uma falha crítica na comunicação de risco: boletins meteorológicos e mapas estáticos divulgam cotas genéricas do Guaíba (ex.: *"nível em 4,50 m"*), mas o morador comum não sabe traduzir esse número para a realidade da sua rua. Além disso, populações vulneráveis (idosos, crianças, pessoas com mobilidade reduzida e moradores de bairros periféricos como Sarandi e Arquipélago) recebem orientações tardias ou fragmentadas sobre evacuação e abrigos.

### 2. Como a solução enfrenta o problema?
O **Radar de Enchentes POA** transforma dados hidrológicos e topográficos complexos em decisões práticas por meio de duas funcionalidades centrais:
1. **Modo "Agora" (Monitoramento):** Consulta o nível atual do Guaíba (telemetria da ANA, estação Cais Mauá), calcula a **cota de corte** do endereço digitado (a partir de qual nível do rio a rua alaga) e, a partir da faixa de pico do boletim oficial, estima a proporção de cenários de previsão que ultrapassam esse limite.
2. **Modo "Simulação" e Mapa de Vulnerabilidade:** Permite simular cenários (2,5 m a 6,0 m) com ou sem falha no sistema de proteção contra cheias, exibindo um mapa por bairros com dois filtros: **Perigo Físico** (profundidade estimada) e **Risco Social** (população, idosos e crianças expostos segundo o Censo IBGE).
3. **Plano de Ação Personalizado:** Gera um guia objetivo de preparação, evacuação e contatos oficiais adaptado ao perfil da família (idosos, crianças, pets, mobilidade reduzida).

### 3. Por que Inteligência Artificial faz sentido aqui?
* **Camada 1 — Machine Learning Geoespacial (LightGBM):** Uma regra determinística simples (*"nível do rio > altitude do terreno"*) falha em ambientes urbanos complexos devido a barreiras, micro-relevo, drenagem e proximidade de canais. O modelo de ML aprende a corrigir essa estimativa física cruzando elevação, declividade, posição no relevo e distância até rios e lagos, treinado com as manchas de inundação simuladas pela UFRGS e validado contra a mancha real de maio de 2024.
* **Camada 2 — LLM + RAG (Gemini API + FAISS):** Em momentos de crise, o cidadão precisa de instruções claras e confiáveis, não de tabelas técnicas. O modelo de linguagem traduz o risco numérico do endereço em linguagem acessível, enquanto a arquitetura **RAG (Retrieval-Augmented Generation)** restringe as respostas às orientações oficiais da Defesa Civil e do Ministério da Saúde, citando as fontes de cada orientação.

---

## 🧠 Como a IA foi integrada

```
Endereço ──► geocodificação (OpenStreetMap) ──► ponto (lat, lon)
                                                   │
Relevo Copernicus 30 m ──► atributos do terreno ───┤
                                                   ▼
                    LightGBM: P(alagar | terreno, nível do Guaíba)
                                                   │
               cota de corte do endereço  ◄────────┘
                    │        + nível atual (ANA) + faixa de previsão
                    ▼
            risco + cenários + perfil da família
                    │
Cartilhas ──► trechos ──► embeddings (Gemini) ──► FAISS ──► trechos relevantes
                    │                                          │
                    └──────────────► Gemini ◄──────────────────┘
                                       │
                         plano de ação com citações
```

### Camada 1: modelo de inundação (LightGBM)

* **Rótulos:** manchas de inundação simuladas pela UFRGS para 11 níveis do Guaíba (2,94 m a 7,00 m).
* **Atributos por pixel de ~30 m:** elevação, declividade, posição no relevo (TPI em 300 m e diferença para o mínimo em 900 m), distância até rio/lago, *cota física* (menor nível que conecta o ponto ao rio, calculada por reconstrução morfológica, ou seja, o "método da banheira" com conectividade) e o nível do Guaíba.
* **Restrição monotônica:** quanto mais alto o rio, maior a probabilidade de alagar. Isso garante uma cota de corte única por ponto.
* **Cota de corte:** menor nível do rio em que a probabilidade passa de 50%.

**Resultados.** Na validação cruzada por bairro, cada rodada testa o modelo em bairros que ele não viu no treino:

| Métrica | Regra física (banheira) | LightGBM |
|---|---|---|
| Acurácia | 0,936 | **0,959** |
| F1 | 0,882 | **0,922** |
| IoU (sobreposição das manchas) | 0,788 | **0,856** |

Na **validação externa com a mancha observada por satélite em 06/05/2024**, a IoU foi de **0,79 no modelo** contra 0,74 na regra física.

### Camada 2: plano de ação (LLM + RAG)

* As orientações da Defesa Civil e do Ministério da Saúde (pasta `conhecimento/`) são divididas em trechos.
* **Com a chave do Gemini:** os trechos viram embeddings (`gemini-embedding-001`) num índice **FAISS**. Para cada família, o sistema recupera os trechos que importam para o risco e o perfil (idosos, crianças, pets, mobilidade reduzida…), e o Gemini escreve o plano usando só esses trechos, com citação `[n]`.
* **Sem a chave (modo offline):** a busca usa TF-IDF e o plano é montado por regras, para a demonstração nunca depender de internet.
* A aba **"Pergunte à Defesa Civil"** usa o mesmo RAG para responder perguntas livres.

### Simulação por bairro e risco social

Para qualquer nível de 2,5 m a 6,0 m, com o sistema de proteção funcionando ou com falha, o app mostra a % da área de cada bairro que alaga, a lâmina média estimada e as pessoas, idosos e crianças expostos (Censo 2022).

---

## 🛠️ Tecnologias

* **Interface:** Streamlit, Folium (streamlit-folium), Plotly
* **Geoprocessamento:** GeoPandas, Shapely, Rasterio, SciPy, scikit-image
* **Machine learning:** LightGBM, scikit-learn
* **IA generativa:** Google Gemini (SDK `google-genai`), FAISS, TF-IDF de reserva
* **Serviços externos:** OpenStreetMap Nominatim (endereços) e telemetria da ANA (nível do Guaíba)

## 📊 Fontes de dados

| Dado | Fonte |
|---|---|
| Manchas de inundação simuladas (2,94 m a 7,00 m) e observada em 06/05/2024 | Possantti, I. et al. *Banco de dados das cheias na Região Hidrográfica do Lago Guaíba em maio de 2024*, UFRGS, v1.4. Zenodo, [doi:10.5281/zenodo.14617475](https://zenodo.org/records/14617475). CC-BY-4.0 |
| Relevo (modelo digital de superfície, 30 m) | Copernicus DEM GLO-30, © DLR e Airbus, distribuído pela ESA via AWS Open Data |
| Limites dos 94 bairros (LC 12.112/2016) | ObservaPOA / Prefeitura de Porto Alegre |
| População, domicílios, idosos e crianças por bairro | Censo 2022 (IBGE), tabelas do ObservaPOA |
| Abrigos e pessoas abrigadas em maio de 2024 | base da UFRGS (mesmo Zenodo acima) |
| Nível do Guaíba | ANA, telemetria da estação Cais Mauá (87450004) |
| Orientações à população | Defesa Civil Nacional, Defesa Civil RS, Prefeitura de Porto Alegre e Ministério da Saúde |

---

## ▶️ Como executar

Requer **Python 3.11+**.

```bash
git clone https://github.com/Vitorkp/Radar-de-Enchentes-Poa.git
cd Radar-de-Enchentes-Poa
python -m venv .venv
```

Ative o ambiente virtual (Windows: `.venv\Scripts\activate`; Linux/Mac: `source .venv/bin/activate`) e instale as dependências:

```bash
pip install -r requirements.txt
```

**(Opcional) Ative a IA generativa.** Crie uma chave gratuita em [Google AI Studio](https://aistudio.google.com/apikey), copie `.env.example` para `.env` e preencha `GEMINI_API_KEY`. Sem a chave, o app funciona em modo offline.

```bash
streamlit run app.py
```

O app abre em `http://localhost:8501`. Os dados processados e o modelo treinado já estão no repositório, então não é preciso rodar os scripts para usar o sistema.

### Refazer os dados e o modelo do zero

```bash
python scripts/01_baixar_relevo.py    # baixa o recorte do Copernicus GLO-30 (~2 min)
python scripts/02_preparar_dados.py   # bairros + Censo 2022 + manchas da UFRGS
python scripts/03_treinar_modelo.py   # treina o LightGBM, valida e gera o mapa de cota de corte (~2 min)
```

### Publicar online (Streamlit Community Cloud)

Conecte o repositório em [share.streamlit.io](https://share.streamlit.io), escolha `app.py` como arquivo principal e cole a chave em **Settings → Secrets** (veja `.streamlit/secrets.toml.example`).

---

## 📁 Estrutura

```
├── app.py                    # interface Streamlit
├── src/radar/
│   ├── atributos.py          # atributos do terreno (relevo, declividade, cota física…)
│   ├── modelo.py             # probabilidade de alagar e cota de corte
│   ├── territorio.py         # bairros, endereços, estatísticas e mancha por nível
│   ├── guaiba.py             # nível atual (ANA) e cenários de previsão
│   ├── rag.py                # base de conhecimento + busca (FAISS / TF-IDF)
│   ├── llm.py                # acesso ao Gemini
│   └── plano.py              # plano de ação e respostas do chat
├── scripts/                  # preparação dos dados e treino
├── conhecimento/             # orientações da Defesa Civil usadas pelo RAG
├── data/raw/                 # dados de origem
├── data/processed/           # relevo, bairros, manchas e mapa de cota de corte
└── models/                   # modelo LightGBM treinado + métricas
```

## ⚠️ Limitações

* O Copernicus é um modelo de **superfície** (inclui prédios e árvores) com 30 m de resolução. O modelo compensa parte disso, mas não enxerga o detalhe de um único lote.
* As manchas de treino são simulações **sem os diques**. O efeito do sistema de proteção é aplicado por bairro (aproximação), não pelo traçado exato dos diques.
* O sistema trata a cheia do Guaíba. Alagamentos por chuva forte e falhas de drenagem urbana não entram no modelo.
* A população exposta supõe moradores distribuídos por igual na área de cada bairro.
* **É uma ferramenta de apoio. A palavra final é sempre da Defesa Civil (199).**
