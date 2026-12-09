"""Radar de Enchentes POA — app Streamlit.

Rodar:  streamlit run app.py
"""
import sys
from pathlib import Path

import branca.colormap as cm
import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).parent / "src"))
from radar import atributos, config, guaiba, llm, modelo, plano, rag, territorio  # noqa: E402
from radar.plano import m  # noqa: E402

st.set_page_config(page_title="Radar de Enchentes POA", page_icon="🌊", layout="wide")

CENTRO_POA = (-30.05, -51.18)


# ---------------------------------------------------------------- recursos
@st.cache_resource(show_spinner="Carregando relevo e modelo…")
def recursos():
    grade = atributos.calcular_grade()
    mdl, meta = modelo.carregar()
    terr = territorio.Territorio()
    return grade, mdl, meta, terr


@st.cache_resource(show_spinner="Indexando as cartilhas da Defesa Civil…")
def buscador(_usa_gemini: bool):
    return rag.Buscador(rag.carregar_base())


@st.cache_data(ttl=600, show_spinner=False)
def leitura_ana():
    return guaiba.nivel_atual()


@st.cache_data(show_spinner=False)
def estatisticas(nivel: float, sistema_funciona: bool) -> pd.DataFrame:
    return terr.estatisticas(nivel, sistema_funciona)


@st.cache_data(show_spinner=False)
def png_mancha(nivel: float, sistema_funciona: bool) -> bytes:
    return terr.imagem_mancha(nivel, sistema_funciona)


grade, mdl, meta, terr = recursos()
busca = buscador(llm.disponivel())


def overlay_mancha(mapa, nivel, sistema_funciona, nome="Área alagada (modelo)"):
    import base64

    url = "data:image/png;base64," + base64.b64encode(png_mancha(nivel, sistema_funciona)).decode()
    folium.raster_layers.ImageOverlay(url, bounds=terr.limites_folium, name=nome, opacity=0.75).add_to(mapa)


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.title("🌊 Radar de Enchentes POA")
    st.caption("Risco de inundação e plano de ação por endereço em Porto Alegre")

    if llm.disponivel():
        st.success(f"IA generativa ativa: {llm.MODELO_TEXTO}", icon="✨")
    else:
        st.info("Modo offline: sem chave do Gemini, o plano é montado por regras.", icon="📴")

    st.subheader("Nível do Guaíba")
    leitura = leitura_ana()
    if leitura:
        st.metric("Cais Mauá agora", m(leitura.nivel_m), help=f"{leitura.fonte}, {leitura.quando:%d/%m %H:%M}")
        padrao = leitura.nivel_m
    else:
        st.caption("Não consegui ler a telemetria da ANA agora. Informe o nível do boletim oficial.")
        padrao = 1.50
    nivel_atual = st.number_input("Nível atual (m)", 0.0, 8.0, float(padrao), 0.05, format="%.2f")

    tem_previsao = st.checkbox("Tenho uma previsão de pico (boletim oficial)")
    faixa = None
    if tem_previsao:
        faixa = st.slider("Pico previsto entre (m)", 1.0, 8.0,
                          (round(nivel_atual, 1), round(nivel_atual + 0.5, 1)), 0.05)

    st.subheader("Sistema de proteção")
    falha = st.toggle("Simular falha nos diques/comportas (como em 2024)", value=False)
    sistema_funciona = not falha
    st.caption("Alerta: 2,50 m · Inundação: 3,00 m · Pico de 2024: 5,35 m")

aba_endereco, aba_simulacao, aba_chat, aba_sobre = st.tabs(
    ["📍 Meu endereço", "🗺️ Simulação por bairro", "💬 Pergunte à Defesa Civil", "🧠 Como funciona"]
)

# ---------------------------------------------------------------- aba 1: endereço
with aba_endereco:
    st.header("A partir de que nível do Guaíba a sua rua alaga?")
    col_busca, col_mapa = st.columns([1, 1.3])

    with col_busca:
        with st.form("busca"):
            texto = st.text_input("Endereço em Porto Alegre", placeholder="Ex.: Av. Sertório, 1000, Sarandi")
            enviar = st.form_submit_button("Buscar", type="primary")
        if enviar and texto.strip():
            achados = territorio.geocodificar(texto)
            if achados:
                st.session_state["candidatos"] = achados
                st.session_state["ponto"] = (achados[0].lat, achados[0].lon, achados[0].descricao)
            else:
                st.warning("Não encontrei esse endereço. Tente com o número e o bairro, ou clique no mapa.")
        candidatos = st.session_state.get("candidatos", [])
        if len(candidatos) > 1:
            escolha = st.selectbox("Resultados", range(len(candidatos)),
                                   format_func=lambda i: candidatos[i].descricao[:90])
            c = candidatos[escolha]
            st.session_state["ponto"] = (c.lat, c.lon, c.descricao)
        st.caption("Você também pode clicar no mapa para escolher o ponto.")

    ponto = st.session_state.get("ponto")
    diag = None
    if ponto:
        diag = modelo.diagnosticar(mdl, meta, grade, ponto[0], ponto[1])

    with col_mapa:
        centro = ponto[:2] if ponto else CENTRO_POA
        mapa = folium.Map(location=centro, zoom_start=15 if ponto else 11)
        nivel_mapa = max(faixa) if faixa else max(nivel_atual, config.COTA_INUNDACAO)
        overlay_mancha(mapa, nivel_mapa, sistema_funciona, f"Área alagada com {m(nivel_mapa)}")
        if ponto:
            folium.Marker(ponto[:2], tooltip=ponto[2][:80], icon=folium.Icon(color="red", icon="home")).add_to(mapa)
        st.caption(f"Azul: área que alaga com o Guaíba em {m(nivel_mapa)}, segundo o modelo")
        clique = st_folium(mapa, height=430, use_container_width=True, returned_objects=["last_clicked"], key="mapa_end")
        if clique and clique.get("last_clicked"):
            lat, lon = clique["last_clicked"]["lat"], clique["last_clicked"]["lng"]
            if not ponto or abs(lat - ponto[0]) > 1e-6 or abs(lon - ponto[1]) > 1e-6:
                st.session_state["ponto"] = (lat, lon, f"Ponto no mapa ({lat:.5f}, {lon:.5f})")
                st.session_state.pop("plano", None)
                st.rerun()

    if ponto and diag is None:
        st.error("Esse ponto está fora da área coberta (Porto Alegre).")
    elif diag:
        b = terr.bairro_em(diag.lat, diag.lon)
        nome_bairro = b["bairro"] if b is not None else None
        protegido = bool(b["protegido"]) if b is not None else False
        cota = diag.cota_corte
        if protegido and sistema_funciona and np.isfinite(cota):
            cota = max(cota, config.COTA_PROTECAO)

        cen = guaiba.cenarios(*faixa) if faixa else None
        chance = guaiba.chance_de_alagar(cota, cen) if cen is not None else None
        pico = max(faixa) if faixa else None
        prof = diag.profundidade(pico) if pico and pico >= cota else None

        sit = plano.Situacao(
            endereco=ponto[2], bairro=nome_bairro, protegido=protegido, sistema_funciona=sistema_funciona,
            cota_corte=cota, nivel_atual=nivel_atual, faixa_previsao=faixa, chance_alagar=chance,
            profundidade_pico=prof,
        )
        st.session_state["situacao"] = sit

        st.subheader(f"📍 {nome_bairro or 'Ponto escolhido'}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Cota de corte", "não alaga até 8 m" if not np.isfinite(cota) else m(cota),
                  help="Nível do Guaíba no Cais Mauá a partir do qual o modelo estima que este ponto alaga")
        if np.isfinite(cota):
            k2.metric("Folga até alagar", m(cota - nivel_atual), delta=None)
        k3.metric("Chance nos cenários", f"{chance:.0%}" if chance is not None else "—",
                  help="Fração dos cenários de pico (faixa da previsão) que passam da cota de corte")
        k4.metric("Risco", sit.risco.capitalize(), help=sit.nota_risco)

        if protegido:
            st.info(
                "Este bairro fica atrás do sistema de proteção contra cheias (Muro da Mauá e diques). "
                + ("Com o sistema funcionando, a água do rio só entra acima de ~6 m. Ative a simulação de falha "
                   "na barra lateral para ver o que aconteceria sem ele, como em 2024."
                   if sistema_funciona else
                   "Você está vendo o cenário com falha no sistema, como aconteceu em maio de 2024."),
                icon="🛡️",
            )

        # curva de probabilidade x nível
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=diag.niveis, y=diag.probabilidades, mode="lines", name="Modelo (sem diques)",
                                 line=dict(color="#2171b5", width=3)))
        if faixa:
            fig.add_vrect(x0=faixa[0], x1=faixa[1], fillcolor="#fdae6b", opacity=0.3, line_width=0,
                          annotation_text="previsão", annotation_position="top left")
        for x, rot, cor in [(nivel_atual, "agora", "#08519c"), (config.COTA_INUNDACAO, "inundação", "#888"),
                            (config.PICO_2024, "2024", "#cb181d")]:
            fig.add_vline(x=x, line_dash="dot", line_color=cor, annotation_text=rot)
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), yaxis_tickformat=".0%",
                          xaxis_title="Nível do Guaíba no Cais Mauá (m)", yaxis_title="Chance de alagar",
                          showlegend=False, yaxis_range=[0, 1.05])
        st.plotly_chart(fig, use_container_width=True)
        dist = f"{diag.distancia_agua:,.0f}".replace(",", ".")
        st.caption(
            f"Elevação do terreno (Copernicus): {diag.elevacao:.1f} m · ".replace(".", ",") + f"distância até rio/lago: {dist} m · "
            f"regra física pura (banheira) diria {m(diag.cota_fisica)}"
        )

        # plano de ação
        st.subheader("📋 Plano de ação para a sua família")
        with st.form("perfil"):
            c1, c2, c3, c4 = st.columns(4)
            perfil = plano.Perfil(
                idosos=c1.checkbox("Pessoas idosas"),
                criancas=c1.checkbox("Crianças"),
                bebes=c2.checkbox("Bebês"),
                pcd_mobilidade=c2.checkbox("Deficiência / mobilidade reduzida"),
                acamado_ou_equipamento=c3.checkbox("Acamado ou usa equipamento elétrico"),
                pets=c3.checkbox("Animais de estimação"),
                sem_carro=c4.checkbox("Não temos carro"),
                mora_terreo=c4.checkbox("Casa térrea / térreo"),
            )
            gerar = st.form_submit_button("Gerar meu plano", type="primary")
        if gerar:
            with st.spinner("Consultando as cartilhas e escrevendo o plano…"):
                st.session_state["plano"] = plano.gerar_plano(sit, perfil, busca)
        resp = st.session_state.get("plano")
        if resp:
            st.markdown(resp.texto)
            with st.expander(f"Fontes consultadas ({len(resp.fontes)}) · gerado em modo {resp.modo}"):
                for i, t in enumerate(resp.fontes, start=1):
                    st.markdown(f"**[{i}]** {t.citacao()}" + (f" — {t.url}" if t.url else ""))
    else:
        st.info("Digite um endereço ou clique no mapa para ver o risco do local.")

# ---------------------------------------------------------------- aba 2: simulação
with aba_simulacao:
    st.header("E se o Guaíba chegar a…")
    c1, c2 = st.columns([2, 1])
    nivel_sim = c1.slider("Nível do Guaíba no Cais Mauá (m)", 2.5, 6.0, config.PICO_2024, 0.05, format="%.2f m")
    filtro = c2.radio("Mostrar no mapa", ["Perigo físico", "Risco social"], horizontal=True,
                      help="Perigo físico: % da área do bairro que alaga. Risco social: idosos e crianças expostos (Censo 2022).")
    st.caption("Cenário do sistema de proteção: " + ("funcionando" if sistema_funciona else "**com falha (como em 2024)**")
               + " — altere na barra lateral.")

    df = estatisticas(nivel_sim, sistema_funciona)
    afetados = df[df["area_alagada_pct"] > 0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Bairros atingidos", len(afetados))
    k2.metric("Pessoas expostas", f"{df['pessoas_expostas'].sum():,}".replace(",", "."))
    k3.metric("Idosos expostos", f"{df['idosos_expostos'].sum():,}".replace(",", "."))
    k4.metric("Crianças expostas", f"{df['criancas_expostas'].sum():,}".replace(",", "."))

    gdf = terr.bairros[["id", "geometry"]].merge(df, on="id")
    if filtro == "Perigo físico":
        coluna, legenda, cores = "area_alagada_pct", "% da área do bairro alagada", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    else:
        coluna, legenda, cores = "vulneraveis_expostos", "idosos + crianças expostos", ["#fff7ec", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"]
    vmax = max(float(gdf[coluna].max()), 1.0)
    escala = cm.LinearColormap(cores, vmin=0, vmax=vmax)

    mapa = folium.Map(location=CENTRO_POA, zoom_start=11)
    folium.GeoJson(
        gdf[["geometry", "bairro", coluna, "area_alagada_pct", "profundidade_media_m", "pessoas_expostas",
             "idosos_expostos", "criancas_expostas"]].loc[:, lambda d: ~d.columns.duplicated()],
        style_function=lambda f: {
            "fillColor": escala(f["properties"][coluna]) if f["properties"][coluna] > 0 else "#ffffff",
            "fillOpacity": 0.7 if f["properties"][coluna] > 0 else 0.15,
            "color": "#555", "weight": 0.6,
        },
        tooltip=folium.GeoJsonTooltip(
            ["bairro", "area_alagada_pct", "profundidade_media_m", "pessoas_expostas", "idosos_expostos", "criancas_expostas"],
            ["Bairro", "% área alagada", "Lâmina média (m)", "Pessoas expostas", "Idosos", "Crianças"]),
    ).add_to(mapa)
    vmax_txt = f"{vmax:,.0f}".replace(",", ".")
    st.markdown(
        f"<div style='display:flex;align-items:center;gap:8px;font-size:0.85rem'>0"
        f"<div style='width:220px;height:12px;background:linear-gradient(90deg,{','.join(cores)})'></div>"
        f"{vmax_txt} · {legenda}</div>", unsafe_allow_html=True)
    if st.checkbox("Mostrar a mancha do modelo (pixels)", value=True):
        overlay_mancha(mapa, nivel_sim, sistema_funciona)
    if st.checkbox("Comparar com a mancha observada por satélite em 06/05/2024"):
        manchas = gpd.read_file(config.MANCHAS_GEOJSON)
        obs = manchas[manchas["tipo"] == "observada"]
        folium.GeoJson(obs, name="Observada 2024",
                       style_function=lambda _: {"color": "#cb181d", "weight": 1.5, "fillOpacity": 0}).add_to(mapa)
    st_folium(mapa, height=520, use_container_width=True, returned_objects=[], key="mapa_sim")

    st.subheader("Bairros mais afetados")
    ordem = "area_alagada_pct" if filtro == "Perigo físico" else "vulneraveis_expostos"
    tabela = afetados.sort_values(ordem, ascending=False)[
        ["bairro", "area_alagada_pct", "profundidade_media_m", "pessoas_expostas", "idosos_expostos",
         "criancas_expostas", "protegido", "abrigados_2024"]
    ].rename(columns={
        "bairro": "Bairro", "area_alagada_pct": "% área", "profundidade_media_m": "Lâmina média (m)",
        "pessoas_expostas": "Pessoas", "idosos_expostos": "Idosos", "criancas_expostas": "Crianças",
        "protegido": "Atrás de dique", "abrigados_2024": "Abrigados em 2024",
    })
    st.dataframe(tabela, hide_index=True, use_container_width=True)
    st.caption("Pessoas expostas = população do bairro (Censo 2022) × fração da área alagada. "
               "Supõe população espalhada por igual no bairro: é uma estimativa para comparar bairros, não uma contagem.")

# ---------------------------------------------------------------- aba 3: chat
with aba_chat:
    st.header("Pergunte sobre enchentes")
    st.caption("As respostas usam só as orientações da Defesa Civil e do Ministério da Saúde que estão na base do sistema.")
    if "chat" not in st.session_state:
        st.session_state["chat"] = []
    for msg in st.session_state["chat"]:
        with st.chat_message(msg["papel"]):
            st.markdown(msg["texto"])
    pergunta = st.chat_input("Ex.: O que levar na mochila de emergência?")
    if pergunta:
        st.session_state["chat"].append({"papel": "user", "texto": pergunta})
        with st.chat_message("user"):
            st.markdown(pergunta)
        with st.chat_message("assistant"):
            with st.spinner("Buscando nas cartilhas…"):
                r = plano.responder(pergunta, busca, st.session_state.get("situacao"))
            fontes = "\n".join(f"- [{i}] {t.citacao()}" for i, t in enumerate(r.fontes, start=1))
            texto = r.texto + (f"\n\n<sub>Fontes:\n{fontes}</sub>" if fontes else "")
            st.markdown(texto, unsafe_allow_html=True)
        st.session_state["chat"].append({"papel": "assistant", "texto": texto})

# ---------------------------------------------------------------- aba 4: sobre
with aba_sobre:
    st.header("Como a IA funciona aqui")
    st.markdown(
        """
**Camada 1: modelo de machine learning geoespacial (LightGBM).**
Para cada ponto da cidade (grade de ~30 m), o modelo recebe atributos do terreno calculados do relevo
Copernicus GLO-30 (elevação, declividade, posição no relevo, distância até rio/lago e a *cota física*:
o nível que liga o ponto ao rio pelo método da banheira) e o nível do Guaíba. Ele foi treinado para
reproduzir as manchas de inundação simuladas pela UFRGS em 11 níveis (2,94 m a 7,00 m). Com isso o
sistema calcula a **cota de corte** de qualquer endereço: o nível do rio a partir do qual o ponto alaga.

**Camada 2: LLM + RAG (Gemini + FAISS).**
As orientações da Defesa Civil e do Ministério da Saúde são divididas em trechos e indexadas por
embeddings. Para montar o plano, o sistema recupera os trechos que importam para o risco e o perfil
da família, e o Gemini escreve o plano usando só esses trechos, citando a fonte de cada item.
"""
    )
    met = meta["metricas"]
    st.subheader("Desempenho (validação cruzada por bairro)")
    st.caption("Em cada rodada, o modelo é testado em bairros que ele não viu no treino.")
    tab = pd.DataFrame({
        "Regra física (banheira)": [met["banheira"]["acuracia"], met["banheira"]["f1"], met["banheira"]["iou"]],
        "Modelo LightGBM": [met["modelo"]["acuracia"], met["modelo"]["f1"], met["modelo"]["iou"]],
    }, index=["Acurácia", "F1", "IoU (sobreposição das manchas)"])
    st.dataframe(tab.style.format("{:.3f}"), use_container_width=True)
    obs = met["observada_2024"]
    st.markdown(
        f"**Validação externa com a mancha real de 06/05/2024 (satélite):** IoU do modelo = "
        f"**{obs['iou_modelo']:.2f}**, contra {obs['iou_banheira']:.2f} da regra física."
    )
    imp = pd.Series(meta["importancia_ganho"]).sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#2171b5"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), title="Importância dos atributos (ganho)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fontes de dados")
    st.markdown(
        """
- **Manchas de inundação simuladas e observada (2024):** Possantti et al., *Banco de dados das cheias na Região Hidrográfica do Lago Guaíba em maio de 2024*, UFRGS, v1.4, Zenodo, CC-BY-4.0.
- **Relevo:** Copernicus DEM GLO-30 (ESA / DLR / Airbus), via AWS Open Data.
- **Bairros:** limites oficiais (LC 12.112/2016), ObservaPOA / Prefeitura de Porto Alegre.
- **População, idosos e crianças por bairro:** Censo 2022 (IBGE), tabelas do ObservaPOA.
- **Nível do Guaíba:** telemetria da ANA, estação Cais Mauá.
- **Orientações:** Defesa Civil Nacional, Defesa Civil RS, Prefeitura de Porto Alegre e Ministério da Saúde.
"""
    )
    st.subheader("Limitações")
    st.markdown(
        """
- O relevo Copernicus é um modelo de **superfície** (inclui prédios e árvores) com resolução de 30 m; o modelo compensa parte disso, mas não enxerga detalhes de uma única casa.
- As manchas de treino são simulações hidrostáticas **sem os diques**; o efeito do sistema de proteção é aplicado por bairro (aproximação), não pelo traçado exato.
- O sistema trata só a cheia do Guaíba. Alagamentos por chuva forte e drenagem urbana não estão no modelo.
- **É uma ferramenta de apoio. A palavra final é sempre da Defesa Civil (199).**
"""
    )
