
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
1. **Modo "Agora" (Monitoramento):** Consulta o nível atual e os cenários de previsão oficial do Guaíba, calcula a **cota de corte** do endereço digitado (a partir de qual nível do rio a rua alaga) e estima a proporção de cenários de previsão que ultrapassam esse limite.
2. **Modo "Simulação" e Mapa de Vulnerabilidade:** Permite simular cenários (2,5 m a 6,0 m) com ou sem falha no sistema de proteção contra cheias, exibindo um mapa por bairros com dois filtros: **Perigo Físico** (profundidade estimada) e **Risco Social** (população, idosos e crianças expostos segundo o Censo IBGE).
3. **Plano de Ação Personalizado:** Gera um guia objetivo de preparação, evacuação e contatos oficiais adaptado ao perfil da família (idosos, crianças, pets, mobilidade reduzida).

### 3. Por que Inteligência Artificial faz sentido aqui?
* **Camada 1 — Machine Learning Geoespacial (LightGBM):** Uma regra determinística simples (*"nível do rio > altitude do terreno"*) falha em ambientes urbanos complexos devido a barreiras, micro-relevo, drenagem e proximidade de canais. O modelo de ML aprende a corrigir essa estimativa física cruzando elevação, declividade, distância hidrográfica, uso do solo e a mancha real de inundação de 2024.
* **Camada 2 — LLM + RAG (Gemini API + FAISS):** Em momentos de crise, o cidadão precisa de instruções claras e confiáveis, não de tabelas técnicas. O modelo de linguagem traduz o risco numérico do endereço em linguagem acessível, enquanto a arquitetura **RAG (Retrieval-Augmented Generation)** restringe as respostas às cartilhas oficiais da Defesa Civil, garantindo precisão e citando as fontes.

---
