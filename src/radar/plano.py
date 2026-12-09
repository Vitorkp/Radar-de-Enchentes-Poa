"""Plano de ação personalizado e perguntas livres (LLM + RAG).

Com a chave do Gemini, o texto é escrito pelo modelo de linguagem usando só os
trechos recuperados da base da Defesa Civil. Sem a chave, o plano é montado por
regras a partir dos mesmos trechos, para a demonstração não depender de internet.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config, llm
from .rag import Buscador, Trecho


def m(valor: float) -> str:
    """Formata metros no padrão brasileiro: 4,70 m."""
    return f"{valor:.2f} m".replace(".", ",")

INSTRUCAO_SISTEMA = """Você é o assistente do Radar de Enchentes POA, um serviço de orientação à população de Porto Alegre sobre enchentes.
Regras:
- Escreva em português do Brasil, com frases curtas e linguagem simples, para qualquer pessoa entender em uma situação de estresse.
- Use SOMENTE as informações dos trechos numerados fornecidos e os dados do endereço. Se algo não estiver nos trechos, diga que não sabe e indique a Defesa Civil (199).
- Cite a fonte de cada orientação no formato [n], usando o número do trecho.
- Nunca invente telefones, endereços de abrigos, horários ou números de nível do rio.
- O risco calculado é uma estimativa de um modelo; deixe claro que a palavra final é da Defesa Civil.
- Em caso de perigo imediato, a primeira orientação é sempre ligar 193 (Bombeiros) ou 199 (Defesa Civil)."""


@dataclass
class Perfil:
    idosos: bool = False
    criancas: bool = False
    bebes: bool = False
    pcd_mobilidade: bool = False
    acamado_ou_equipamento: bool = False
    pets: bool = False
    sem_carro: bool = False
    mora_terreo: bool = False

    def descricao(self) -> str:
        itens = {
            "idosos": "há pessoas idosas na casa",
            "criancas": "há crianças",
            "bebes": "há bebês",
            "pcd_mobilidade": "há pessoa com deficiência ou mobilidade reduzida",
            "acamado_ou_equipamento": "há pessoa acamada ou que depende de equipamento elétrico",
            "pets": "há animais de estimação",
            "sem_carro": "a família não tem carro",
            "mora_terreo": "mora em casa térrea ou no térreo",
        }
        partes = [txt for k, txt in itens.items() if getattr(self, k)]
        return "; ".join(partes) if partes else "nenhuma condição especial informada"


@dataclass
class Situacao:
    endereco: str
    bairro: str | None
    protegido: bool
    sistema_funciona: bool
    cota_corte: float               # já considerando o sistema de proteção
    nivel_atual: float | None
    faixa_previsao: tuple[float, float] | None
    chance_alagar: float | None     # fração dos cenários que passam da cota
    profundidade_pico: float | None

    @property
    def risco(self) -> str:
        """alto, moderado, baixo ou muito baixo."""
        if self.cota_corte == float("inf"):
            return "muito baixo"
        if self.nivel_atual is not None and self.nivel_atual >= self.cota_corte:
            return "alto"
        if self.chance_alagar is not None:
            if self.chance_alagar >= 0.5:
                return "alto"
            if self.chance_alagar >= 0.1:
                return "moderado"
        folga = self.cota_corte - (self.nivel_atual if self.nivel_atual is not None else config.COTA_ALERTA)
        if folga < 0.5 or self.cota_corte <= config.COTA_INUNDACAO:
            return "moderado"
        return "baixo"

    @property
    def nota_risco(self) -> str:
        """Explicação curta da classificação."""
        if self.risco == "muito baixo":
            return "o modelo não vê inundação pelo Guaíba neste ponto, mesmo com o rio a 8 m"
        if self.nivel_atual is not None and self.nivel_atual >= self.cota_corte:
            return "o nível atual do rio já passou da cota de corte do endereço"
        if self.chance_alagar is not None and self.chance_alagar >= 0.1:
            return f"{self.chance_alagar:.0%} dos cenários da previsão passam da cota do endereço"
        if self.cota_corte <= config.COTA_INUNDACAO:
            return "o local alaga já em cheias comuns do Guaíba (abaixo da cota de inundação de 3,00 m)"
        if self.cota_corte <= config.PICO_2024:
            return "longe de alagar agora, mas o local alagaria numa cheia como a de 2024"
        return "o local só alagaria numa cheia maior que a de 2024"

    def resumo(self) -> str:
        cota = "não alaga até 8 m" if self.cota_corte == float("inf") else m(self.cota_corte)
        linhas = [
            f"Endereço: {self.endereco}",
            f"Bairro: {self.bairro or 'não identificado'}",
            f"Cota de corte estimada (nível do Guaíba no Cais Mauá a partir do qual a rua alaga): {cota}",
            f"Área atrás do sistema de proteção contra cheias: {'sim' if self.protegido else 'não'}"
            + (f" (cenário considerado: sistema {'funcionando' if self.sistema_funciona else 'com falha'})" if self.protegido else ""),
        ]
        if self.nivel_atual is not None:
            linhas.append(f"Nível atual do Guaíba: {m(self.nivel_atual)} (alerta 2,50 m; inundação 3,00 m)")
        if self.faixa_previsao:
            a, b = self.faixa_previsao
            linhas.append(f"Previsão de pico informada: entre {m(a)} e {m(b)}")
        if self.chance_alagar is not None:
            linhas.append(f"Cenários de previsão que passam da cota do endereço: {self.chance_alagar:.0%}")
        if self.profundidade_pico:
            linhas.append(f"Lâmina d'água estimada no pico previsto: cerca de {self.profundidade_pico:.1f} m (estimativa grosseira)")
        linhas.append(f"Classificação de risco do sistema: {self.risco} ({self.nota_risco})")
        return "\n".join(linhas)


@dataclass
class Resposta:
    texto: str
    fontes: list[Trecho] = field(default_factory=list)
    modo: str = "offline"


def _contexto(trechos: list[Trecho]) -> str:
    return "\n\n".join(f"[{i}] {t.titulo} — {t.secao}\n{t.texto}" for i, t in enumerate(trechos, start=1))


def _consultas(sit: Situacao, perfil: Perfil) -> list[str]:
    qs = ["kit de emergência cadastro alerta SMS 40199", "contatos telefones de emergência Defesa Civil"]
    if sit.risco.startswith(("alto", "moderado")):
        qs += ["quando sair de casa evacuação desligar energia", "não atravessar rua alagada correnteza"]
    else:
        qs += ["como se preparar proteger a casa plano da família"]
    if perfil.idosos or perfil.acamado_ou_equipamento:
        qs.append("pessoas idosas acamadas equipamento elétrico saída antecipada")
    if perfil.criancas or perfil.bebes:
        qs.append("crianças bebês escola documentos")
    if perfil.pcd_mobilidade:
        qs.append("pessoas com deficiência mobilidade reduzida")
    if perfil.pets:
        qs.append("animais de estimação abrigo")
    qs.append("leptospirose água para beber depois da enchente")
    return qs


def _recuperar(buscador: Buscador, consultas: list[str], por_consulta: int = 3) -> list[Trecho]:
    vistos, saida = set(), []
    for q in consultas:
        for t, _ in buscador.buscar(q, k=por_consulta):
            chave = (t.titulo, t.secao)
            if chave not in vistos:
                vistos.add(chave)
                saida.append(t)
    return saida[:12]


def gerar_plano(sit: Situacao, perfil: Perfil, buscador: Buscador) -> Resposta:
    trechos = _recuperar(buscador, _consultas(sit, perfil))

    if llm.disponivel():
        prompt = (
            f"DADOS DO ENDEREÇO\n{sit.resumo()}\n\n"
            f"PERFIL DA FAMÍLIA\n{perfil.descricao()}\n\n"
            f"TRECHOS DA BASE DA DEFESA CIVIL\n{_contexto(trechos)}\n\n"
            "Escreva um plano de ação para esta família, em Markdown, com estas seções:\n"
            "1. **Seu risco em uma frase** (explique a cota de corte em linguagem simples, comparando com o nível atual e com 2024 quando fizer sentido)\n"
            "2. **O que fazer agora** (no máximo 5 itens, do mais urgente para o menos)\n"
            "3. **Se a água começar a subir** (no máximo 5 itens)\n"
            "4. **Cuidados com a sua família** (só o que se aplica ao perfil)\n"
            "5. **Contatos**\n"
            "Cite os trechos com [n]."
        )
        try:
            return Resposta(llm.gerar(prompt, INSTRUCAO_SISTEMA), trechos, "gemini")
        except Exception as erro:
            print(f"[plano] Gemini falhou, usando plano offline: {erro}")

    return Resposta(_plano_offline(sit, perfil, trechos), trechos, "offline")


def _plano_offline(sit: Situacao, perfil: Perfil, trechos: list[Trecho]) -> str:
    """Plano montado por regras, citando os trechos recuperados."""
    def ref(*palavras) -> str:
        for i, t in enumerate(trechos, start=1):
            alvo = t.secao.lower()
            if any(p in alvo for p in palavras):
                return f" [{i}]"
        return ""

    cota = sit.cota_corte
    if cota == float("inf"):
        frase = "Pelo modelo, este ponto não alaga mesmo com o Guaíba a 8 m. O risco de inundação pelo rio é muito baixo, mas alagamentos por chuva forte ainda podem acontecer."
    else:
        frase = f"Pelo modelo, a água do Guaíba chega a este endereço quando o rio passa de **{m(cota)}** no Cais Mauá."
        if sit.nivel_atual is not None:
            folga = cota - sit.nivel_atual
            frase += (f" Hoje o rio está em {m(sit.nivel_atual)}, " +
                      (f"ou seja, faltam cerca de {m(folga)}." if folga > 0 else "**acima da cota do endereço**."))
        if cota <= config.PICO_2024:
            frase += f" Na cheia de maio de 2024 o rio chegou a {m(config.PICO_2024)}, acima dessa cota."
    if sit.protegido and sit.sistema_funciona and cota != float("inf"):
        frase += " O endereço fica atrás do sistema de proteção contra cheias; a estimativa considera o sistema funcionando, o que não aconteceu em 2024."

    agora = []
    if sit.risco.startswith("alto"):
        agora += [
            "Se a Defesa Civil pedir para sair, saia imediatamente. Não espere a água entrar em casa." + ref("sair de casa"),
            "Desligue o disjuntor geral e feche os registros de gás e de água antes de sair." + ref("fechar a porta"),
        ]
    agora += [
        "Cadastre o CEP no SMS 40199 para receber os alertas da Defesa Civil." + ref("alertas"),
        "Deixe pronta a mochila de emergência com documentos, remédios, água, lanterna e carregador." + ref("kit"),
        "Combine com a família para onde ir e onde se encontrar." + ref("plano com a família"),
    ]
    if not sit.risco.startswith("alto"):
        agora.append("Suba móveis, eletrodomésticos e documentos para locais altos se o rio passar da cota de alerta." + ref("proteja a casa"))

    subir = [
        "Não atravesse ruas alagadas, nem a pé nem de carro." + ref("não atravesse"),
        "Não toque em fios ou aparelhos elétricos molhados." + ref("choque"),
        "Se ficar ilhado, vá para o ponto mais alto e ligue 193 ou 199." + ref("ilhado"),
    ]

    familia = []
    if perfil.idosos or perfil.acamado_ou_equipamento:
        familia.append("Pessoas idosas ou acamadas devem sair primeiro, ainda no estágio de alerta. Leve remédios e receitas." + ref("idosos"))
    if perfil.acamado_ou_equipamento:
        familia.append("Quem depende de equipamento elétrico precisa de um local com energia garantida, combinado antes." + ref("idosos"))
    if perfil.criancas or perfil.bebes:
        familia.append("Leve documentos e carteira de vacinação das crianças; combine com a escola quem busca." + ref("crianças"))
    if perfil.bebes:
        familia.append("Separe fraldas, leite e mamadeira para vários dias." + ref("crianças"))
    if perfil.pcd_mobilidade:
        familia.append("Planeje o caminho de saída e quem vai ajudar; leve cadeira de rodas ou muletas." + ref("deficiência"))
    if perfil.pets:
        familia.append("Leve os animais junto, com coleira e identificação. Nunca deixe animais presos." + ref("animais"))
    if perfil.sem_carro:
        familia.append("Sem carro, saia mais cedo: o transporte fica difícil quando as ruas começam a alagar. Peça apoio à Defesa Civil (199).")
    if perfil.mora_terreo:
        familia.append("No térreo, a água entra primeiro: deixe combinado um lugar alto (casa de parentes ou vizinhos em andar superior).")
    if not familia:
        familia.append("Ajude vizinhos idosos ou com dificuldade de locomoção a se preparar." + ref("plano com a família"))

    def lista(itens):
        return "\n".join(f"- {i}" for i in itens)

    return (
        f"### Seu risco em uma frase\n{frase}\n\n"
        f"**Classificação:** {sit.risco}, {sit.nota_risco}. *Estimativa de um modelo: a palavra final é sempre da Defesa Civil.*\n\n"
        f"### O que fazer agora\n{lista(agora)}\n\n"
        f"### Se a água começar a subir\n{lista(subir)}\n\n"
        f"### Cuidados com a sua família\n{lista(familia)}\n\n"
        f"### Contatos\n- Defesa Civil: **199** · Bombeiros: **193** · SAMU: **192** · Prefeitura: **156**{ref('telefones')}"
    )


def responder(pergunta: str, buscador: Buscador, situacao: Situacao | None = None) -> Resposta:
    trechos = [t for t, _ in buscador.buscar(pergunta, k=5)]
    if not trechos:
        return Resposta("Não encontrei essa informação na base da Defesa Civil. Em caso de dúvida ligue 199.", [], "offline")

    if llm.disponivel():
        prompt = (
            (f"DADOS DO ENDEREÇO DO USUÁRIO\n{situacao.resumo()}\n\n" if situacao else "")
            + f"TRECHOS DA BASE DA DEFESA CIVIL\n{_contexto(trechos)}\n\n"
            f"PERGUNTA\n{pergunta}\n\nResponda em até 150 palavras, citando os trechos com [n]."
        )
        try:
            return Resposta(llm.gerar(prompt, INSTRUCAO_SISTEMA), trechos, "gemini")
        except Exception as erro:
            print(f"[plano] Gemini falhou: {erro}")

    texto = "Sem o modelo de linguagem ativo, mostro os trechos mais relevantes da base:\n\n" + "\n\n".join(
        f"**[{i}] {t.secao}** — {t.texto}" for i, t in enumerate(trechos[:3], start=1)
    )
    return Resposta(texto, trechos[:3], "offline")
