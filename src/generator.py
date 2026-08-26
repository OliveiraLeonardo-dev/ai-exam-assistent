"""Construcao de prompts para geracao de questoes com contexto RAG."""


def build_question_prompt(query: str, context: list[dict]) -> str:
    """Monta o prompt para gerar uma questao CEBRASPE a partir do contexto.

    Args:
        query: Tema ou instrucao usada na recuperacao dos chunks.
        context: Chunks retornados pelo retrieval. Cada item pode conter
            ``chunk_id``, ``source``, ``score`` e ``text``.

    Returns:
        O prompt final, pronto para ser enviado futuramente a um LLM.
    """
    formatted_chunks = []

    for position, chunk in enumerate(context, start=1):
        chunk_id = chunk.get("chunk_id", "nao_informado")
        source = chunk.get("source", "nao_informada")
        text = chunk.get("text", "")

        formatted_chunks.append(
            f"[CHUNK {position}]\n"
            f"chunk_id: {chunk_id}\n"
            f"source: {source}\n"
            f"texto:\n{text}"
        )

    context_block = "\n\n".join(formatted_chunks) or "Nenhum chunk foi recuperado."

    return f"""Voce e um elaborador de itens no estilo CEBRASPE.

TEMA/CONSULTA: {query}

TAREFA
Crie uma unica questao nova de julgamento Certo/Errado sobre o tema acima.

REGRAS OBRIGATORIAS
1. Use exclusivamente os chunks recuperados abaixo como base factual. Nao acrescente fatos, exemplos, regras ou interpretacoes que nao possam ser sustentados por eles.
2. Elabore uma questao inedita. Nao copie nem apenas parafraseie uma questao existente no contexto.
3. Mantenha o formato CEBRASPE: apresente uma afirmacao para julgamento como Certo ou Errado.
4. Informe o gabarito como exatamente "Certo" ou "Errado".
5. Forneca uma explicacao objetiva, fundamentada somente nos chunks.
6. Informe os identificadores dos chunks efetivamente utilizados na resposta. Use apenas os valores de chunk_id apresentados no contexto.
7. Se os chunks nao forem suficientes para produzir uma questao factual segura, responda que o contexto e insuficiente e nao invente conteudo.

FORMATO OBRIGATORIO DA RESPOSTA
Questao: <afirmacao inedita para julgamento Certo/Errado>
Gabarito: <Certo ou Errado>
Explicacao: <explicacao objetiva>
Chunks utilizados: <lista de chunk_id>

CHUNKS RECUPERADOS
{context_block}
"""


if __name__ == "__main__":
    fake_context = [
        {
            "chunk_id": 12,
            "source": "prova_referencia.pdf",
            "score": 0.91,
            "text": (
                "A analise descritiva organiza e resume dados por meio de "
                "medidas, tabelas e graficos."
            ),
        },
        {
            "chunk_id": 13,
            "source": "prova_referencia.pdf",
            "score": 0.87,
            "text": (
                "A media aritmetica e uma medida de tendencia central e pode "
                "ser influenciada por valores extremos."
            ),
        },
    ]

    prompt = build_question_prompt(
        query="medidas descritivas em estatistica",
        context=fake_context,
    )

    print(prompt)
