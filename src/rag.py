"""Orquestracao do fluxo RAG para gerar questoes sinteticas."""

from generator import build_question_prompt
from llm_client import generate
from retrieval import retrieve


def main() -> None:
    query = input("\nDigite um tema (ex.: Random Forest): ").strip()

    if not query:
        print("Informe um tema para gerar a questao.")
        return

    context = retrieve(query, top_k=3)
    prompt = build_question_prompt(query, context)
    response = generate(prompt)

    print("\n" + "=" * 60)
    print("QUESTAO SINTETICA")
    print("=" * 60)
    print(response)


if __name__ == "__main__":
    main()
