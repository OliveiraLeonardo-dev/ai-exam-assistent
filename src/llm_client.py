"""Cliente simples para geracao de texto com a API da Groq."""

import os

from dotenv import load_dotenv
from groq import Groq


load_dotenv()


def generate(prompt: str) -> str:
    """Envia um prompt ao modelo configurado e retorna apenas o texto gerado."""
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    completion = client.chat.completions.create(
        model=os.getenv("LLM_MODEL"),
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return completion.choices[0].message.content or ""
