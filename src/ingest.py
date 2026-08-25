import boto3
import pymupdf
import tiktoken

from config import (
    AWS_REGION,
    S3_BUCKET,
    PDF_KEY
)


def download_pdf_from_s3():
    """
    Baixa o PDF armazenado no S3 e retorna seus bytes.
    """

    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION
    )

    response = s3.get_object(
        Bucket=S3_BUCKET,
        Key=PDF_KEY
    )

    return response["Body"].read()


def extract_text(pdf_bytes):
    """
    Extrai o texto de cada página do PDF.
    """

    document = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text()

        pages.append({
            "page": page_number + 1,
            "text": text
        })

    document.close()

    return pages


def chunk_text(text, chunk_size=500, overlap=100):
    """
    Divide o texto em chunks baseados em tokens.

    chunk_size:
        Número máximo de tokens por chunk.

    overlap:
        Número de tokens repetidos entre chunks consecutivos.
    """

    tokenizer = tiktoken.get_encoding(
        "cl100k_base"
    )

    tokens = tokenizer.encode(text)

    chunks = []

    start = 0

    while start < len(tokens):

        end = start + chunk_size

        chunk_tokens = tokens[start:end]

        chunk = tokenizer.decode(
            chunk_tokens
        )

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    print("=" * 60)
    print("EXAM AI - INGESTION PIPELINE")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Download
    # ---------------------------------------------------------

    print("\n[1/3] Baixando PDF do S3...")

    pdf_bytes = download_pdf_from_s3()

    print(
        f"PDF baixado: {len(pdf_bytes):,} bytes"
    )

    # ---------------------------------------------------------
    # 2. Text extraction
    # ---------------------------------------------------------

    print("\n[2/3] Extraindo texto...")

    pages = extract_text(
        pdf_bytes
    )

    print(
        f"Páginas processadas: {len(pages)}"
    )

    # Junta todas as páginas em um único texto
    full_text = "\n".join(
        page["text"]
        for page in pages
    )

    print(
        f"Caracteres extraídos: "
        f"{len(full_text):,}"
    )

    # ---------------------------------------------------------
    # 3. Chunking
    # ---------------------------------------------------------

    print("\n[3/3] Criando chunks...")

    chunks = chunk_text(
        full_text,
        chunk_size=500,
        overlap=100
    )

    print(
        f"Chunks criados: {len(chunks)}"
    )

    # ---------------------------------------------------------
    # Preview
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("PRIMEIRO CHUNK")
    print("=" * 60)

    print(chunks[0])

    print("\n" + "=" * 60)
    print("PIPELINE CONCLUÍDO")
    print("=" * 60)

    print(
        f"\nPáginas : {len(pages)}"
    )

    print(
        f"Caracteres : {len(full_text):,}"
    )

    print(
        f"Chunks : {len(chunks)}"
    )

    print(
        f"Chunk size : 500 tokens"
    )

    print(
        f"Overlap : 100 tokens"
    )