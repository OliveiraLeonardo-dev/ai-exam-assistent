import boto3
import pymupdf
import tiktoken

from sentence_transformers import SentenceTransformer

from config import (
    AWS_REGION,
    S3_BUCKET,
    PDF_KEY
)


def download_pdf_from_s3():
    """Download the PDF from S3 and return its bytes."""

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
    """Extract text from each PDF page."""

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
    """Split text into token-based chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap deve ser maior ou igual a zero e menor que chunk_size."
        )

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


def generate_embeddings(chunks):
    """Generate normalized embeddings for all chunks."""

    print("\nCarregando embedding model...")

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Gerando embeddings...")

    embeddings = model.encode(
        chunks,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings


if __name__ == "__main__":

    print("=" * 60)
    print("EXAM AI - INGESTION PIPELINE")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Download PDF
    # ---------------------------------------------------------

    print("\n[1/4] Baixando PDF do S3...")

    pdf_bytes = download_pdf_from_s3()

    print(
        f"PDF baixado: {len(pdf_bytes):,} bytes"
    )

    # ---------------------------------------------------------
    # 2. Extract text
    # ---------------------------------------------------------

    print("\n[2/4] Extraindo texto...")

    pages = extract_text(
        pdf_bytes
    )

    print(
        f"Páginas processadas: {len(pages)}"
    )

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

    print("\n[3/4] Criando chunks...")

    chunks = chunk_text(
        full_text,
        chunk_size=500,
        overlap=100
    )

    print(
        f"Chunks criados: {len(chunks)}"
    )

    # ---------------------------------------------------------
    # 4. Embeddings
    # ---------------------------------------------------------

    print("\n[4/4] Gerando embeddings...")

    embeddings = generate_embeddings(
        chunks
    )

    print("\n" + "=" * 60)
    print("EMBEDDINGS GERADOS")
    print("=" * 60)

    print(
        f"Quantidade: {len(embeddings)}"
    )

    print(
        f"Dimensão: {embeddings.shape[1]}"
    )

    print(
        f"Formato: {embeddings.dtype}"
    )

    print("\nPrimeiro embedding:")

    print(
        embeddings[0]
    )

    print("\n" + "=" * 60)
    print("PIPELINE CONCLUÍDO")
    print("=" * 60)
