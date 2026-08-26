from ingest import (
    download_pdf_from_s3,
    extract_text,
    chunk_text
)

from embeddings import (
    load_model,
    generate_embeddings
)

from chunk_store import save_chunks

from vector_store import (
    upload_vectors
)


def main():

    print("=" * 60)
    print("EXAM AI - RAG INGESTION PIPELINE")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Download
    # ---------------------------------------------------------

    print("\n[1/4] Baixando documento...")

    pdf_bytes = download_pdf_from_s3()

    print(
        f"PDF: {len(pdf_bytes):,} bytes"
    )

    # ---------------------------------------------------------
    # 2. Extract + chunk
    # ---------------------------------------------------------

    print("\n[2/4] Extraindo e dividindo documento...")

    pages = extract_text(pdf_bytes)

    full_text = "\n".join(
        page["text"]
        for page in pages
    )

    chunks = chunk_text(
        full_text,
        chunk_size=500,
        overlap=100
    )

    if not chunks:
        raise ValueError(
            "O documento não contém texto extraível; nenhum chunk foi gerado."
        )

    print("\nSalvando chunks no S3...")

    save_chunks(chunks)

    print(
        f"Páginas: {len(pages)}"
    )

    print(
        f"Chunks: {len(chunks)}"
    )

    # ---------------------------------------------------------
    # 3. Embeddings
    # ---------------------------------------------------------

    print("\n[3/4] Gerando embeddings...")

    model = load_model()

    embeddings = generate_embeddings(
        chunks,
        model
    )

    print(
        f"Embeddings: {len(embeddings)}"
    )

    print(
        f"Dimensão: {embeddings.shape[1]}"
    )

    # ---------------------------------------------------------
    # 4. Vector store
    # ---------------------------------------------------------

    print("\n[4/4] Salvando no S3 Vectors...")

    upload_vectors(
        chunks,
        embeddings
    )

    print("\n" + "=" * 60)
    print("INGESTION CONCLUÍDA")
    print("=" * 60)


if __name__ == "__main__":
    main()
