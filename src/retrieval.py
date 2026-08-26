import boto3
import numpy as np
import json

from embeddings import load_model

from config import (
    AWS_REGION,
    S3_VECTOR_BUCKET,
    S3_VECTOR_INDEX,
    S3_BUCKET,
    CHUNKS_PREFIX
)


def get_vector_client():
    return boto3.client(
        "s3vectors",
        region_name=AWS_REGION
    )


def get_s3_client():
    return boto3.client(
        "s3",
        region_name=AWS_REGION
    )


def embed_query(query, model):
    """
    Convert the user's query into the same
    384-dimensional embedding space used
    during ingestion.
    """

    embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    return np.asarray(
        embedding,
        dtype=np.float32
    ).tolist()


def search_vectors(query_embedding, top_k=3):
    """
    Search the S3 Vector Index using
    cosine similarity.
    """

    client = get_vector_client()

    response = client.query_vectors(
        vectorBucketName=S3_VECTOR_BUCKET,
        indexName=S3_VECTOR_INDEX,
        queryVector={
            "float32": query_embedding
        },
        topK=top_k,
        returnMetadata=True,
        returnDistance=True
    )

    print(json.dumps(response, indent=2, default=str))

    return response["vectors"]


def get_chunk_from_s3(chunk_id):
    """
    Retrieve the original chunk text from S3.
    """

    s3 = get_s3_client()

    key = (
        f"{CHUNKS_PREFIX}"
        f"chunk-{chunk_id:03d}.txt"
    )

    response = s3.get_object(
        Bucket=S3_BUCKET,
        Key=key
    )

    return response["Body"].read().decode("utf-8")


def retrieve(query, top_k=3):

    print("\nCarregando embedding model...")

    model = load_model()

    print(
        f'Gerando embedding para: "{query}"'
    )

    query_embedding = embed_query(
        query,
        model
    )

    print("\nConsultando S3 Vectors...")

    results = search_vectors(
        query_embedding,
        top_k=top_k
    )

    retrieved_chunks = []

    for result in results:

        metadata = result.get(
            "metadata",
            {}
        )

        chunk_id = int(
            metadata["chunk_id"]
        )

        text = get_chunk_from_s3(
            chunk_id
        )

        retrieved_chunks.append({
            "chunk_id": chunk_id,
            "score": result.get("distance"),
            "source": metadata.get("source"),
            "text": text
        })

    return retrieved_chunks


if __name__ == "__main__":

    query = input(
        "\nDigite sua pergunta: "
    )

    results = retrieve(
        query,
        top_k=3
    )

    print("\n" + "=" * 60)
    print("RESULTADOS DO RETRIEVAL")
    print("=" * 60)

    for position, result in enumerate(
        results,
        start=1
    ):

        print(
            f"\n### Resultado {position}"
        )

        print(
            f"Chunk: {result['chunk_id']}"
        )

        print(
            f"Distance: {result['score']}"
        )

        print(
            f"Fonte: {result['source']}"
        )

        print("\nTexto:")

        print(
            result["text"]
        )

        print("-" * 60)
