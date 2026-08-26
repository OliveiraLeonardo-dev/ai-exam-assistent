import boto3
import numpy as np

from config import (
    AWS_REGION,
    S3_VECTOR_BUCKET,
    S3_VECTOR_INDEX
)

MAX_VECTORS_PER_REQUEST = 500


def get_vector_client():
    return boto3.client(
        "s3vectors",
        region_name=AWS_REGION
    )


def upload_vectors(
    chunks,
    embeddings,
    source="ciencia_de_dados.pdf"
):
    """
    Upload embeddings and lightweight metadata
    to S3 Vectors.
    """

    client = get_vector_client()

    vectors = []

    for index, embedding in enumerate(embeddings):

        vectors.append({
            "key": f"chunk-{index:03d}",

            "data": {
                "float32": np.asarray(
                    embedding,
                    dtype=np.float32
                ).tolist()
            },

            "metadata": {
                "source": source,
                "chunk_id": index
            }
        })

    print(
        f"Enviando {len(vectors)} vetores para S3 Vectors..."
    )

    for start in range(0, len(vectors), MAX_VECTORS_PER_REQUEST):
        batch = vectors[start:start + MAX_VECTORS_PER_REQUEST]

        client.put_vectors(
            vectorBucketName=S3_VECTOR_BUCKET,
            indexName=S3_VECTOR_INDEX,
            vectors=batch
        )

    print(
        f"{len(vectors)} vetores enviados com sucesso!"
    )
