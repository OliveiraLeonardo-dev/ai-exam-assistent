import boto3

from config import (
    AWS_REGION,
    S3_BUCKET,
    CHUNKS_PREFIX
)


def save_chunks(chunks):
    """
    Save each chunk as an individual text object in S3.
    """

    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION
    )

    for index, chunk in enumerate(chunks):

        key = (
            f"{CHUNKS_PREFIX}"
            f"chunk-{index:03d}.txt"
        )

        s3.put_object(
            Bucket=S3_BUCKET,
            Key=key,
            Body=chunk.encode("utf-8"),
            ContentType="text/plain"
        )

    print(
        f"{len(chunks)} chunks salvos no S3."
    )