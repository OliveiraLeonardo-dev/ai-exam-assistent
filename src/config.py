import os
from dotenv import load_dotenv

load_dotenv()

AWS_REGION = os.getenv(
    "AWS_REGION",
    "sa-east-1"
)

S3_BUCKET = os.getenv(
    "S3_BUCKET",
    "exam-ai-knowledge-base"
)

S3_VECTOR_BUCKET = os.getenv(
    "S3_VECTOR_BUCKET",
    "exam-ai-vectors"
)

S3_VECTOR_INDEX = os.getenv(
    "S3_VECTOR_INDEX",
    "petrobras-ciencia-dados"
)

PDF_KEY = os.getenv(
    "PDF_KEY",
    "exams/petrobras/ciencia_de_dados.pdf"
)

CHUNKS_PREFIX = "chunks/"