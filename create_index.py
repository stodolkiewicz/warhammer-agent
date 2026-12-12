import os

from dotenv import load_dotenv
from pinecone import (
    Pinecone,
    ServerlessSpec,
)

load_dotenv()

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
pc.create_index(
    name="warhammer-rules",
    vector_type="dense",
    dimension=1536,
    metric="cosine",
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1",
    ),
)