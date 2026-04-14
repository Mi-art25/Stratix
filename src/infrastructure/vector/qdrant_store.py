import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from loguru import logger
from dotenv import load_dotenv
import uuid

load_dotenv()


class VectorStore:
    """Vector store using Qdrant Cloud (free 1GB tier)"""

    def __init__(self):
        url    = os.getenv("QDRANT_URL", "")
        api_key = os.getenv("QDRANT_API_KEY", "")

        if url and api_key:
            self.client = QdrantClient(url=url, api_key=api_key)
            logger.info(f"VectorStore connected to Qdrant Cloud: {url}")
        else:
            self.client = QdrantClient(":memory:")
            logger.warning("Qdrant URL/key not set — using in-memory store")

        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.vector_size = 384

    def create_collection(self, name: str):
        self.client.recreate_collection(
            collection_name=name,
            vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
        )
        logger.info(f"Collection created: {name}")

    def upsert(self, collection: str, texts: list[str], payloads: list[dict]):
        vectors = self.encoder.encode(texts).tolist()
        points  = [
            PointStruct(id=str(uuid.uuid4()), vector=vec, payload=pay)
            for vec, pay in zip(vectors, payloads)
        ]
        self.client.upsert(collection_name=collection, points=points)
        logger.info(f"Upserted {len(points)} vectors into {collection}")

    def search(self, collection: str, query: str, top_k: int = 5) -> list[dict]:
        vector = self.encoder.encode(query).tolist()
        results = self.client.search(
            collection_name=collection,
            query_vector=vector,
            limit=top_k,
        )
        return [{"score": r.score, "payload": r.payload} for r in results]

    def delete_collection(self, name: str):
        self.client.delete_collection(name)
        logger.info(f"Collection deleted: {name}")