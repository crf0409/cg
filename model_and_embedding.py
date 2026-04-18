# model_and_embedding.py
from typing import List
import requests
from langchain.embeddings.base import Embeddings

# 你可以按需改名；会体现在 faiss 索引目录名里
EMBEDDING_NAME = "qwen3-embedding-8b-vllm"

class VLLMOpenAIEmbeddings(Embeddings):
    def __init__(
        self,
        base_url: str = "http://192.168.1.157:8011",
        model: str = "Qwen/Qwen3-Embedding-8B",
        api_key: str = "EMPTY",         # vLLM 一般随便填
        timeout: int = 120,
        batch_size: int = 64,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.batch_size = batch_size

    def _embed(self, texts: List[str]) -> List[List[float]]:
        url = f"{self.base_url}/v1/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {"model": self.model, "input": texts}
        r = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        return [item["embedding"] for item in data["data"]]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._embed(texts[i:i + self.batch_size]))
        return out

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text])[0]

def get_embedding_function() -> Embeddings:
    return VLLMOpenAIEmbeddings(
        base_url="http://192.168.1.157:8011",
        model="Qwen/Qwen3-Embedding-8B",
        api_key="EMPTY",
        timeout=120,
        batch_size=64,
    )
