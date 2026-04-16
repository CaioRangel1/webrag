"""
Módulo de chunking e indexação vetorial com ChromaDB.
Usa sentence-transformers para gerar embeddings locais (sem custo de API).
"""

import hashlib
from typing import Sequence

import chromadb
from chromadb.config import Settings
from rich.console import Console
from sentence_transformers import SentenceTransformer

console = Console()

# Modelo leve e eficiente para português e inglês
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "rag_pages"
DB_PATH = "./chroma_db"

CHUNK_SIZE = 500       # caracteres por chunk
CHUNK_OVERLAP = 100    # sobreposição entre chunks


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Divide texto em chunks com sobreposição."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def _doc_id(url: str, chunk_index: int) -> str:
    """Gera ID determinístico para um chunk."""
    raw = f"{url}#{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()


class VectorStore:
    """Wrapper sobre ChromaDB para indexar e buscar chunks de páginas."""

    def __init__(self, db_path: str = DB_PATH, collection: str = COLLECTION_NAME):
        self._client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )
        console.print(f"[dim]Carregando modelo de embeddings ({EMBED_MODEL})...[/dim]")
        self._model = SentenceTransformer(EMBED_MODEL)
        console.print("[dim]Modelo carregado.[/dim]")

    # ------------------------------------------------------------------
    # Indexação
    # ------------------------------------------------------------------

    def add_pages(self, pages: list[dict]) -> int:
        """
        Recebe lista de {"url": ..., "text": ...} e indexa no ChromaDB.
        Retorna o número de chunks adicionados.
        """
        ids, embeddings, documents, metadatas = [], [], [], []

        for page in pages:
            url = page["url"]
            chunks = _chunk_text(page["text"])

            for i, chunk in enumerate(chunks):
                doc_id = _doc_id(url, i)
                # Pula se já existir
                if self._collection.get(ids=[doc_id])["ids"]:
                    continue
                ids.append(doc_id)
                documents.append(chunk)
                metadatas.append({"url": url, "chunk": i})

        if not ids:
            console.print("[yellow]Nenhum chunk novo para indexar.[/yellow]")
            return 0

        console.print(f"[cyan]Gerando embeddings para {len(ids)} chunks...[/cyan]")
        vecs = self._model.encode(documents, show_progress_bar=True, batch_size=32)
        embeddings = [v.tolist() for v in vecs]

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        console.print(f"[green]{len(ids)} chunks indexados.[/green]")
        return len(ids)

    # ------------------------------------------------------------------
    # Busca
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Busca os top_k chunks mais relevantes para a query.

        Retorna lista de dicts com {"text": ..., "url": ..., "score": ...}.
        """
        query_vec = self._model.encode([query])[0].tolist()
        results = self._collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({
                "text": doc,
                "url": meta["url"],
                "score": round(1 - dist, 4),  # cosine similarity
            })

        return hits

    # ------------------------------------------------------------------
    # Utilitários
    # ------------------------------------------------------------------

    def count(self) -> int:
        return self._collection.count()

    def clear(self) -> None:
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        console.print("[yellow]Índice limpo.[/yellow]")

    def list_sources(self) -> list[str]:
        """Retorna as URLs únicas já indexadas."""
        if self._collection.count() == 0:
            return []
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        return list({m["url"] for m in all_meta})
