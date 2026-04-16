"""
Pipeline RAG: recupera chunks relevantes e gera resposta via OpenAI.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console

from embedder import VectorStore

load_dotenv()
console = Console()

DEFAULT_MODEL = "gpt-4o-mini"   # barato e capaz; troque por "gpt-4o" se quiser
MAX_CONTEXT_CHARS = 6_000       # limite de contexto enviado ao LLM
TOP_K = 5                       # chunks recuperados por query

SYSTEM_PROMPT = """\
Você é um assistente especializado em responder perguntas com base \
em conteúdo extraído de páginas web.

Regras:
- Responda APENAS com base nos trechos fornecidos no contexto.
- Se o contexto não contiver a informação, diga que não encontrou.
- Cite a URL de origem quando relevante.
- Responda no mesmo idioma da pergunta.
"""


class RAG:
    def __init__(self, model: str = DEFAULT_MODEL, top_k: int = TOP_K):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "Variável OPENAI_API_KEY não encontrada. "
                "Crie um arquivo .env com OPENAI_API_KEY=sk-..."
            )
        self._client = OpenAI(api_key=api_key)
        self._store = VectorStore()
        self.model = model
        self.top_k = top_k

    # ------------------------------------------------------------------
    # Ingestão
    # ------------------------------------------------------------------

    def ingest_url(self, url: str, follow_links: bool = False, max_pages: int = 10) -> int:
        """Raspa a URL, indexa os chunks e retorna quantos foram adicionados."""
        from scraper import scrape

        pages = scrape(url, max_pages=max_pages, follow_links=follow_links)
        if not pages:
            console.print("[red]Nenhuma página foi raspada.[/red]")
            return 0
        return self._store.add_pages(pages)

    # ------------------------------------------------------------------
    # Resposta
    # ------------------------------------------------------------------

    def ask(self, question: str) -> str:
        """Recupera contexto e gera resposta para a pergunta."""
        hits = self._store.search(question, top_k=self.top_k)

        if not hits:
            return "Nenhum conteúdo indexado ainda. Use `ingest_url` para adicionar páginas."

        # Monta contexto com os chunks mais relevantes
        context_parts = []
        total_chars = 0
        for hit in hits:
            snippet = f"[Fonte: {hit['url']}]\n{hit['text']}"
            if total_chars + len(snippet) > MAX_CONTEXT_CHARS:
                break
            context_parts.append(snippet)
            total_chars += len(snippet)

        context = "\n\n---\n\n".join(context_parts)

        user_message = f"Contexto:\n{context}\n\nPergunta: {question}"

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
        )

        return response.choices[0].message.content

    # ------------------------------------------------------------------
    # Utilitários
    # ------------------------------------------------------------------

    def sources(self) -> list[str]:
        return self._store.list_sources()

    def index_size(self) -> int:
        return self._store.count()

    def clear_index(self) -> None:
        self._store.clear()
