"""
Módulo de raspagem de sites.
Extrai texto limpo de URLs e gerencia uma fila de crawling.
"""

import re
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from rich.console import Console

console = Console()

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

# Tags cujo conteúdo é descartado (menus, scripts, etc.)
NOISE_TAGS = {"script", "style", "nav", "footer", "header", "aside", "noscript"}


def fetch_page(url: str, timeout: int = 10) -> str | None:
    """Baixa o HTML de uma URL. Retorna None em caso de erro."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as exc:
        console.print(f"[red]Erro ao acessar {url}: {exc}[/red]")
        return None


def extract_text(html: str) -> str:
    """Extrai texto limpo de um HTML, removendo tags de ruído."""
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(NOISE_TAGS):
        tag.decompose()

    # Tenta pegar o conteúdo principal; fallback para body
    main = soup.find("main") or soup.find("article") or soup.body
    if main is None:
        return ""

    text = main.get_text(separator="\n")
    # Colapsa linhas em branco múltiplas
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_links(html: str, base_url: str) -> list[str]:
    """Retorna links internos (mesmo domínio) encontrados na página."""
    soup = BeautifulSoup(html, "lxml")
    base_domain = urlparse(base_url).netloc
    links = []

    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        parsed = urlparse(href)
        if parsed.netloc == base_domain and parsed.scheme in ("http", "https"):
            # Remove fragmentos e query strings para evitar duplicatas
            clean = parsed._replace(fragment="", query="").geturl()
            links.append(clean)

    return list(dict.fromkeys(links))  # deduplica mantendo ordem


def scrape(
    start_url: str,
    max_pages: int = 10,
    delay: float = 0.5,
    follow_links: bool = False,
) -> list[dict]:
    """
    Raspa uma URL (e opcionalmente links internos).

    Parâmetros
    ----------
    start_url   : URL inicial
    max_pages   : número máximo de páginas a visitar
    delay       : pausa em segundos entre requisições
    follow_links: se True, segue links internos até max_pages

    Retorno
    -------
    Lista de dicts com {"url": ..., "text": ...}
    """
    visited: set[str] = set()
    queue: list[str] = [start_url]
    results: list[dict] = []

    while queue and len(visited) < max_pages:
        url = queue.pop(0)
        if url in visited:
            continue

        console.print(f"[cyan]Raspando:[/cyan] {url}")
        html = fetch_page(url)
        visited.add(url)

        if html is None:
            continue

        text = extract_text(html)
        if text:
            results.append({"url": url, "text": text})

        if follow_links:
            for link in extract_links(html, url):
                if link not in visited:
                    queue.append(link)

        if queue:
            time.sleep(delay)

    console.print(f"[green]Total de páginas raspadas: {len(results)}[/green]")
    return results
