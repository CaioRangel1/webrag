"""
Interface de linha de comando para a RAG de raspagem de sites.

Uso rápido:
    python src/main.py ingest https://example.com
    python src/main.py ask "O que é este site?"
    python src/main.py sources
    python src/main.py chat          # modo interativo
"""

import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from rag import RAG

console = Console()


def cmd_ingest(rag: RAG, url: str, follow: bool, max_pages: int) -> None:
    console.print(Panel(f"Ingerindo: [bold]{url}[/bold]", style="cyan"))
    total = rag.ingest_url(url, follow_links=follow, max_pages=max_pages)
    console.print(f"[green]Feito! {total} novos chunks indexados.[/green]")
    console.print(f"[dim]Total no índice: {rag.index_size()} chunks[/dim]")


def cmd_ask(rag: RAG, question: str) -> None:
    if rag.index_size() == 0:
        console.print("[yellow]Índice vazio. Rode primeiro: python src/main.py ingest <url>[/yellow]")
        return

    console.print(f"\n[bold]Pergunta:[/bold] {question}\n")
    with console.status("[cyan]Buscando e gerando resposta...[/cyan]"):
        answer = rag.ask(question)

    console.print(Panel(Markdown(answer), title="Resposta", border_style="green"))


def cmd_sources(rag: RAG) -> None:
    srcs = rag.sources()
    if not srcs:
        console.print("[yellow]Nenhuma fonte indexada ainda.[/yellow]")
        return
    console.print(Panel("\n".join(srcs), title=f"Fontes ({len(srcs)})", border_style="blue"))


def cmd_chat(rag: RAG) -> None:
    console.print(Panel(
        "Modo interativo. Digite [bold]sair[/bold] ou [bold]quit[/bold] para encerrar.\n"
        "Comandos especiais: [bold]/sources[/bold], [bold]/ingest <url>[/bold], [bold]/clear[/bold]",
        title="RAG Chat",
        border_style="cyan",
    ))

    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]Você[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Encerrando...[/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("sair", "quit", "exit"):
            console.print("[dim]Até logo![/dim]")
            break

        if user_input.startswith("/ingest "):
            url = user_input[len("/ingest "):].strip()
            cmd_ingest(rag, url, follow=False, max_pages=10)
            continue

        if user_input == "/sources":
            cmd_sources(rag)
            continue

        if user_input == "/clear":
            rag.clear_index()
            continue

        cmd_ask(rag, user_input)


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def main() -> None:
    args = sys.argv[1:]

    if not args:
        console.print(__doc__)
        sys.exit(0)

    command = args[0].lower()
    rag = RAG()

    if command == "ingest":
        if len(args) < 2:
            console.print("[red]Uso: python src/main.py ingest <url> [--follow] [--max-pages N][/red]")
            sys.exit(1)
        url = args[1]
        follow = "--follow" in args
        max_pages = 10
        if "--max-pages" in args:
            idx = args.index("--max-pages")
            max_pages = int(args[idx + 1])
        cmd_ingest(rag, url, follow=follow, max_pages=max_pages)

    elif command == "ask":
        if len(args) < 2:
            console.print("[red]Uso: python src/main.py ask \"sua pergunta\"[/red]")
            sys.exit(1)
        question = " ".join(args[1:])
        cmd_ask(rag, question)

    elif command == "sources":
        cmd_sources(rag)

    elif command == "chat":
        cmd_chat(rag)

    elif command == "clear":
        rag.clear_index()
        console.print("[green]Índice limpo com sucesso.[/green]")

    else:
        console.print(f"[red]Comando desconhecido: {command}[/red]")
        console.print("Comandos disponíveis: ingest, ask, sources, chat, clear")
        sys.exit(1)


if __name__ == "__main__":
    main()
