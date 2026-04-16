# RAG Web Scraper

Sistema de perguntas e respostas baseado em conteúdo raspado de sites.  
Raspa páginas, indexa o texto em um banco vetorial local e usa a OpenAI para responder perguntas.  
Interface via Streamlit ou linha de comando.

## Como funciona

```
Site → Scraping → Chunking → Embeddings → ChromaDB
                                               ↓
Pergunta → Embedding → Busca vetorial → Contexto → OpenAI → Resposta
```

| Etapa | Tecnologia |
|---|---|
| Scraping | `requests` + `BeautifulSoup` |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (local, gratuito) |
| Banco vetorial | ChromaDB persistente |
| LLM | OpenAI `gpt-4o-mini` |

## Instalação

**Pré-requisito:** Python 3.10+

```bash
pip install -r requirements.txt
```

Crie o arquivo `.env` na raiz do projeto:

```bash
cp .env.example .env
```

Abra `.env` e preencha com sua chave da OpenAI:

```
OPENAI_API_KEY=sk-...
```

## Interface web (recomendado)

```bash
streamlit run src/app.py
```

Acesse `http://localhost:8501` no navegador.

**Barra lateral:**
- Cole a URL do site que deseja indexar
- Escolha se quer seguir links internos e quantas páginas rastrear
- Clique em **Indexar site**
- Veja todas as fontes já indexadas

**Área principal:**
- Chat com histórico para fazer perguntas sobre o conteúdo indexado

## Interface de linha de comando

```bash
# Indexar um site
python src/main.py ingest https://example.com

# Com seguimento de links internos
python src/main.py ingest https://example.com --follow --max-pages 20

# Fazer uma pergunta
python src/main.py ask "Qual o produto principal deste site?"

# Chat interativo
python src/main.py chat

# Listar fontes indexadas
python src/main.py sources

# Limpar o índice
python src/main.py clear
```

Comandos disponíveis dentro do `chat`:

| Comando | Ação |
|---|---|
| `/ingest <url>` | Indexa uma nova URL |
| `/sources` | Lista fontes já indexadas |
| `/clear` | Limpa o índice |
| `sair` | Encerra o chat |

## Estrutura do projeto

```
rag2/
├── .env.example        # modelo do arquivo de variáveis de ambiente
├── requirements.txt
└── src/
    ├── app.py          # interface web com Streamlit
    ├── scraper.py      # raspagem e extração de texto de páginas web
    ├── embedder.py     # chunking de texto e indexação no ChromaDB
    ├── rag.py          # pipeline RAG: retrieval + geração via OpenAI
    └── main.py         # interface de linha de comando
```

## Configurações

| Arquivo | Variável | Padrão | Descrição |
|---|---|---|---|
| `rag.py` | `DEFAULT_MODEL` | `gpt-4o-mini` | Modelo da OpenAI usado para geração |
| `rag.py` | `TOP_K` | `5` | Número de chunks recuperados por pergunta |
| `embedder.py` | `CHUNK_SIZE` | `500` | Tamanho de cada chunk em caracteres |
| `embedder.py` | `CHUNK_OVERLAP` | `100` | Sobreposição entre chunks consecutivos |

O banco vetorial é salvo em `./chroma_db/` e persiste entre execuções.
