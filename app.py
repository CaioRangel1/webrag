import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from rag import RAG

st.set_page_config(
    page_title="RAG Web Scraper",
    page_icon="🔍",
    layout="wide",
)

# ------------------------------------------------------------------
# Session state
# ------------------------------------------------------------------

if "rag" not in st.session_state:
    with st.spinner("Carregando modelo de embeddings..."):
        st.session_state.rag = RAG()

if "messages" not in st.session_state:
    st.session_state.messages = []

rag: RAG = st.session_state.rag

# ------------------------------------------------------------------
# Sidebar — gerenciamento de fontes
# ------------------------------------------------------------------

with st.sidebar:
    st.title("🔍 RAG Web Scraper")
    st.divider()

    st.subheader("Adicionar site")
    url_input = st.text_input("URL", placeholder="https://exemplo.com")
    follow = st.checkbox("Seguir links internos")
    max_pages = st.slider("Máx. de páginas", 1, 50, 10, disabled=not follow)

    if st.button("Indexar site", use_container_width=True, type="primary"):
        if not url_input.strip():
            st.warning("Informe uma URL.")
        else:
            with st.spinner(f"Raspando {url_input}..."):
                try:
                    total = rag.ingest_url(url_input.strip(), follow_links=follow, max_pages=max_pages)
                    if total > 0:
                        st.success(f"{total} chunks indexados!")
                    else:
                        st.warning("Nenhum conteúdo novo encontrado.")
                except Exception as e:
                    st.error(f"Erro: {e}")

    st.divider()
    st.subheader("Fontes indexadas")
    sources = rag.sources()
    if sources:
        st.caption(f"{rag.index_size()} chunks de {len(sources)} site(s)")
        for src in sources:
            st.markdown(f"- [{src}]({src})")
    else:
        st.caption("Nenhuma fonte ainda.")

    st.divider()
    if st.button("Limpar índice", use_container_width=True):
        rag.clear_index()
        st.session_state.messages = []
        st.success("Índice limpo.")
        st.rerun()

# ------------------------------------------------------------------
# Área principal — chat
# ------------------------------------------------------------------

st.header("💬 Perguntas sobre o site")

if not sources:
    st.info("Adicione um site na barra lateral para começar.")
else:
    # Histórico de mensagens
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input do usuário
    if question := st.chat_input("Faça uma pergunta sobre o conteúdo indexado..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Buscando resposta..."):
                answer = rag.ask(question)
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
