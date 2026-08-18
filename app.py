"""
Interface Web em Streamlit - Assistente RAG Local com Memória Conversacional
- Histórico com Janela Deslizante (últimas N interações)
- Recontextualização de consultas dependentes do histórico
- Ancoragem estrita e coleta de métricas
"""

import os
import time
import pandas as pd
import streamlit as st
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import PromptTemplate

# Configuração da página
st.set_page_config(
    page_title="Chat Engenharia com RAG — Protótipo Local",
    page_icon="💻",
    layout="wide"
)

# Estilização visual
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stChatMessage { border-radius: 8px; }
    .source-box {
        background-color: #1e2530;
        border-left: 4px solid #00aaff;
        padding: 8px 12px;
        margin-top: 5px;
        font-size: 0.85em;
        color: #e0e0e0;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Parâmetros
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "llama3.1:8b"
EMBEDDING_MODEL = "bge-m3"
QDRANT_PATH = "./qdrant_storage"
COLLECTION_NAME = "project_docs"
MAX_HISTORY_TURNS = 3  # Quantidade de turnos anteriores considerados na janela

@st.cache_resource
def load_rag_pipeline():
    if not os.path.exists(QDRANT_PATH):
        return None, None
    
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )
    
    vectorstore = QdrantVectorStore.from_existing_collection(
        path=QDRANT_PATH,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.0,
    )
    
    return retriever, llm

# 1. Prompt para Recontextualizar a pergunta considerando o histórico
CONDENSE_QUESTION_TEMPLATE = """Dado o histórico de conversa e a pergunta mais recente do usuário (que pode fazer referência ao que foi dito antes), reescreva a pergunta para que ela se torne uma pergunta independente e completa, pronta para busca em documentos técnicos.
NÃO responda à pergunta, apenas devolva a pergunta reescrita em linguagem clara. Se ela já for independente, retorne-a exatamente como está.

HISTÓRICO DA CONVERSA:
{chat_history}

PERGUNTA MAIS RECENTE:
{question}

PERGUNTA REESCRITA (AUTOCONTIDA):"""

condense_prompt = PromptTemplate(
    template=CONDENSE_QUESTION_TEMPLATE,
    input_variables=["chat_history", "question"]
)

# 2. Prompt Final com Ancoragem Estrita
ANSWER_PROMPT_TEMPLATE = """Você é um assistente sênior de engenharia de hardware para equipamentos médicos e de fisioterapia.
Sua missão é responder com máxima precisão técnica, baseando-se ESTRITAMENTE nos fragmentos de documentação fornecidos.

DIRETRIZES DE SEGURANÇA E CONFORMIDADE:
1. Responda apenas com os dados presentes no contexto recuperado.
2. Se a informação solicitada NÃO estiver descrita no contexto, responda EXATAMENTE: "Informação não encontrada na documentação de projeto disponível."
3. NUNCA tente inferir, supor ou inventar parâmetros eletrônicos ou biomédicos.
4. Cite a fonte e a página ao responder.

DOCUMENTAÇÃO RECUPERADA:
{context}

HISTÓRICO RECENTE:
{chat_history}

PERGUNTA:
{question}

RESPOSTA TÉCNICA FUNDAMENTADA:"""

answer_prompt = PromptTemplate(
    template=ANSWER_PROMPT_TEMPLATE,
    input_variables=["context", "chat_history", "question"]
)

def format_docs(docs):
    return "\n\n".join([f"--- [Documento: {d.metadata.get('source', 'N/A')} | Página: {d.metadata.get('page', 'N/A')}] ---\n{d.page_content}" for d in docs])

def format_chat_history(messages, max_turns=MAX_HISTORY_TURNS):
    """Extrai os últimos N turnos da sessão e formata como texto legível."""
    if not messages:
        return "Nenhum histórico anterior."
    
    recent_messages = messages[-(max_turns * 2):]
    formatted = []
    for msg in recent_messages:
        role = "Engenheiro" if msg["role"] == "user" else "Assistente"
        formatted.append(f"{role}: {msg['content']}")
    return "\n".join(formatted)

# Interface
with st.sidebar:
    st.title("⚙️ Painel do Sistema")
    st.markdown("**Ambiente:** 100% On-Premise (Local)")
    st.markdown(f"**LLM:** `{LLM_MODEL}`")
    st.markdown(f"**Embeddings:** `{EMBEDDING_MODEL}`")
    st.markdown(f"**Janela de Memória:** Últimos {MAX_HISTORY_TURNS} turnos")
    st.divider()
    
    if st.button("🗑️ Limpar Conversa"):
        st.session_state.messages = []
        st.rerun()

st.title("⚡Chat Engenharia com RAG — Protótipo Local")
st.caption("Consulta conversacional a manuais, datasheets e arquivos técnicos.")

retriever, llm = load_rag_pipeline()

if retriever is None:
    st.warning("⚠️ Base vetorial não encontrada! Execute `python ingest.py` primeiro.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Exibe mensagens do histórico
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Fontes consultadas nesta resposta"):
                for src in msg["sources"]:
                    st.markdown(f"<div class='source-box'><b>Arquivo:</b> {src['source']} (Pág. {src['page']})<br><i>Trecho:</i> {src['snippet']}</div>", unsafe_allow_html=True)

# Entrada do Usuário
if user_query := st.chat_input("Faça sua pergunta sobre os esquemáticos e manuais..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Analisando contexto e consultando documentos..."):
            history_text = format_chat_history(st.session_state.messages[:-1])
            
            # Etapa 1: Recontextualização se houver histórico
            if len(st.session_state.messages) > 1:
                condense_input = condense_prompt.format(chat_history=history_text, question=user_query)
                condense_res = llm.invoke(condense_input)
                standalone_query = condense_res.content.strip()
            else:
                standalone_query = user_query
            
            # Etapa 2: Busca Vetorial no Qdrant com a pergunta autocontida
            t_start_retrieval = time.perf_counter()
            retrieved_docs = retriever.invoke(standalone_query)
            t_retrieval = time.perf_counter() - t_start_retrieval
            
            context_text = format_docs(retrieved_docs)
            
            # Etapa 3: Geração da Resposta Ancorada
            final_prompt_text = answer_prompt.format(
                context=context_text,
                chat_history=history_text,
                question=user_query
            )
            
            t_start_llm = time.perf_counter()
            response = llm.invoke(final_prompt_text)
            t_llm_total = time.perf_counter() - t_start_llm
            response_text = response.content

            st.markdown(response_text)
            
            # Exibição de metadados e fontes
            sources_info = []
            if retrieved_docs:
                with st.expander("📚 Fontes consultadas nesta resposta"):
                    for d in retrieved_docs:
                        src_data = {
                            "source": d.metadata.get("source", "N/A"),
                            "page": d.metadata.get("page", "N/A"),
                            "snippet": d.page_content[:200] + "..."
                        }
                        sources_info.append(src_data)
                        st.markdown(f"<div class='source-box'><b>Arquivo:</b> {src_data['source']} (Pág. {src_data['page']})<br><i>Trecho:</i> {src_data['snippet']}</div>", unsafe_allow_html=True)
            
            # Métricas
            metadata = response.response_metadata
            prompt_tokens = metadata.get("prompt_eval_count", 0)
            eval_tokens = metadata.get("eval_count", 0)
            total_tokens = prompt_tokens + eval_tokens
            eval_duration_s = metadata.get("eval_duration", 0) / 1e9
            tokens_per_sec = (eval_tokens / eval_duration_s) if eval_duration_s > 0 else 0

            with st.expander("📊 Métricas da Execução"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Pergunta Autocontida", standalone_query)
                c2.metric("Tempo Busca", f"{t_retrieval:.3f} s")
                c3.metric("Tempo Resposta", f"{t_llm_total:.3f} s")
                c4.metric("Throughput", f"{tokens_per_sec:.1f} tok/s")

    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text,
        "sources": sources_info
    })