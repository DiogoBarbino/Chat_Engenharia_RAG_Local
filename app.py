"""
Interface Web em Streamlit - Assistente RAG Local para Projetos de Hardware Médico
- 100% On-Premise via Ollama e Qdrant
- Ancoragem estrita para inibição de alucinações
- Citação automática de fontes e páginas
"""

import os
import streamlit as st
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import PromptTemplate

# Configuração da página Streamlit
st.set_page_config(
    page_title="BioEng RAG | Consulta de Projetos",
    page_icon="⚡",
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

# Parâmetros de Configuração Local
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "llama3.1:8b"
EMBEDDING_MODEL = "bge-m3"
QDRANT_PATH = "./qdrant_storage"
COLLECTION_NAME = "projetos_docs"

@st.cache_resource
def load_rag_pipeline():
    """Carrega o banco vetorial Qdrant e inicializa o modelo de linguagem local."""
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

# Prompt de Ancoragem Estrita (Strict Grounding)
PROMPT_TEMPLATE = """Você é um assistente sênior de engenharia de hardware para equipamentos médicos e de fisioterapia.
Sua missão é responder com máxima precisão técnica, baseando-se ESTRITAMENTE nos fragmentos de documentação fornecidos.

DIRETRIZES DE SEGURANÇA E CONFORMIDADE:
1. Responda apenas com os dados presentes no contexto recuperado.
2. Se a informação solicitada (como pinagem, ganho de amplificador, sensor específico, resistor de pull-up ou faixa de tensão) NÃO estiver descrita no contexto, responda EXATAMENTE: "Informação não encontrada na documentação de projeto disponível."
3. NUNCA tente inferir, supor ou inventar parâmetros eletrônicos ou biomédicos.
4. Cobre termos técnicos em português ou inglês conforme os manuais.

DOCUMENTAÇÃO RECUPERADA:
{context}

PERGUNTA DO ENGENHEIRO:
{question}

RESPOSTA TÉCNICA FUNDAMENTADA:"""

custom_prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

def format_docs(docs):
    return "\n\n".join([f"--- [Documento: {d.metadata.get('source', 'N/A')} | Página: {d.metadata.get('page', 'N/A')}] ---\n{d.page_content}" for d in docs])

# Barra Lateral - Status e Controles
with st.sidebar:
    st.title("⚙️ Painel do Sistema")
    st.markdown("**Ambiente:** 100% On-Premise (Local)")
    st.markdown(f"**LLM:** `{LLM_MODEL}`")
    st.markdown(f"**Embeddings:** `{EMBEDDING_MODEL}`")
    st.markdown("**Segurança:** Conforme LGPD (PII Masked)")
    st.divider()
    
    if st.button("🔄 Recarregar Base de Dados"):
        st.cache_resource.clear()
        st.rerun()

st.title("⚡ Chat Engenharia RAG Local — Assistente")
st.caption("Consulta segura a manuais, esquemáticos e datasheets de equipamentos médicos e fisioterapêuticos.")

retriever, llm = load_rag_pipeline()

if retriever is None:
    st.warning("⚠️ Base vetorial não encontrada! Execute `python ingest.py` primeiro para indexar os documentos da pasta `./documentos`.")
    st.stop()

# Histórico de Chat na Sessão
if "messages" not in st.session_state:
    st.session_state.messages = []

# Exibe mensagens anteriores
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Fontes consultadas nesta resposta"):
                for src in msg["sources"]:
                    st.markdown(f"<div class='source-box'><b>Arquivo:</b> {src['source']} (Pág. {src['page']})<br><i>Trecho:</i> {src['snippet']}</div>", unsafe_allow_html=True)

# Entrada do usuário
if user_query := st.chat_input("Ex: Qual a configuração e tensão de operação do sensor de temperatura do equipamento X?"):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Consultando documentação técnica local..."):
            retrieved_docs = retriever.invoke(user_query)
            context_text = format_docs(retrieved_docs)
            
            formatted_prompt = custom_prompt.format(context=context_text, question=user_query)
            response = llm.invoke(formatted_prompt)
            response_text = response.content

            st.markdown(response_text)
            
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

    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text,
        "sources": sources_info
    })