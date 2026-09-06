import os
import time
import sys
import json
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
DB_PATH = os.getenv("DB_PATH", "./qdrant_storage")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "project_docs")
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "3"))


def check_qdrant_exists() -> bool:
    """Verifica se o banco de dados Qdrant existe."""
    return os.path.exists(DB_PATH)


class BM25Retriever:
    """Retriever customizado usando BM25 para busca por palavras-chave."""

    def __init__(self, documents_path: str = "documents_bm25.json"):
        self.documents_path = documents_path
        self.documents = []
        self.bm25 = None
        self.load_documents()

    def load_documents(self):
        """Carrega documentos do arquivo JSON."""
        if not os.path.exists(self.documents_path):
            return

        with open(self.documents_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.documents = [
            Document(
                page_content=doc["content"],
                metadata=doc["metadata"]
            )
            for doc in data
        ]

        if self.documents:
            corpus = [doc.page_content.split() for doc in self.documents]
            self.bm25 = BM25Okapi(corpus)

    def get_relevant_documents(self, query: str, k: int = 4) -> list:
        """Busca k documentos mais relevantes usando BM25."""
        if not self.bm25 or not self.documents:
            return []

        query_tokens = query.split()
        scores = self.bm25.get_scores(query_tokens)
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:k]

        return [self.documents[i] for i in top_indices if i < len(self.documents)]


@st.cache_resource
def load_pipeline():
    """Carrega o pipeline RAG (retriever + LLM) uma única vez."""

    if not check_qdrant_exists():
        st.error(
            f"❌ Banco de dados não encontrado em '{DB_PATH}'!\n\n"
            f"Execute primeiro: `python ingest.py`"
        )
        st.stop()

    os.environ["OLLAMA_BASE_URL"] = OLLAMA_BASE_URL

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    client = QdrantClient(
        path=DB_PATH,
        read_only=True
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )

    vector_retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    bm25_retriever_obj = BM25Retriever(documents_path="documents_bm25.json")

    class HybridRetriever:
        """Combina resultados de busca vetorial e BM25."""

        def __init__(self, vector_ret, bm25_ret):
            self.vector_ret = vector_ret
            self.bm25_ret = bm25_ret

        def get_relevant_documents(self, query: str):
            """Retorna documentos combinados de ambos os retrievers."""
            vector_docs = self.vector_ret.invoke(query)
            bm25_docs = self.bm25_ret.get_relevant_documents(query, k=4)

            combined = {}
            for i, doc in enumerate(vector_docs):
                doc_key = doc.page_content[:100]
                combined[doc_key] = {
                    "doc": doc,
                    "score": (4 - i) * 0.6
                }

            for i, doc in enumerate(bm25_docs):
                doc_key = doc.page_content[:100]
                if doc_key in combined:
                    combined[doc_key]["score"] += (4 - i) * 0.4
                else:
                    combined[doc_key] = {
                        "doc": doc,
                        "score": (4 - i) * 0.4
                    }

            sorted_docs = sorted(
                combined.values(),
                key=lambda x: x["score"],
                reverse=True
            )

            return [item["doc"] for item in sorted_docs[:4]]

        def invoke(self, query: str):
            """Compatibilidade com LangChain."""
            return self.get_relevant_documents(query)

    hybrid_retriever = HybridRetriever(vector_retriever, bm25_retriever_obj)

    def retrieve_docs(query_input):
        """Extrai a query e retorna documentos."""
        if isinstance(query_input, dict):
            query = query_input.get("input", query_input.get("question", str(query_input)))
        else:
            query = str(query_input)
        return hybrid_retriever.get_relevant_documents(query)

    retriever = RunnableLambda(retrieve_docs)

    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=0.0
    )

    system_prompt = """Você é um especialista em engenharia e documentos técnicos de equipamentos eletrônicos.

DIRETRIZES RIGOROSAS:
1. Responda APENAS com informações contidas nos documentos fornecidos
2. Sempre cite a fonte (arquivo e página) das informações
3. Se informação não estiver nos documentos, responda: "Informação não encontrada na documentação de projeto disponível."
4. Mantenha o tom técnico e profissional
5. Estruture respostas de forma clara com seções quando apropriado

CONTEXTO DOS DOCUMENTOS:
{context}

HISTÓRICO DA CONVERSA:
{chat_history}

PERGUNTA DO USUÁRIO:
{question}

RESPOSTA:"""

    prompt = ChatPromptTemplate.from_template(system_prompt)

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)

    retrieval_chain = create_retrieval_chain(
        retriever=retriever,
        combine_docs_chain=combine_docs_chain
    )

    return retrieval_chain, retriever, llm


def recontextualize_question(chat_history: list, question: str, llm) -> str:
    """Recontextualiza a pergunta usando o histórico de conversa."""

    if not chat_history:
        return question

    history_text = "\n".join([
        f"{'Usuário' if isinstance(msg, HumanMessage) else 'Assistente'}: {msg.content}"
        for msg in chat_history[-MAX_HISTORY_TURNS * 2:]
    ])

    contextualization_prompt = f"""Dado o seguinte histórico de conversa e a pergunta do usuário,
reescreva a pergunta de forma autocontida que possa ser entendida sem o contexto anterior.

HISTÓRICO:
{history_text}

PERGUNTA: {question}

PERGUNTA RECONTEXTUALIZADA:"""

    recontextualized = llm.invoke(contextualization_prompt)
    return recontextualized.strip()


def format_sources(retriever_output: dict) -> str:
    """Formata as fontes recuperadas para exibição."""

    sources_set = set()
    sources_list = []

    for doc in retriever_output.get("context", []):
        source = doc.metadata.get("source", "Desconhecido")
        page = doc.metadata.get("page", "?")
        content_preview = doc.page_content[:200].replace("\n", " ")

        if (source, page) not in sources_set:
            sources_set.add((source, page))
            sources_list.append({
                "file": source,
                "page": page,
                "preview": content_preview
            })

    if not sources_list:
        return "Nenhuma fonte encontrada"

    formatted = ""
    for i, src in enumerate(sources_list, 1):
        formatted += f"\n**{i}. {src['file']} (Página {src['page']})** 🔍\n"
        formatted += f"```\n{src['preview']}...\n```"

    formatted += "\n\n*🔗 Busca Híbrida: Combinando resultados de busca vetorial (semântica) e BM25 (palavras-chave)*"
    return formatted


def main():
    st.set_page_config(
        page_title="RAG - Documentos Técnicos",
        page_icon="📚",
        layout="wide"
    )

    st.title("📚 Assistente RAG - Documentos Técnicos")
    st.markdown(
        "Consulte seus documentos técnicos com perguntas em linguagem natural. "
        "As respostas são baseadas na documentação indexada."
    )

    with st.sidebar:
        st.subheader("⚙️ Configurações do Sistema")
        st.write(f"**LLM:** {LLM_MODEL}")
        st.write(f"**Embeddings:** {EMBEDDING_MODEL}")
        st.write(f"**Memória:** {MAX_HISTORY_TURNS} turnos")
        st.write(f"**Banco de dados:** {DB_PATH}")

        if st.button("🗑️ Limpar Conversa", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not check_qdrant_exists():
        st.error(
            f"❌ Banco de dados não encontrado!\n\n"
            f"Execute: `python ingest.py` antes de usar a aplicação."
        )
        st.stop()

    retrieval_chain, retriever, llm = load_pipeline()

    for message in st.session_state.messages:
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.markdown(message.content)

    if user_input := st.chat_input("Faça uma pergunta sobre os documentos..."):
        st.session_state.messages.append(HumanMessage(content=user_input))

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            metrics_placeholder = st.empty()

            recontextualized_question = recontextualize_question(
                st.session_state.messages[:-1],
                user_input,
                llm
            )

            start_time = time.time()

            try:
                chat_history_text = "\n".join([
                    f"{'Usuário' if isinstance(msg, HumanMessage) else 'Assistente'}: {msg.content}"
                    for msg in st.session_state.messages[:-1][-MAX_HISTORY_TURNS * 2:]
                ])

                result = retrieval_chain.invoke({
                    "input": user_input,
                    "chat_history": chat_history_text,
                    "question": user_input
                })

                response_text = result.get("answer", "Erro ao processar resposta")
                retrieval_time = time.time() - start_time

                message_placeholder.markdown(response_text)

                st.session_state.messages.append(AIMessage(content=response_text))

                with st.expander("📖 Fontes Consultadas"):
                    sources_text = format_sources(result)
                    st.markdown(sources_text)

                with st.expander("⏱️ Métricas da Execução"):
                    st.markdown("**Pergunta Reformulada:**")
                    st.markdown(f"> {recontextualized_question}")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            "Tempo Total",
                            f"{retrieval_time:.2f}s"
                        )

                    with col2:
                        if retrieval_time > 0:
                            throughput = len(response_text.split()) / retrieval_time
                            st.metric(
                                "Throughput",
                                f"{throughput:.0f} palavras/s"
                            )

                    with col3:
                        total_tokens = len(user_input.split()) + len(response_text.split())
                        st.metric(
                            "Tokens Utilizados",
                            f"{total_tokens} tokens"
                        )

            except Exception as e:
                error_msg = f"❌ Erro ao processar pergunta: {str(e)}"
                message_placeholder.error(error_msg)
                st.session_state.messages.pop()


if __name__ == "__main__":
    main()
