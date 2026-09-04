import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

load_dotenv()

DOCS_DIR = os.getenv("DOCS_DIR", "./documentos")
DB_PATH = os.getenv("DB_PATH", "./qdrant_storage")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "project_docs")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))


def load_pdfs(docs_dir: str) -> list:
    """Carrega todos os PDFs de um diretório."""
    pdf_files = list(Path(docs_dir).glob("*.pdf"))

    if not pdf_files:
        print(f"⚠️  Nenhum arquivo PDF encontrado em '{docs_dir}'")
        return []

    print(f"📄 Encontrados {len(pdf_files)} arquivo(s) PDF")

    documents = []
    for pdf_path in pdf_files:
        print(f"📖 Carregando: {pdf_path.name}")
        try:
            pdf_document = pymupdf.open(str(pdf_path))
            total_pages = len(pdf_document)

            for page_num in range(total_pages):
                page = pdf_document[page_num]
                text = page.get_text()

                doc = Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_num + 1,
                        "total_pages": total_pages
                    }
                )
                documents.append(doc)

            pdf_document.close()
            print(f"   ✓ {total_pages} páginas extraídas")
        except Exception as e:
            print(f"   ✗ Erro ao carregar: {e}")

    return documents


def chunk_documents(documents: list, chunk_size: int, chunk_overlap: int) -> list:
    """Divide documentos em fragmentos com sobreposição."""
    print(f"\n✂️  Fragmentando documentos...")
    print(f"   Tamanho: {chunk_size} caracteres | Sobreposição: {chunk_overlap} caracteres")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)
    print(f"   ✓ Total de {len(chunks)} fragmentos criados")

    return chunks


def save_documents_for_bm25(chunks: list, output_path: str = "documents_bm25.json") -> None:
    """Salva os documentos em JSON para uso com BM25."""
    print(f"\n💾 Salvando documentos para BM25 em '{output_path}'...")

    documents_data = []
    for i, chunk in enumerate(chunks):
        documents_data.append({
            "id": i,
            "content": chunk.page_content,
            "metadata": chunk.metadata
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents_data, f, ensure_ascii=False, indent=2)

    print(f"   ✓ {len(documents_data)} documentos salvos para BM25")


def create_vector_store(chunks: list) -> None:
    """Cria e armazena os embeddings no Qdrant."""
    print(f"\n🔗 Gerando embeddings com modelo '{EMBEDDING_MODEL}'...")

    os.environ["OLLAMA_BASE_URL"] = OLLAMA_BASE_URL

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    print(f"💾 Armazenando vetores em '{DB_PATH}'...")

    try:
        vector_store = QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            path=DB_PATH,
            collection_name=COLLECTION_NAME,
        )
        print(f"   ✓ Banco de dados vetorial criado com sucesso!")
        return vector_store
    except Exception as e:
        print(f"   ✗ Erro ao criar banco de dados: {e}")
        sys.exit(1)


def main():
    print("=" * 80)
    print("INGESTÃO E VETORIZAÇÃO DE DOCUMENTOS TÉCNICOS")
    print("=" * 80)

    if not os.path.exists(DOCS_DIR):
        print(f"❌ Diretório '{DOCS_DIR}' não existe!")
        print(f"   Crie o diretório e adicione seus arquivos PDF.")
        sys.exit(1)

    documents = load_pdfs(DOCS_DIR)

    if not documents:
        print("❌ Nenhum documento foi carregado!")
        sys.exit(1)

    chunks = chunk_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP)

    if not chunks:
        print("❌ Nenhum fragmento foi criado!")
        sys.exit(1)

    create_vector_store(chunks)
    save_documents_for_bm25(chunks)

    print("\n" + "=" * 80)
    print("✅ INGESTÃO CONCLUÍDA COM SUCESSO!")
    print(f"   Documentos indexados: {len(documents)} páginas")
    print(f"   Total de fragmentos: {len(chunks)}")
    print(f"   Banco de dados: {DB_PATH}")
    print(f"   Coleção: {COLLECTION_NAME}")
    print("=" * 80)
    print("\n👉 Próximo passo: Execute 'streamlit run app.py'")


if __name__ == "__main__":
    main()
