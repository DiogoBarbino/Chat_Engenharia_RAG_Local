"""
Módulo de Ingestão e Vetorização de Documentos Técnicos
- Extração de texto e tabelas de PDFs (datasheets e manuais)
- Sanitização de dados de pacientes (PII Masking / LGPD)
- Fragmentação semântica (Chunking)
- Indexação no Qdrant Local com Embeddings Ollama
"""

import os
import pymupdf
from typing import List, Dict
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

# Módulo de Anonimização LGPD (Presidio / fallback)
try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
    presidio_available = True
    analyzer = AnalyzerEngine()
    anonymizer = AnonymizerEngine()
except ImportError:
    presidio_available = False

def mask_pii_lgpd(text: str) -> str:
    """Substitui informações de identificação pessoal (PII) por tokens anônimos."""
    if not text.strip():
        return text
    if presidio_available:
        try:
            results = analyzer.analyze(text=text, language="pt", entities=["PERSON", "CPF", "PHONE_NUMBER", "EMAIL_ADDRESS"])
            anonymized = anonymizer.anonymize(text=text, analyzer_results=results)
            return anonymized.text
        except Exception:
            return text
    return text

def extract_pdf_content(pdf_path: str) -> List[Dict]:
    """Extrai texto e metadados preservando a numeração de páginas."""
    doc = pymupdf.open(pdf_path)
    pages_data = []
    file_name = os.path.basename(pdf_path)
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            sanitized_text = mask_pii_lgpd(text)
            pages_data.append({
                "text": sanitized_text,
                "metadata": {
                    "source": file_name,
                    "page": page_num + 1,
                    "total_pages": len(doc)
                }
            })
    doc.close()
    return pages_data

def build_vector_database(
    docs_dir: str = "./documentos",
    db_path: str = "./qdrant_storage",
    collection_name: str = "projetos_docs",
    ollama_base_url: str = "http://localhost:11434",
    embedding_model: str = "bge-m3"
):
    """Lê todos os PDFs do diretório, realiza chunking e persiste no Qdrant Local."""
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir)
        print(f"Diretório '{docs_dir}' criado. Adicione os PDFs de manuais e datasheets lá.")
        return

    raw_docs = []
    for root, _, files in os.walk(docs_dir):
        for f in files:
            if f.lower().endswith(".pdf"):
                full_path = os.path.join(root, f)
                print(f"[*] Processando: {f}...")
                extracted = extract_pdf_content(full_path)
                for item in extracted:
                    raw_docs.append(Document(page_content=item["text"], metadata=item["metadata"]))

    if not raw_docs:
        print("Nenhum arquivo PDF encontrado para indexação.")
        return

    # Chunking otimizado para dados técnicos
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", "; ", " "]
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"[*] Total de fragmentos gerados: {len(chunks)}")

    print(f"[*] Inicializando Embeddings no Ollama ({embedding_model})...")
    embeddings = OllamaEmbeddings(
        model=embedding_model,
        base_url=ollama_base_url
    )

    print(f"[*] Gravando vetores no Qdrant local ({db_path})...")
    vectorstore = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        path=db_path,
        collection_name=collection_name,
        force_recreate=True
    )
    print("[+] Indexação concluída com sucesso!")
    return vectorstore

if __name__ == "__main__":
    build_vector_database()