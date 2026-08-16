# Chat Engenharia com RAG — Protótipo Local

Protótipo local de **Retrieval-Augmented Generation (RAG)** projetado para consulta segura a documentos de engenharia eletrônica em equipamentos médicos e de fisioterapia.

## 🚀 Requisitos de Hardware & Software
- **CPU:** Intel Core i7 14ª Geração
- **GPU:** NVIDIA RTX 4070 (12 GB VRAM)
- **RAM:** 32 GB
- **Ollama** instalado localmente
- **Python 3.14**

---

## 🛠️ Passo a Passo de Execução

### 1. Inicializar os Modelos no Ollama
Abra o terminal e baixe os modelos necessários:
```bash
# Modelo de Linguagem com suporte a instrução
ollama pull llama3.1:8b

# Modelo de Embeddings de alta performance
ollama pull bge-m3
```

### 2. Instalar as Dependências Python
```bash
pip install -r requirements.txt
```

### 3. Estruturar seus Documentos
Crie uma pasta chamada `documentos/` e coloque seus arquivos PDF (manuais, datasheets, esquemáticos e relatórios de testes clínicos):
```text
meu_projeto/
├── documentos/
│   ├── manual_equipamento_x.pdf
│   └── datasheet_sensor_temp.pdf
├── ingest.py
├── app.py
└── requirements.txt
```

### 4. Executar a Ingestão e Anonimização (LGPD)
Gera o banco de dados vetorial local no Qdrant:
```bash
python ingest.py
```

### 5. Iniciar a Aplicação Web Streamlit
```bash
streamlit run app.py
```
Acesse a interface no seu navegador em `http://localhost:8501`.
