# 📚 Assistente RAG para Documentos Técnicos

Sistema de **Retrieval-Augmented Generation (RAG)** totalmente local para consulta segura e precisa de documentos técnicos de engenharia em equipamentos eletrônicos.

## ✨ Características

- ✅ **100% Local** - Nenhum dado enviado para a nuvem
- ✅ **Privado** - Funciona completamente em ambiente local
- ✅ **Rápido** - Buscas vetoriais otimizadas com Qdrant
- ✅ **Preciso** - Respostas fundamentadas nos documentos com citações
- ✅ **Conversacional** - Memória de contexto entre turnos
- ✅ **Auditável** - Métricas completas de performance

---

## 🚀 Requisitos de Sistema

### Hardware Recomendado
- **CPU:** Intel Core i7 14ª Geração (ou equivalente)
- **GPU:** NVIDIA RTX 4070 (12 GB VRAM) para melhor performance
- **RAM:** 32 GB DDR5
- **Armazenamento:** SSD com 50GB disponível

### Software Necessário
- **Python:** 3.11+
- **Ollama:** [Instale aqui](https://ollama.ai)
- **Git:** Para controle de versão

---

## 📦 Instalação Rápida

### 1️⃣ Clonar e Configurar Ambiente
```bash
cd seu_projeto
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

### 2️⃣ Instalar Dependências
```bash
pip install -r requirements.txt
```

### 3️⃣ Baixar Modelos no Ollama
```bash
ollama pull llama3.1:8b    # Modelo de linguagem
ollama pull bge-m3         # Modelo de embeddings
```

### 4️⃣ Preparar Documentos
Crie a pasta `documentos/` e adicione seus PDFs:
```
seu_projeto/
├── documentos/
│   ├── manual_equipamento_a.pdf
│   ├── datasheet_sensor.pdf
│   └── esquematico_circuito.pdf
├── app.py
├── ingest.py
├── .env
└── requirements.txt
```

### 5️⃣ Indexar Documentos (Execute uma única vez)
```bash
python ingest.py
```
Isso criará o banco de dados vetorial em `./qdrant_storage`.

### 6️⃣ Iniciar Aplicação
```bash
streamlit run app.py
```
Acesse em **http://localhost:8501**

---

## 📖 Como Usar

### Fluxo Principal

```
┌─────────────────────────────────────────┐
│  1. Faça uma pergunta                   │
│  "Qual é o consumo de energia do        │ 
│   equipamento A?"                       │
└────────────┬────────────────────────────┘
             ↓
┌─────────────────────────────────────────┐
│  2. Recontextualiza com histórico       │
│  Sistema entende o contexto completo    │
└────────────┬────────────────────────────┘
             ↓
┌─────────────────────────────────────────┐
│  3. Busca nos documentos                │
│  Encontra 4 fragmentos relevantes       │
└────────────┬────────────────────────────┘
             ↓
┌─────────────────────────────────────────┐
│  4. Gera resposta ancorada              │
│  Com citação de fontes e páginas        │
└─────────────────────────────────────────┘
```

### Dicas de Uso

- **Perguntas Específicas:** "Qual é a tensão de entrada do equipamento A?"
- **Com Histórico:** "E a corrente?" (entenderá que é sobre o equipamento anterior)
- **Técnicas:** "Quais são os passos de calibração?"
- **Comparativas:** "Qual a diferença entre os modelos A e B?"

---

## 🔧 Configuração

Edite o arquivo `.env` para personalizar:

```env
# Servidor Ollama
OLLAMA_BASE_URL=http://localhost:11434

# Modelos
LLM_MODEL=llama3.1:8b
EMBEDDING_MODEL=bge-m3

# Banco de dados
DB_PATH=./qdrant_storage
COLLECTION_NAME=project_docs

# Documentos
DOCS_DIR=./documentos
CHUNK_SIZE=1000         # Tamanho dos fragmentos
CHUNK_OVERLAP=200       # Sobreposição entre fragmentos

# Aplicação
MAX_HISTORY_TURNS=3     # Memória de turnos anteriores
```

---

## 📊 Arquitetura

### ingest.py
- Lê PDFs de `./documentos`
- Fragmenta com sobreposição semântica
- Vetoriza com modelo `bge-m3`
- Armazena em Qdrant

### app.py
- Interface Streamlit
- Recontextualiza perguntas
- Busca vetorial no Qdrant
- Gera respostas com LLM
- Exibe fontes e métricas

---

## 🎯 Estrutura do Projeto

```
.
├── app.py                    # Interface Streamlit
├── ingest.py                # Ingestão de documentos
├── .env                      # Configurações
├── requirements.txt          # Dependências Python
├── documentos/               # PDFs para indexar
├── qdrant_storage/          # Banco de dados (criado automaticamente)
└── README.md                # Este arquivo
```

---

## 🚀 Troubleshooting

| Problema | Solução |
|----------|---------|
| "Banco de dados não encontrado" | Execute `python ingest.py` primeiro |
| Ollama offline | Inicie Ollama: `ollama serve` |
| Modelos não encontrados | Execute `ollama pull llama3.1:8b bge-m3` |
| Lentidão | Verifique GPU/CPU com `nvidia-smi` ou `top` |

---

## 📝 Exemplo de Pergunta e Resposta

**Pergunta:** "Qual é a temperatura máxima de operação?"

**Resposta:**
> Segundo o manual do equipamento (página 23), a temperatura máxima de operação é de 50°C com umidade relativa de até 95%.
>
> **Fontes:**
> 1. manual_equipamento.pdf (Página 23)

**Métricas:**
- Tempo de busca: 0.15s
- Tempo de resposta: 2.34s
- Throughput: 125 palavras/s

---

## 📄 Licença

Este projeto está sob licença MIT.

---

## 🤝 Contribuições

Melhorias e sugestões são bem-vindas!
