# AI Exam Assistant — Gerador RAG de Questões CEBRASPE

## Visão geral

O Exam AI é um projeto em **Python** que aplica **RAG** (*Retrieval-Augmented Generation*) para criar itens sintéticos no formato CEBRASPE, de julgamento **Certo/Errado**. Ele transforma o conteúdo de uma prova de referência armazenada na AWS em uma base vetorial consultável e usa os trechos mais relevantes para orientar a geração de novas questões.

> As questões geradas são sintéticas, destinadas a estudo e validação técnica. Elas não são questões oficiais do CEBRASPE, embora o formato da banca seja usado como referência; não substituem materiais oficiais.

## Objetivo

Permitir que uma pessoa informe um tema — por exemplo, `avaliação de modelo` — e receba uma questão inédita, acompanhada de gabarito, explicação objetiva e indicação dos chunks de contexto utilizados.

## Pipeline RAG

```mermaid
flowchart LR
    PDF[PDF] --> S3[Amazon S3]
    S3 --> Chunking[Chunking]
    Chunking --> Embeddings[Embeddings]
    Embeddings --> Vectors[Amazon S3 Vectors]
    Vectors --> Retrieval[Retrieval]
    Retrieval --> Prompt[Prompt]
    Prompt --> Groq[Groq LLM]
    Groq --> Item[Item CEBRASPE]
```

1. O PDF de referência é armazenado no **Amazon S3**.
2. A ingestão baixa o PDF, extrai seu texto e o divide em chunks.
3. Cada chunk é convertido em um embedding de **384 dimensões**.
4. Os embeddings e seus metadados são enviados ao **Amazon S3 Vectors**.
5. Uma consulta é transformada em embedding e usada para recuperar os chunks semanticamente mais próximos.
6. Os chunks recuperados são incorporados a um prompt estruturado.
7. A **Groq API** gera o item CEBRASPE com base exclusivamente nesse contexto.

## Arquitetura

O projeto possui duas etapas principais:

- **Ingestão:** prepara o PDF de referência para busca semântica.
- **Geração RAG:** recupera contexto relacionado ao tema informado e solicita ao LLM uma questão sintética.

O armazenamento de documentos e chunks é feito no Amazon S3. O índice vetorial fica no Amazon S3 Vectors. O modelo gerador é acessado pela Groq API.

## Tecnologias utilizadas

- Python
- Amazon S3
- Amazon S3 Vectors
- Boto3
- Sentence Transformers
- `sentence-transformers/all-MiniLM-L6-v2`
- Embeddings de 384 dimensões
- PyMuPDF
- tiktoken
- Groq API
- RAG

## Estrutura de arquivos

```text
exam-ai/
├── .env                    # Configurações locais e segredos (não versionado)
├── .gitignore
├── requirements.txt
├── README.md
└── src/
    ├── config.py            # Carrega as configurações de ambiente da AWS
    ├── ingest.py            # Download do PDF, extração de texto e chunking
    ├── chunk_store.py       # Persistência dos chunks no S3
    ├── embeddings.py        # Carregamento do modelo e geração de embeddings
    ├── vector_store.py      # Envio de embeddings ao S3 Vectors
    ├── pipeline.py          # Orquestra a ingestão completa
    ├── retrieval.py         # Busca vetorial e recuperação dos textos dos chunks
    ├── generator.py         # Montagem do prompt para itens CEBRASPE
    ├── llm_client.py        # Cliente da Groq API
    └── rag.py               # Orquestra retrieval, prompt e geração
```

## Como funciona a ingestão

O módulo `ingest.py` baixa o PDF configurado no S3 usando Boto3. O PyMuPDF extrai o texto de cada página e o `tiktoken` divide o conteúdo em chunks com tamanho e sobreposição configurados no pipeline.

Em seguida, `embeddings.py` utiliza o modelo `sentence-transformers/all-MiniLM-L6-v2` para gerar embeddings normalizados de 384 dimensões. Os chunks são salvos no S3 e os vetores, com metadados como `chunk_id` e origem, são enviados ao S3 Vectors.

## Como funciona a busca semântica

Em `retrieval.py`, o tema informado é codificado no mesmo espaço vetorial de 384 dimensões. A consulta é enviada ao S3 Vectors, que retorna os vetores mais próximos. Para cada resultado, a aplicação recupera do S3 o texto original do chunk e retorna uma estrutura com:

```python
{
    "chunk_id": 22,
    "distance": 0.4120,
    "source": "ciencia_de_dados.pdf",
    "text": "..."
}
```

Como a busca usa cosine distance, valores menores de `distance` representam resultados semanticamente mais próximos da consulta.

## Como funciona a geração via Groq

O `generator.py` constrói um prompt que obriga o modelo a:

- usar somente os chunks recuperados como base factual;
- criar uma questão nova, sem copiar uma questão de referência;
- seguir o formato CEBRASPE de julgamento Certo/Errado;
- informar gabarito, explicação e os chunks utilizados.

O `llm_client.py` carrega `GROQ_API_KEY` e `LLM_MODEL` do ambiente e envia o prompt para a Groq API. Por fim, `rag.py` conecta as três etapas: recuperação, construção do prompt e geração.

## Exemplo de entrada e saída

**Tema:** avaliação de modelo

**Resultado:**

```text
Questão: A biblioteca scikit-learn não fornece ferramentas para seleção e avaliação de modelos.
Gabarito: Errado
Explicação: Segundo o contexto recuperado, o scikit-learn fornece ferramentas utilizadas no ajuste, pré-processamento, seleção e avaliação de modelos.
Chunks utilizados: 22
```

## Instalação e execução

### 1. Criar e ativar um ambiente virtual

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Em Linux ou macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

### 3. Configurar as variáveis de ambiente

Crie um arquivo `.env` na raiz do projeto. Use valores de exemplo e nunca versione credenciais reais:

```env
AWS_REGION=sa-east-1
S3_BUCKET=meu-bucket-de-conhecimento
S3_VECTOR_BUCKET=meu-bucket-de-vetores
S3_VECTOR_INDEX=indice-ciencia-de-dados
PDF_KEY=exams/petrobras/ciencia_de_dados.pdf
GROQ_API_KEY=gsk_exemplo_substitua_por_uma_chave_valida
LLM_MODEL=openai/gpt-oss-20b
```

Também é necessário que as credenciais AWS estejam configuradas localmente, por exemplo por perfil da AWS CLI, variáveis de ambiente ou uma função IAM quando a aplicação estiver em ambiente AWS.

### 4. Executar a ingestão

Execute a partir da pasta `src`, pois os módulos usam imports locais:

```bash
cd src
python pipeline.py
```

Esse processo baixa o PDF, extrai o texto, cria chunks, gera embeddings e os envia ao S3 Vectors.

### 5. Gerar uma questão sintética

Ainda na pasta `src`:

```bash
python rag.py
```

Informe um tema quando solicitado, como `Random Forest` ou `avaliação de modelo`.

## Estado atual do projeto

- Pipeline de ingestão para PDF, chunks, embeddings e S3 Vectors implementado.
- Busca semântica de chunks relevantes implementada.
- Construtor de prompt CEBRASPE implementado.
- Cliente de geração via Groq API implementado.
- Orquestração RAG para geração de questões implementada.
- As respostas geradas ainda dependem da qualidade do PDF de referência, dos chunks recuperados e do modelo definido em `LLM_MODEL`.

## Possíveis evoluções futuras

- Adicionar testes automatizados para ingestão, retrieval e parser de respostas.
- Validar automaticamente se os chunks informados pelo LLM pertencem ao contexto recuperado.
- Adicionar filtros por prova, disciplina, tema ou edital.
- Armazenar histórico de consultas e questões geradas.
- Criar uma interface web ou API HTTP.
- Avaliar relevância dos chunks e qualidade dos itens gerados com métricas e revisão humana.
- Integrar um parser de gabarito para comparar questões de referência, sem misturá-las ao fluxo de geração enquanto a validação não estiver concluída.
