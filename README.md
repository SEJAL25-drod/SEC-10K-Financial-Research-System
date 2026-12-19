# Financial Research Agent — SEC 10-K Filings

An experimental LLM-powered financial research system designed to retrieve, analyze, and generate evidence-supported answers from company financial statements and narrative disclosures in SEC Form 10-K filings.

The system combines hybrid information retrieval, financial document processing, LangGraph workflow orchestration, and evidence-validation mechanisms to investigate numerical financial questions, multi-company comparisons, multi-year trends, and qualitative business disclosures.

**Project status:** Functional research prototype under active development. The core retrieval and answer-generation workflow has been implemented, while answer reliability, evaluation coverage, and failure handling continue to be improved.

---

## 1. Project Motivation

SEC Form 10-K filings contain extensive financial statements, management discussions, business disclosures, and risk factors. Extracting relevant information across companies and fiscal years requires more than retrieving semantically similar text.

The objective of this project is to explore how an LLM-powered financial research system can:

- Retrieve relevant financial and narrative evidence from SEC filings.
- Handle questions involving multiple companies and reporting periods.
- Work with both structured financial information and unstructured disclosures.
- Generate answers grounded in retrieved filing evidence.
- Validate numerical claims, citations, and answer completeness.
- Recognize unsupported requests instead of answering beyond the available filing corpus.

The project focuses on the engineering challenges involved in combining financial document retrieval, evidence construction, LLM generation, and validation into a single research workflow.

It is an experimental research system, not a production-ready financial analysis tool.

---

## 2. Research Capabilities

The evaluation suite contains 64 questions designed to investigate different financial research tasks.

| Question category | Research objective |
|---|---|
| Numerical analysis | Retrieve metrics such as revenue, net income, operating cash flow, total assets, and R&D expenses. |
| Multi-company comparisons | Compare financial metrics and disclosures across companies. |
| Multi-year analysis | Examine changes in financial performance and business activities across fiscal years. |
| Narrative analysis | Investigate revenue drivers, working capital, competitive advantages, acquisitions, AI strategies, and business risks. |
| Cross-company research | Identify common themes and differences across company disclosures. |
| Unsupported-scope handling | Recognize questions requiring information outside the available 10-K corpus. |

These categories represent the intended research scope being tested. The system does not yet answer every category consistently.

---

## 3. System Architecture

The system is organized into two connected workflows:

1. **Offline filing preparation:** Transforms SEC filings into searchable representations.
2. **Online query processing:** Retrieves relevant evidence and generates answers to financial research questions.

### A. Offline Filing Preparation

The offline pipeline transforms SEC filing data into searchable representations.

1. **Filing ingestion and parsing:** Process SEC filing data and prepare source documents.
2. **Content extraction:** Extract narrative sections, tables, and financial statements.
3. **Specialized chunking:** Separate narrative, table, and financial content into searchable chunks.
4. **Embedding generation:** Generate dense vector representations using Sentence Transformers.
5. **Vector indexing:** Build a FAISS index for semantic retrieval.
6. **Lexical indexing:** Prepare a BM25 corpus for keyword-based retrieval.
7. **Corpus metadata and manifest generation:** Maintain metadata and an inventory of the prepared retrieval corpus.

**Embedding model:** `BAAI/bge-base-en-v1.5`

### B. Query Processing and Answer Generation

A research question is processed through a predefined LangGraph workflow.

1. **Query interpretation:** Identify companies, fiscal years, intent, and research requirements.
2. **Dense retrieval:** Retrieve semantically relevant chunks using FAISS.
3. **Lexical retrieval:** Retrieve keyword-relevant chunks using BM25.
4. **Hybrid fusion:** Combine retrieval results using Reciprocal Rank Fusion (RRF).
5. **Hybrid reranking:** Apply custom reranking to prioritize relevant evidence.
6. **Context construction:** Assemble selected evidence while considering relevance, coverage, and token budgets.
7. **Evidence validation:** Check whether the retrieved evidence supports the requested research requirements.
8. **Answer generation:** Generate structured responses using the Groq API.
9. **Numerical grounding:** Validate generated financial figures against retrieved evidence.
10. **Citation validation:** Check evidence attribution and citation requirements.
11. **Completeness validation:** Check whether the generated answer addresses the requested requirements.
12. **Bounded citation repair:** Apply a limited citation-repair attempt when applicable.

LangGraph orchestrates the workflow, including conditional paths for validation failures and insufficient evidence.

The validation stages are intended to reduce unsupported or incomplete answers. They do not guarantee that every generated answer is factually correct or that every valid answer will pass validation.

![Financial Research System Architecture](assets/Financial Research Agent Architecture.png)

---

## 4. Retrieval Approach

The retrieval pipeline combines semantic and lexical search to address different types of financial research queries.

### Dense Retrieval — FAISS

Dense retrieval uses embeddings generated by `BAAI/bge-base-en-v1.5` to identify semantically related filing content.

This is useful when a question uses different wording from the original disclosure but refers to the same underlying concept.

### Lexical Retrieval — BM25

BM25 retrieves content based on keyword relevance.

It is useful for exact financial terminology, company-specific language, accounting terms, and other important phrases that may not be adequately captured by semantic similarity alone.

### Hybrid Fusion — Reciprocal Rank Fusion

The FAISS and BM25 retrieval results are combined using Reciprocal Rank Fusion.

RRF uses the ranking positions of documents across retrieval systems to produce a combined ranking.

### Custom Hybrid Reranking

The fused candidates are passed through a custom reranking stage to refine their ordering before context construction.

### Context Construction

The context-building stage selects evidence for the answer-generation process while considering relevance, research coverage, and token-budget constraints.

The retrieval stages are implemented as part of the research workflow. Their effectiveness has not yet been established through a completed, independent retrieval benchmark.

---

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Workflow orchestration | LangGraph |
| LLM inference | Groq API |
| Embedding framework | Sentence Transformers |
| Embedding model | BAAI/bge-base-en-v1.5 |
| Vector indexing | FAISS |
| Keyword retrieval | BM25 |
| Retrieval fusion | Reciprocal Rank Fusion |
| Data processing | Pandas, NumPy |
| SEC filing processing | edgartools |
| Document processing | BeautifulSoup, lxml |
| Configuration and validation | Pydantic, python-dotenv |
| Testing | Pytest |

---

## 6. Evaluation

The system is evaluated against a 64-question research suite covering numerical, qualitative, comparative, multi-year, and unsupported-scope questions.

### Current Execution Results

The uploaded execution log contains 61 recorded question executions from the 64-question evaluation suite.

| Execution outcome | Questions |
|---|---:|
| Completed executions | 20 |
| Generated answers rejected by requirement-completeness validation | 8 |
| Unsupported-scope responses | 4 |
| Execution failures | 29 |
| **Total recorded executions** | **61** |

The 29 execution failures consist of:

| Failure type | Questions |
|---|---:|
| AnswerGenerationError | 24 |
| AnswerOutputValidationError | 5 |
| **Total** | **29** |

Three questions (`NUM-002`, `NUM-005`, and `RND-006`) do not have corresponding records in the uploaded execution log.

These figures describe execution outcomes, not independently verified answer accuracy.

### What the Results Demonstrate

The completed execution records include examples of the system generating:

- Individual financial metrics, such as Apple's FY2023 net income.
- Multi-company numerical comparisons, such as net income across Apple, Microsoft, and Alphabet.
- Comparisons of research and development spending.
- Narrative analysis of climate-related risks and competitive advantages.
- Cross-company analysis of artificial intelligence strategies and regulatory risks.

The execution log also shows that unsupported-scope questions were handled separately rather than being treated as ordinary answer-generation requests.

These examples demonstrate that the workflow can process different types of financial research questions. However, successful execution alone does not establish that every generated claim is factually correct.

### Evaluation Framework

The evaluation process includes components for:

- Question datasets and ground-truth management.
- Answer scoring.
- Requirement-completeness evaluation.
- Result serialization and reporting.

Retrieval quality has not yet been independently benchmarked. A dedicated retrieval evaluation is planned as future work.

---

## 7. Engineering Challenges

Developing the system exposed several practical challenges involved in building retrieval-based financial research applications.

### 1. Completeness-Validation False Negatives

A Microsoft R&D answer was rejected because the generated response did not explicitly mention the company name, even though the retrieved evidence identified Microsoft.

This exposed a limitation in how the completeness-validation logic interprets company references in generated answers.

### 2. Unicode Normalization

Non-breaking hyphens and other Unicode characters caused text-matching inconsistencies between generated content and validation logic.

### 3. Query Classification Errors

A regex-based query classifier interpreted the phrase `cloud-computing` as a calculation-related request.

This demonstrated the limitations of relying on pattern-based classification for financial research questions.

### 4. Context and Token-Budget Constraints

Large evidence contexts exceeded the configured prompt-token budget, resulting in answer-generation failures.

This highlighted the importance of context selection, evidence prioritization, and token-budget management.

### 5. Numerical and Citation Validation

Generated financial amounts and claims must be supported by the retrieved filing evidence. The execution log includes cases where answer-output validation rejected generated content because the financial amount or evidence attribution did not satisfy validation requirements.

These issues demonstrate that retrieving relevant information is only one part of building a reliable financial research system.

---

## 8. Current Limitations

The current implementation has several limitations:

- The system does not successfully answer every supported research question.
- Narrative and complex multi-company questions remain challenging.
- Context-size constraints can prevent answer generation.
- Validation rules can reject answers that contain relevant evidence.
- Retrieval relevance does not always translate into complete answers.
- Financial table extraction and metadata quality affect downstream performance.
- Retrieval quality has not yet been independently benchmarked.
- The current evaluation covers a finite question set and should not be generalized to all SEC filings or financial research tasks.
- The complete workflow requires locally prepared filing data, generated retrieval artifacts, and API configuration.

These limitations are part of the current development and evaluation process.

---

## 9. Running the Project

### Prerequisites

- Python
- Groq API key
- Required SEC filing data and locally generated retrieval artifacts

### Clone the Repository

```bash
git clone https://github.com/SEJAL25-drod/SEC-10K-Financial-Research-System.git

cd SEC-10K-Financial-Research-System
```

### Create and Activate a Virtual Environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a local `.env` file using `.env.example` as a template.

Example:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit actual API credentials.

### Prepare the Filing Data

The required SEC filing data must be prepared locally in the expected `sec_data` directory.

### Build the Retrieval Corpus

Check the available command-line options:

```bash
python -m scripts.chunking --help
```

To build the corpus from existing extraction outputs:

```bash
python -m scripts.chunking --skip-extraction
```

The generated retrieval artifacts are stored under `vector_index` by default.

**Setup note:** SEC filing data and generated FAISS artifacts are not included in the public repository. A complete fresh setup requires these inputs to be prepared locally. The commands above describe the corpus-building workflow; they do not imply that all external data and artifacts are bundled with the repository.

### Run the Research Agent

After preparing the filing data, building the retrieval corpus, and configuring the Groq API key, launch the research agent from the project root:

```powershell
python -m scripts.run_agent
```

The agent runs through the command-line interface and processes research questions using the predefined LangGraph workflow.

Example research questions:

```text
What was Apple's net income in FY2023?

Compare the FY2023 net income of Apple, Microsoft, and Alphabet.

How has Microsoft's R&D expenditure changed across the available fiscal years?

What are the major risk factors discussed in Apple's 10-K filing?

Compare the AI strategies discussed in Microsoft and Alphabet's 10-K filings.
```

The submitted questions are processed through the retrieval, context construction, answer generation, and validation stages. The resulting output depends on the available filing data and retrieved evidence.

---

## 10. Future Work

Current development priorities include:

- Improving context selection and token-budget management.
- Refining query classification and interpretation.
- Reducing false negatives in completeness validation.
- Improving numerical grounding and citation reliability.
- Investigating answer-generation failures.
- Improving narrative and cross-company retrieval.
- Independently evaluating retrieval quality.
- Expanding and consolidating the evaluation process.
- Improving reproducibility and automated testing.

---

## 11. Project Status and Disclaimer

This project is an ongoing exploration of financial information retrieval and LLM-based research systems.

The core backend workflow has been implemented and tested against a research question suite. Current development is focused on improving retrieval quality, context construction, answer reliability, evidence grounding, and evaluation.

The project currently operates through a command-line interface. Frontend development has been deferred while backend correctness and reliability are being investigated.

Generated responses may contain errors, omissions, or incomplete interpretations of financial disclosures. Important figures and conclusions should always be verified against the original SEC filings.
