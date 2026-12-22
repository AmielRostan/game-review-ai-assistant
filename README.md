# Game Review AI Assistant

A local AI prototype for exploring video game reviews with **retrieval-augmented generation (RAG)** and **LLM tool calling**. Built with Python, LangChain, Ollama, ChromaDB, and pandas.

The project contains two independent command-line workflows:

- **Semantic review Q&A** — retrieves relevant review excerpts from a local Chroma vector store, then uses an Ollama-hosted LLM to answer questions grounded in those excerpts.
- **Rating analysis with tool calling** — uses a chat model capable of calling a Python tool to calculate average game ratings from the CSV dataset.

> **Project scope:** A learning/demo implementation of local RAG and tool use, not a production deployment. The included game titles, reviews, and ratings are synthetic demonstration data.

## Architecture

```text
                    Game reviews CSV
                           |
               +-----------+------------+
               |                        |
       Semantic Q&A (main.py)    Rating tool (agent.py)
               |                        |
        Ollama embeddings          ChatOllama model
               |                        |
           ChromaDB              Tool call decision
               |                        |
      Top-k similar reviews       rating_promedio()
               |                        |
        Prompt + LLM              pandas CSV filtering
               |                        |
       Natural-language answer    Calculated rating
```

## Tech stack

- **Python** — application and data processing
- **LangChain** — prompts, model integration, tools, and document retrieval
- **Ollama** — locally hosted language and embedding models
- **ChromaDB** — persistent vector store for review retrieval
- **pandas** — structured rating calculations

## Requirements

- Python and pip
- [Ollama](https://ollama.com/) installed and running
- Enough disk space and RAM for the models (requirements vary by model)

The current scripts reference these models:

| Use case | Ollama model |
| --- | --- |
| Review Q&A (`main.py`) | `llama3.2` |
| Tool-calling chat (`agent.py`) | `qwen2.5:7b` |
| Embeddings (`vector.py`) | `mxbai-embed-large` |

Download them:

```bash
ollama pull llama3.2
ollama pull qwen2.5:7b
ollama pull mxbai-embed-large
```

## Getting started

Clone the repository:

```bash
git clone https://github.com/AmielRostan/game-review-ai-assistant.git
cd game-review-ai-assistant
```

Create and activate a virtual environment. For **Git Bash on Windows**:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

For macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Ensure Ollama is running, then choose one workflow:

### 1. Semantic review Q&A

```bash
python main.py
```

Example question:

```text
Which game is best for someone who enjoys relaxed farming and crafting?
```

The retriever searches for similar reviews and passes the retrieved documents into the model prompt. The vector index is created locally from the CSV if its collection is empty.

### 2. Rating analysis with a tool-calling model

```bash
python agent.py
```

Example question:

```text
What is the average rating for Frostbound Odyssey?
```

The agent can request the `rating_promedio` tool, which filters reviews and computes an arithmetic mean from their `Rating` values. Questions that do not require a rating can be answered without this tool.

## Project structure

```text
.
├── agent.py                      # Tool-calling chat loop
├── main.py                       # RAG question-answering loop
├── tools.py                      # pandas-based rating tool
├── vector.py                     # Embedding and Chroma retrieval setup
├── realistic_game_retriever.csv  # Synthetic review dataset
├── requirements.txt
└── .gitignore
```

Chroma persistence files are generated at runtime and are not needed in source control.

## Implementation notes

- The RAG and tool-calling workflows are currently **separate programs**; there is no single orchestrator that combines retrieval with rating calculations.
- Both scripts run as interactive CLI applications.
- The vector store is initialized from the CSV when the collection is empty. Updating the CSV after indexing may require rebuilding the local vector collection.
- The code has not yet been accompanied by automated tests or CI.
- Outputs from generative models may be inaccurate. This is a demonstration, not a source of factual consumer review data.

## Next improvements

- [ ] Add unit tests for rating calculations and missing-game responses
- [ ] Validate and clean inconsistent dataset rows
- [ ] Improve title matching and missing-value handling
- [ ] Combine semantic retrieval and structured tools in one agent
- [ ] Add robust error handling and observability
- [ ] Add a small automated smoke test / CI workflow

## Author

Developed by [Amiel Rostan](https://github.com/AmielRostan) as a hands-on project exploring local LLM applications, retrieval, and tool use.
