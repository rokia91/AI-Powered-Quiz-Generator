# AI-Powered Quiz Generator from Lesson Notes

A Streamlit MVP for turning English lesson notes into source-grounded practice questions.

## Features

- Upload a text-based PDF or paste lesson notes.
- Extract PDF text with PyMuPDF.
- Clean and split lesson content into overlapping chunks.
- Create semantic embeddings with `all-MiniLM-L6-v2`.
- Retrieve relevant chunks using cosine similarity (RAG).
- Generate MCQ, True/False, and Short Answer questions with the OpenAI API.
- Validate the returned structure with Pydantic.
- Review answers and explanations, inspect retrieved context, and download the quiz as TXT.

## 1. Requirements

- Python 3.10 or newer.
- Internet connection for downloading the embedding model and calling the OpenAI API.
- An OpenAI API key.

## 2. Install

Open this folder in VS Code, then run these commands in the terminal:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

Install the libraries:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Add the API key

Create a file named `secrets.toml` inside the `.streamlit` folder. Copy the content from `secrets.toml.example` and replace the example value:

```toml
OPENAI_API_KEY = "YOUR_REAL_API_KEY"
```

Keep `secrets.toml` private. It is already included in `.gitignore`.

Alternatively, set an environment variable named `OPENAI_API_KEY`.

## 4. Run

```bash
streamlit run app.py
```

Streamlit will open the application in your browser.

## 5. How the workflow works

1. **Input:** The student uploads a PDF or pastes lesson text.
2. **Extraction:** PyMuPDF extracts text from each PDF page.
3. **Cleaning:** Extra spaces and excessive blank lines are removed.
4. **Chunking:** The text is split into overlapping chunks.
5. **Embeddings:** Sentence Transformers converts chunks into vectors.
6. **Retrieval:** Cosine similarity ranks chunks against the quiz-generation query; the top five are selected.
7. **Generation:** The selected context is sent to the OpenAI model with instructions for the chosen question types.
8. **Validation:** Pydantic checks the returned structure and additional checks verify question types and answer/option consistency.
9. **Review:** Streamlit displays questions, answers, explanations, and the retrieved context.

## Important limitations

- The MVP supports English, text-based PDFs. Scanned PDFs may not contain extractable text; OCR is not included.
- The embedding model is downloaded the first time it is used.
- The first generation may take longer because the embedding model must load.
- RAG improves grounding but does not guarantee that every generated question is correct. Review the answers against the original notes.
- The app uses temporary Streamlit session state; it does not provide accounts, a database, or permanent quiz history.
- OpenAI API usage may incur charges. Keep the API key private.
