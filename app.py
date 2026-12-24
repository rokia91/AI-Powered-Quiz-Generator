import os
import json
import re

import fitz
import numpy as np
import streamlit as st
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Quiz Generator",
    page_icon="📝",
    layout="wide"
)

st.markdown("""
<style>
    .main {max-width: 1050px; padding-top: 2rem;}
    .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #142b45, #28617a);
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero h1 {color: white; margin-bottom: .35rem;}
    .hero p {color: #e5edf4; margin-bottom: 0;}
    .question-card {
        padding: 1rem 1.2rem;
        border: 1px solid #d9e2ec;
        border-radius: 12px;
        margin: .6rem 0 1rem 0;
    }
    div.stButton > button {border-radius: 9px;}
</style>
""", unsafe_allow_html=True)


class QuizQuestion(BaseModel):
    question_type: str
    question: str
    options: list[str] = Field(default_factory=list)
    correct_answer: str
    explanation: str = ""


class QuizOutput(BaseModel):
    questions: list[QuizQuestion]


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_pdf_text(pdf_file):
    document = fitz.open(stream=pdf_file.getvalue(), filetype="pdf")
    pages = [page.get_text("text") for page in document]
    return "\n".join(pages)


def clean_text(text):
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_chunks(text, chunk_size=1000, overlap=150):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap

    return chunks


def retrieve_relevant_chunks(chunks, query, model, top_k=4):
    chunk_embeddings = model.encode(chunks, convert_to_numpy=True)
    query_embedding = model.encode([query], convert_to_numpy=True)
    scores = cosine_similarity(query_embedding, chunk_embeddings)[0]
    best_indices = np.argsort(scores)[::-1][:min(top_k, len(chunks))]
    return [chunks[i] for i in best_indices]


def validate_quiz(data):
    quiz = QuizOutput.model_validate(data)

    for number, item in enumerate(quiz.questions, start=1):
        if item.question_type not in ["MCQ", "True/False", "Short Answer"]:
            raise ValueError(f"Question {number}: unsupported question type.")

        if not item.question.strip() or not item.correct_answer.strip():
            raise ValueError(f"Question {number}: question or answer is empty.")

        if item.question_type == "MCQ":
            if len(item.options) != 4:
                raise ValueError(f"Question {number}: an MCQ must have exactly 4 options.")
            if item.correct_answer not in item.options:
                raise ValueError(f"Question {number}: correct answer must be one of the options.")

        elif item.question_type == "True/False":
            if item.correct_answer.strip().lower() not in ["true", "false"]:
                raise ValueError(f"Question {number}: True/False answer must be True or False.")

    if not quiz.questions:
        raise ValueError("The AI returned an empty quiz.")

    return quiz


def generate_quiz(context, question_types, question_count, api_key):
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )

    prompt = f"""
You are an educational quiz generator.
Create exactly {question_count} questions using ONLY the lesson context below.
Do not use outside knowledge. If the context does not support a question, do not create it.
Selected question types: {", ".join(question_types)}
Return valid JSON only, with this exact structure:
{{
  "questions": [
    {{
      "question_type": "MCQ",
      "question": "Question text",
      "options": ["A", "B", "C", "D"],
      "correct_answer": "The exact correct option",
      "explanation": "A short explanation based on the lesson"
    }}
  ]
}}

Rules:
- Use only the selected question types.
- MCQ: provide exactly four options and set correct_answer to one option exactly.
- True/False: options must be an empty array and correct_answer must be "True" or "False".
- Short Answer: options must be an empty array; correct_answer must be a concise model answer.
- Every question must be answerable from the lesson context.
- Do not repeat the same idea in multiple questions.
- Keep the wording clear and appropriate for a student.
- Include a short explanation when possible.
- Return exactly {question_count} questions if the lesson context supports that many.
- If the context is too limited, return only the number of questions it can genuinely support.

LESSON CONTEXT:
{context}
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": "You generate accurate, source-grounded educational quizzes and follow the requested JSON structure."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        temperature=0.3
    )

    result = json.loads(response.choices[0].message.content)
    return validate_quiz(result)


def get_api_key():
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "").strip()
        except Exception:
            key = ""
    return key


st.markdown("""
<div class="hero">
    <h1>📝 AI-Powered Quiz Generator</h1>
    <p>Turn your lesson notes into focused practice questions.</p>
</div>
""", unsafe_allow_html=True)

st.write("Upload an English lesson PDF or paste your notes, choose the question types, and generate a quiz grounded in your material.")

with st.sidebar:
    st.header("Quiz Settings")
    question_types = st.multiselect(
        "Question types",
        ["MCQ", "True/False", "Short Answer"],
        default=["MCQ", "True/False", "Short Answer"]
    )
    question_count = st.slider("Number of questions", min_value=3, max_value=15, value=6)
    st.caption("Questions are generated from the lesson material you provide.")

pdf_file = st.file_uploader("Upload lesson PDF", type=["pdf"])
lesson_text = st.text_area(
    "Or paste your lesson notes here",
    height=220,
    placeholder="Paste the lesson text..."
)

if pdf_file and lesson_text.strip():
    st.info("Both inputs are available. The application will use the uploaded PDF.")

if st.button("Generate Quiz", type="primary", use_container_width=True):
    if not pdf_file and not lesson_text.strip():
        st.error("Please upload a PDF or paste your lesson notes first.")
    elif not question_types:
        st.error("Please select at least one question type.")
    else:
        with st.spinner("Preparing your lesson and generating questions..."):
            try:
                if pdf_file:
                    raw_text = extract_pdf_text(pdf_file)
                else:
                    raw_text = lesson_text

                prepared_text = clean_text(raw_text)

                if len(prepared_text.split()) < 40:
                    st.error("There is not enough readable text. Please use a text-based PDF or provide more lesson content.")
                    st.stop()

                chunks = split_into_chunks(prepared_text)
                embedding_model = load_embedding_model()

                search_query = (
                    "Find the most useful lesson passages for creating "
                    + ", ".join(question_types)
                    + " questions. Lesson content: " + prepared_text[:1500]
                )
                relevant_chunks = retrieve_relevant_chunks(
                    chunks, search_query, embedding_model, top_k=5
                )
                context = "\n\n---\n\n".join(relevant_chunks)

                api_key = get_api_key()
                if not api_key:
                    st.error("Groq API key not found. Add GROQ_API_KEY to .streamlit/secrets.toml or set it as an environment variable.")
                    st.stop()

                quiz = generate_quiz(
                    context, question_types, question_count, api_key
                )

                st.session_state["quiz"] = [item.model_dump() for item in quiz.questions]
                st.session_state["quiz_source"] = "PDF" if pdf_file else "Pasted text"
                st.session_state["quiz_context"] = context

            except ValidationError as error:
                st.error("The generated response did not match the required quiz structure.")
                st.code(str(error))
            except Exception as error:
                st.error("Something went wrong while preparing or generating the quiz.")
                st.caption(str(error))

if "quiz" in st.session_state:
    st.divider()
    st.subheader("Your Quiz")
    st.caption(
        f"Source: {st.session_state.get('quiz_source', 'Lesson material')} · "
        f"{len(st.session_state['quiz'])} questions"
    )

    # Keep track of the current attempt so users can try again.
    if "quiz_attempt" not in st.session_state:
        st.session_state["quiz_attempt"] = 1
    if "quiz_submitted" not in st.session_state:
        st.session_state["quiz_submitted"] = False
    if "user_answers" not in st.session_state:
        st.session_state["user_answers"] = {}

    attempt = st.session_state["quiz_attempt"]
    user_answers = {}

    for index, question in enumerate(st.session_state["quiz"], start=1):
        answer_key = f"answer_{attempt}_{index}"

        with st.container(border=True):
            st.markdown(
                f"**Question {index} · {question['question_type']}**"
            )
            st.write(question["question"])

            if question["question_type"] == "MCQ":
                selected_answer = st.radio(
                    "Choose one answer:",
                    question["options"],
                    index=None,
                    key=answer_key,
                    disabled=st.session_state["quiz_submitted"]
                )

            elif question["question_type"] == "True/False":
                selected_answer = st.radio(
                    "Choose True or False:",
                    ["True", "False"],
                    index=None,
                    key=answer_key,
                    disabled=st.session_state["quiz_submitted"]
                )

            else:
                selected_answer = st.text_input(
                    "Write your answer:",
                    key=answer_key,
                    disabled=st.session_state["quiz_submitted"]
                )

            user_answers[index - 1] = selected_answer or ""

    if not st.session_state["quiz_submitted"]:
        if st.button("Submit Quiz", type="primary", use_container_width=True):
            st.session_state["user_answers"] = user_answers
            st.session_state["quiz_submitted"] = True
            st.rerun()

    else:
        quiz_questions = st.session_state["quiz"]
        saved_answers = st.session_state["user_answers"]
        score = 0

        for index, question in enumerate(quiz_questions):
            user_answer = saved_answers.get(index, "").strip()
            correct_answer = question["correct_answer"].strip()

            # Compare without case or extra spaces. For short answers,
            # punctuation is ignored too, but the wording must still match.
            normalize = lambda value: re.sub(
                r"[^a-z0-9]+", "", value.lower()
            )
            is_correct = (
                normalize(user_answer) == normalize(correct_answer)
                and bool(user_answer)
            )

            if is_correct:
                score += 1

        total = len(quiz_questions)
        percentage = round((score / total) * 100) if total else 0

        st.divider()
        st.subheader("Your Result")
        st.metric("Your Score", f"{score} / {total}")
        st.progress(percentage / 100)
        st.write(f"**Percentage: {percentage}%**")

        if score == total:
            st.success("Excellent! You answered all questions correctly.")
        elif score >= total / 2:
            st.info("Good work! Review the questions you missed.")
        else:
            st.warning("Keep practicing. Review the correct answers below.")

        st.subheader("Answer Review")

        for index, question in enumerate(quiz_questions):
            user_answer = saved_answers.get(index, "").strip()
            correct_answer = question["correct_answer"].strip()

            normalize = lambda value: re.sub(
                r"[^a-z0-9]+", "", value.lower()
            )
            is_correct = (
                normalize(user_answer) == normalize(correct_answer)
                and bool(user_answer)
            )

            with st.container(border=True):
                st.markdown(
                    f"**Question {index + 1} · {question['question_type']}**"
                )
                st.write(question["question"])

                if is_correct:
                    st.success("Correct")
                else:
                    st.error("Incorrect" if user_answer else "Not answered")

                st.write(
                    f"**Your answer:** {user_answer if user_answer else 'No answer'}"
                )
                st.write(f"**Correct answer:** {correct_answer}")

                if question.get("explanation"):
                    st.write(f"**Explanation:** {question['explanation']}")

        st.caption(
            "Note: Short-answer questions are checked by matching the written "
            "answer with the model answer (ignoring capitalization, spaces, "
            "and punctuation). A correct answer with different wording may "
            "be marked incorrect."
        )

        if st.button("Try Again", use_container_width=True):
            st.session_state["quiz_attempt"] += 1
            st.session_state["quiz_submitted"] = False
            st.session_state["user_answers"] = {}
            st.rerun()

    with st.expander("View retrieved lesson context (RAG)"):
        st.write(st.session_state.get("quiz_context", ""))

    quiz_text = ""
    for index, question in enumerate(st.session_state["quiz"], start=1):
        quiz_text += (
            f"{index}. [{question['question_type']}] "
            f"{question['question']}\n"
        )
        for option_index, option in enumerate(question["options"]):
            quiz_text += f"   {chr(65 + option_index)}. {option}\n"
        quiz_text += f"   Answer: {question['correct_answer']}\n"
        if question.get("explanation"):
            quiz_text += f"   Explanation: {question['explanation']}\n"
        quiz_text += "\n"

    st.download_button(
        "Download Quiz as TXT",
        data=quiz_text,
        file_name="generated_quiz.txt",
        mime="text/plain"
    )

st.divider()
