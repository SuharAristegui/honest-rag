"""Web demo. Run with: streamlit run app.py"""

from pathlib import Path

import streamlit as st

from honest_rag import HonestRAG

st.set_page_config(page_title="Honest RAG", page_icon="🔎")
SAMPLE = Path(__file__).parent / "sample_docs"
EXAMPLES = [
    "How is a data class different from a namedtuple?",
    "How many spaces should I use per indentation level?",
    "Who won the 2022 World Cup?",
]


@st.cache_resource(show_spinner="Reading the documents. The first time takes a minute or two...")
def load(folder: str) -> HonestRAG:
    return HonestRAG.from_folder(folder)


with st.sidebar:
    folder = st.text_input("Documents folder", str(SAMPLE), help=".md, .rst, .txt and .pdf files")
    llm = st.text_input("Ollama model (optional)", placeholder="qwen2.5:3b")
    st.caption("Without a model, the answer is the most relevant sentence, quoted word for word.")

st.title("Honest RAG")
st.write("Ask about your documents. You get an answer with its sources, or a clear “I don't know”.")

try:
    rag = load(folder)
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()


def use_example() -> None:
    if st.session_state.example:
        st.session_state.question = st.session_state.example
        st.session_state.example = None


question = st.text_input("Question", key="question")
st.pills("Examples", EXAMPLES, key="example", on_change=use_example)

if question.strip():
    try:
        with st.spinner("Searching..."):
            answer = rag.ask(question, llm=llm.strip() or None)
    except RuntimeError as error:
        st.error(str(error))
        st.stop()
    (st.success if answer.answered else st.warning)(answer.text)
    if answer.warning:
        st.warning(answer.warning)
    st.caption(f"Confidence score {answer.confidence:.1f}. Below {rag.threshold:.1f}, the system refuses.")
    st.subheader("Sources" if answer.answered else "Closest passages found")
    for i, result in enumerate(answer.sources, 1):
        with st.expander(f"[{i}] {result.passage.citation} (score {result.score:.1f})"):
            st.text(result.passage.text)
