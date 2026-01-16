from dotenv import load_dotenv
import streamlit as st
import os
from langchain_groq import ChatGroq

from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


#GROQ_API_KEY=" "

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"  # faster
    )

@st.cache_resource
def load_llm():
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables")
    llm= ChatGroq(
                    api_key=groq_api_key,
                    model="llama-3.3-70b-versatile",
                    temperature=0.8
                    )
    return llm

@st.cache_resource
def build_vectorstore(chunks):
    embeddings = load_embeddings()
    return FAISS.from_texts(chunks, embeddings)


def main():
    load_dotenv()
    st.set_page_config(page_title="Reimagine the Story")
    st.header("Story Rewriter")

    pdf = st.file_uploader("Upload a story PDF", type="pdf")

    if pdf is None:
        st.stop()

    # ---------- PDF EXTRACTION ----------
    pdf_reader = PdfReader(pdf)
    full_text = ""
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            full_text += page_text + "\n"

    # ---------- CHUNKING ----------
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(full_text)

    # ---------- VECTOR STORE ----------
    knowledge_base = build_vectorstore(chunks)

    # ---------- USER INPUT ----------
    reimagined_story_plot = st.text_input(
        "Describe how you want to reimagine the narrative",
        placeholder="e.g. Time travel to past"
    )

    if not reimagined_story_plot:
         st.stop()

    # ---------- RETRIEVAL ----------
    task= "Write a precise summary of the narrative"
    retrieved_docs = knowledge_base.similarity_search(
        task,
        k=6
    )

    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    print(context)

    # ---------- PROMPT ----------

    llm = load_llm()

    #summary = llm.invoke(f"Summarize the following narrative concisely:\n\n{context}")

    prompt_template = f"""
                        You are a professional narrative rewriter.

                        Below are ORIGINAL SCENES and summary from a narrative.
                        You MUST preserve all plot events, outcomes, and character actions.
                        Do NOT remove or change iconic moments.

                        ORIGINAL SCENES:
                        {context}

                        Rewrite the above scenes according to this instruction:
                        {reimagined_story_plot}

                        Rules:
                        - Preserve all plot events
                        - Preserve character relationships
                        - Keep the logic sane
                        - Change only style, tone, setting, or narration if requested
                        """
  
    with st.spinner("Reimagining story..."):
        response = llm.invoke(prompt_template)

    st.subheader("Reimagined Story")
    st.write(response.content)


if __name__ == "__main__":
    main()
