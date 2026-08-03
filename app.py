# ==============================================================================
# 2. IMPORTS & CONFIGURATION (STREAMLIT)
# ==============================================================================

import os
import re
import time
import warnings
import tempfile
import streamlit as st
import fitz  # PyMuPDF
import arxiv

from typing import Dict, List

from duckduckgo_search import DDGS

from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

warnings.filterwarnings("ignore")

# ==============================================================================
# PAGE CONFIG
# ==============================================================================

st.set_page_config(
    page_title="PragyanAI Academic Paper RAG Engine",
    page_icon="📚",
    layout="wide"
)

# ==============================================================================
# LOAD API KEYS
# ==============================================================================

try:
    DEFAULT_GROQ_KEY = st.secrets["GROQ_BEC_API_KEY"]
except Exception:
    DEFAULT_GROQ_KEY = os.getenv("GROQ_BEC_API_KEY", "")

try:
    DEFAULT_SERPAPI_KEY = st.secrets["SERPAPI_API_KEY"]
except Exception:
    DEFAULT_SERPAPI_KEY = os.getenv("SERPAPI_API_KEY", "")

st.sidebar.success(
    f"Groq Key Loaded: {bool(DEFAULT_GROQ_KEY)}"
)

# ==============================================================================
# 3. SECTION PARSER MODULE
# ==============================================================================

SECTION_PATTERNS = {
    "Abstract": re.compile(r"^(abstract)", re.IGNORECASE),
    "Introduction": re.compile(r"^(1\.?\s*introduction|introduction)", re.IGNORECASE),
    "Related Work": re.compile(r"^(\d\.?\s*related work|background)", re.IGNORECASE),
    "Methodology": re.compile(r"^(\d\.?\s*methodology|proposed method|system model|architecture)", re.IGNORECASE),
    "Results": re.compile(r"^(\d\.?\s*experiments|results|evaluation)", re.IGNORECASE),
    "Discussion & Gaps": re.compile(r"^(\d\.?\s*discussion|limitations|threats to validity)", re.IGNORECASE),
    "Conclusion": re.compile(r"^(\d\.?\s*conclusion|future work)", re.IGNORECASE),
}


def extract_structured_sections(pdf_path: str) -> Dict[str, str]:

    doc = fitz.open(pdf_path)

    text = "\n".join(page.get_text() for page in doc)

    lines = text.split("\n")

    sections = {
        "Abstract": "",
        "Introduction": "",
        "Related Work": "",
        "Methodology": "",
        "Results": "",
        "Discussion & Gaps": "",
        "Conclusion": "",
        "Other": ""
    }

    current_section = "Abstract"

    for line in lines:

        clean_line = line.strip()

        matched = False

        for sec_name, pattern in SECTION_PATTERNS.items():

            if pattern.match(clean_line) and len(clean_line) < 60:
                current_section = sec_name
                matched = True
                break

        if not matched:
            sections[current_section] += line + "\n"

    return {
        k: v.strip()
        for k, v in sections.items()
        if len(v.strip()) > 50
    }

# ==============================================================================
# 4. EXTERNAL SEARCH MODULE
# ==============================================================================

def search_arxiv_papers(query: str, max_results: int = 3):

    client = arxiv.Client(
        page_size=10,
        delay_seconds=3,
        num_retries=3
    )

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    results = []

    try:

        for paper in client.results(search):

            results.append({
                "title": paper.title,
                "summary": paper.summary[:300].replace("\n", " ") + "...",
                "url": paper.pdf_url,
                "published": str(paper.published.date())
            })

            time.sleep(1)

    except Exception as e:
        st.warning(f"arXiv Error: {e}")

    return results


def search_similar_online_papers(query: str):

    results = []

    try:

        with DDGS() as ddgs:

            search_query = (
                f"site:arxiv.org OR site:openreview.net {query} paper"
            )

            for r in ddgs.text(search_query, max_results=3):

                results.append({
                    "title": r.get("title", "Untitled"),
                    "link": r.get("href", "#"),
                    "snippet": r.get("body", "")
                })

    except Exception as e:
        st.warning(f"DuckDuckGo Error: {e}")

    return results


def explore_external_papers(topic):

    arxiv_res = search_arxiv_papers(topic)

    web_res = search_similar_online_papers(topic)

    output = "## Relevant arXiv Papers\n\n"

    if arxiv_res:

        for p in arxiv_res:

            output += (
                f"### {p['title']}\n"
                f"Published: {p['published']}\n\n"
                f"{p['summary']}\n\n"
                f"{p['url']}\n\n"
            )

    else:

        output += "No arXiv papers found.\n\n"

    output += "\n## Related Web Papers\n\n"

    if web_res:

        for w in web_res:

            output += (
                f"### {w['title']}\n"
                f"{w['snippet']}\n\n"
                f"{w['link']}\n\n"
            )

    else:

        output += "No web papers found."

    return output
  
#
        if paper_name not in self.parsed_papers:
            return "Paper not found."
        output = []
        sections = self.parsed_papers[paper_name]
        for sec in target_sections:
            if sec in sections:
                output.append(f"### {sec}\n{sections[sec]}") 5. RAG & GROQ ENGINE
# ==============================================================================
class PaperAnalysisRAG:
    def __init__(self, groq_bec_api_key: str):
        self.llm = ChatGroq(
            groq_bec_api_key=groq_bec_api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0.2
        )
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = None
        self.parsed_papers = {}

    def ingest_papers(self, paper_dict: Dict[str, Dict[str, str]]):
        self.parsed_papers = paper_dict
        documents = []
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

        for paper_name, sections in paper_dict.items():
            for section_name, content in sections.items():
                chunks = splitter.split_text(content)
                for chunk in chunks:
                    documents.append(
                        Document(
                            page_content=chunk,
                            metadata={"paper": paper_name, "section": section_name}
                        )
                    )
        self.vector_store = FAISS.from_documents(documents, self.embeddings)

    def extract_specific_sections(self, paper_name: str, target_sections: List[str]) -> str:
            else:
                output.append(f"### {sec}\n*Section not explicitly identified in paper.*")
        return "\n\n".join(output)

    def generate_comparative_matrix(self, target_aspect: str) -> str:
        context_blocks = []
        for paper, sections in self.parsed_papers.items():
            context_blocks.append(f"--- PAPER: {paper} ---")
            for sec_name, content in sections.items():
                context_blocks.append(f"[{sec_name}]: {content[:800]}...")

        full_context = "\n".join(context_blocks)
        prompt = f"""You are an expert research reviewer. Compare all provided papers based on: **{target_aspect}**.\n\nProvide a detailed comparison table in Markdown with columns:\n| Paper Name | Key Approach / Methodology | Dataset / Evaluation | Main Findings | Identified Limitations |\n\nFollowed by 3 key comparative bullet points.\n\nPAPER CONTEXT:\n{full_context[:12000]}\n"""
        return self.llm.invoke(prompt).content

    def identify_research_gaps(self) -> str:
        context = []
        for paper, sections in self.parsed_papers.items():
            gaps_content = sections.get("Discussion & Gaps", "") + " " + sections.get("Conclusion", "") + " " + sections.get("Methodology", "")
            context.append(f"Paper ({paper}):\n{gaps_content[:2000]}")

        prompt = f"""Synthesize the provided papers to discover open research gaps and future directions.\n\nStructure your analysis into:\n1. **Common Assumptions & Shortcomings** across the literature.\n2. **Unaddressed Edge Cases / Evaluation Gaps**.\n3. **3 Concrete Proposals for Novel Research** building on these gaps.\n\nPapers Summary:\n{"\n---\n".join(context)}\n"""
        return self.llm.invoke(prompt).content

    def query_rag(self, query: str, selected_section: str = "All") -> str:
        if not self.vector_store:
            return "Please upload papers first."

        filter_dict = None if selected_section == "All" else {"section": selected_section}
        docs = self.vector_store.similarity_search(query, k=4, filter=filter_dict)
        retrieved_text = "\n\n".join([f"[Source: {d.metadata['paper']} | Section: {d.metadata['section']}]\n{d.page_content}" for d in docs])

        prompt = f"""Answer the question accurately using ONLY the provided excerpts from research papers.
Provided Context:
{retrieved_text}

Question: {query}
If the context does not contain enough information, state that you cannot answer the question based on the provided information. Do not make up answers.

Answer:"""
        return self.llm.invoke(prompt).content
# ==============================================================================
# ==============================================================================
# 6. STREAMLIT HANDLERS
# ==============================================================================

import tempfile
import streamlit as st

if "rag_system" not in st.session_state:
    st.session_state.rag_system = None

if "paper_list" not in st.session_state:
    st.session_state.paper_list = []


def initialize_rag(files, api_key):

    if not api_key:
        st.error("⚠️ Please enter a valid Groq API Key.")
        return

    if not files:
        st.error("⚠️ Please upload at least one PDF.")
        return

    rag = PaperAnalysisRAG(groq_api_key=api_key)

    parsed_all = {}

    for uploaded_file in files:

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        paper_name = uploaded_file.name

        sections = extract_structured_sections(pdf_path)

        parsed_all[paper_name] = sections

    rag.ingest_papers(parsed_all)

    st.session_state.rag_system = rag
    st.session_state.paper_list = list(parsed_all.keys())

    st.success(f"✅ Processed {len(files)} paper(s).")


# ==============================================================================
# 7. STREAMLIT UI
# ==============================================================================

st.title("📚 PragyanAI Academic Paper RAG Engine")

api_key = st.text_input(
    "Groq API Key",
    type="password",
    value=DEFAULT_GROQ_KEY
)

uploaded_files = st.file_uploader(
    "Upload PDF Papers",
    type="pdf",
    accept_multiple_files=True
)

if st.button("🚀 Ingest Papers"):
    initialize_rag(uploaded_files, api_key)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Extract Sections",
    "Comparative Analysis",
    "Research Gap Finder",
    "Deep Q&A",
    "Discover Papers"
])

# ==============================================================================
# TAB 1
# ==============================================================================

with tab1:

    if st.session_state.rag_system:

        paper = st.selectbox(
            "Select Paper",
            st.session_state.paper_list
        )

        selected_sections = st.multiselect(
            "Sections",
            [
                "Abstract",
                "Introduction",
                "Related Work",
                "Methodology",
                "Results",
                "Discussion & Gaps",
                "Conclusion"
            ],
            default=["Abstract", "Methodology", "Results"]
        )

        if st.button("Extract Sections"):

            result = st.session_state.rag_system.extract_specific_sections(
                paper,
                selected_sections
            )

            st.markdown(result)

# ==============================================================================
# TAB 2
# ==============================================================================

with tab2:

    if st.session_state.rag_system:

        aspect = st.text_input(
            "Comparison Focus",
            "Methodology, Datasets, Models, and Results"
        )

        if st.button("Generate Comparison"):

            result = st.session_state.rag_system.generate_comparative_matrix(
                aspect
            )

            st.markdown(result)

# ==============================================================================
# TAB 3
# ==============================================================================

with tab3:

    if st.session_state.rag_system:

        if st.button("Research Gap Analysis"):

            result = st.session_state.rag_system.identify_research_gaps()

            st.markdown(result)

# ==============================================================================
# TAB 4
# ==============================================================================

with tab4:

    if st.session_state.rag_system:

        question = st.text_input(
            "Ask a Question"
        )

        section_filter = st.selectbox(
            "Section Filter",
            [
                "All",
                "Abstract",
                "Introduction",
                "Methodology",
                "Results",
                "Discussion & Gaps"
            ]
        )

        if st.button("Ask"):

            answer = st.session_state.rag_system.query_rag(
                question,
                section_filter
            )

            st.markdown(answer)

# ==============================================================================
# TAB 5
# ==============================================================================

with tab5:

    topic = st.text_input(
        "Research Topic",
        placeholder="Multi-agent systems for PCB design"
    )

    if st.button("Find Similar Papers"):

        result = explore_external_papers(topic)

        st.markdown(result)
