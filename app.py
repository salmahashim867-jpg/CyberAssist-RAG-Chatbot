import streamlit as st
import os
import time
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="CyberAssist AI", 
    page_icon="🛡️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- PREMIUM CSS ---
st.markdown("""
    <style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Orbitron:wght@400;700&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }

    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.8) !important;
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    .stTitle {
        font-family: 'Orbitron', sans-serif;
        letter-spacing: 2px;
        background: linear-gradient(to right, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        text-align: center;
        padding-bottom: 0.5rem;
    }

    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Glassmorphism Cards */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06) !important;
        margin-bottom: 1rem !important;
    }

    .stTextInput > div > div > input {
        background-color: rgba(30, 41, 59, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border-radius: 8px !important;
    }

    /* Status Indicators */
    .status-box {
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        background: rgba(25, 25, 50, 0.5);
        margin-bottom: 1rem;
    }

    .status-ok { color: #4ade80; font-weight: 600; }
    .status-warning { color: #fbbf24; font-weight: 600; }
    .status-error { color: #f87171; font-weight: 600; }

    /* Custom Scrollbar */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.1); border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(255, 255, 255, 0.2); }

    </style>
    """, unsafe_allow_html=True)

# --- HEADER ---
st.markdown("<h1 class='stTitle'>🛡️ CYBERASSIST AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Advanced Incident Intelligence RAG Chatbot</p>", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR & SETTINGS ---
with st.sidebar:
    st.image("https://img.icons8.com/isometric/512/security-shield.png", width=80)
    st.header("Control Center")
    
    # API Key Input
    api_key = st.text_input("Gemini API Key", type="password", placeholder="Paste key here...")
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    
    st.markdown("---")
    
    # Model Selection logic
    st.markdown("### 🤖 Intelligence")
    selected_model = "gemini-1.5-flash" # Default
    
    if "GOOGLE_API_KEY" in os.environ:
        try:
            import google.generativeai as genai
            genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
            # Fetch models dynamically
            available_models = [
                m.name.replace("models/", "") 
                for m in genai.list_models() 
                if 'generateContent' in m.supported_generation_methods
            ]
            if available_models:
                # Prioritize flash as default if available
                default_idx = 0
                for i, m in enumerate(available_models):
                    if "1.5-flash" in m:
                        default_idx = i
                        break
                selected_model = st.selectbox("Select Model", available_models, index=default_idx)
            else:
                st.error("No models found for this API key.")
        except Exception as e:
            st.error(f"Error fetching models: {e}")
            selected_model = st.text_input("Manual Model Name", value="gemini-1.5-flash")
    
    st.markdown("---")
    
    # Data Status Section
    st.markdown("### 📊 System Status")
    
    # Check FAISS index
    index_path = "faiss_index"
    index_exists = os.path.exists(index_path)
    
    status_html = ""
    if index_exists:
        status_html = '<div class="status-box">Database: <span class="status-ok">CONNECTED</span><br>'
    else:
        status_html = '<div class="status-box">Database: <span class="status-error">MISSING</span><br>'
        
    if "GOOGLE_API_KEY" in os.environ:
        status_html += 'AI Engine: <span class="status-ok">READY</span></div>'
    else:
        status_html += 'AI Engine: <span class="status-warning">KEYS NEEDED</span></div>'
        
    st.markdown(status_html, unsafe_allow_html=True)

    # Metadata Filtering Bonus
    if index_exists:
        st.markdown("---")
        st.markdown("### 🔍 Knowledge Filters")
        selected_file_types = st.multiselect(
            "Filter by File Type",
            options=["pdf", "docx", "txt", "csv", "xlsx"],
            default=["pdf", "docx", "txt", "csv", "xlsx"],
            help="Bonus Feature: Search only in specific document formats (e.g., Attendance in Excel)."
        )
    else:
        selected_file_types = []
    
    st.markdown("---")
    st.markdown("### � Model Diagnostics")
    if st.button("List Available Models"):
        if "GOOGLE_API_KEY" in os.environ:
            try:
                import google.generativeai as genai
                genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
                models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
                st.write("Supported Models:")
                for m in models:
                    st.code(m)
            except Exception as e:
                st.error(f"Diagnostics Error: {e}")
        else:
            st.warning("Enter API Key first.")

    st.markdown("---")
    st.markdown("### �💡 Sample Queries")
    with st.expander("Expand to see examples"):
        st.info("- List ransomware incidents in Dec 2025\n- Which tools were used in phishing?\n- Summarize prevention strategies")

# --- CORE LOGIC ---
@st.cache_resource
def load_rag_system():
    if not os.path.exists("faiss_index"):
        return None
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    try:
        vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        return vector_store
    except Exception as e:
        st.error(f"Error loading FAISS: {e}")
        return None

vector_store = load_rag_system()

if vector_store and "GOOGLE_API_KEY" in os.environ:
    # Setup RAG Chain
    try:
        llm = ChatGoogleGenerativeAI(
            model=selected_model, 
            temperature=0,
            max_retries=3
        )
    except Exception as e:
        st.error(f"LLM Setup Error: {e}")
        llm = None
    
    prompt_template = """
    You are a professional Cybersecurity Incident Response Assistant. 
    Use the following pieces of context from the Incident Journal to answer the question.
    Provide a structured, clear, and concise response.
    If the answer is not contained within the context, respond with: "No information available in the journal for this query."
    
    Context:
    {context}
    
    Question: {question}
    
    Assistant Response:
    """
    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    
    # Setup Retriever with Metadata Filtering
    search_kwargs = {"k": 5}
    if selected_file_types:
        search_kwargs["filter"] = {"file_type": selected_file_types}
        
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs=search_kwargs),
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    if st.sidebar.checkbox("Show Debug: Applied Filters", value=False):
        st.sidebar.json(search_kwargs)

    # Chat Interface
    chat_container = st.container()
    
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    if prompt := st.chat_input("Analyze incident data..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                status_placeholder = st.empty()
                with st.spinner("Decoding journal patterns..."):
                    try:
                        response = qa_chain.invoke(prompt)
                        result = response["result"]
                        st.markdown(result)
                        st.session_state.messages.append({"role": "assistant", "content": result})
                    except Exception as e:
                        if "429" in str(e):
                            st.error("🚨 **Quota Exceeded**: You've hit the rate limit or daily cap for the selected model. Please try a different model from the sidebar or wait a bit.")
                        else:
                            st.error(f"Analysis Error: {e}")

elif not vector_store:
    st.container().warning("⚠️ **Index Not Found**: Please run `python ingest.py` in your terminal to process the journal data.")
    if st.button("Refresh System State"):
        st.rerun()
else:
    st.container().info("🔑 **Ready to Start**: Please enter your Google Gemini API Key in the sidebar to activate the AI engine.")

# --- FOOTER ---
st.markdown("---")
st.markdown("<p style='text-align: center; color: #64748b; font-size: 0.8rem;'>Built with Streamlit & LangChain • © 2025 CyberAssist AI</p>", unsafe_allow_html=True)
