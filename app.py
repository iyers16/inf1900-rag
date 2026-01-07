import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_classic.prompts import PromptTemplate
from langchain_classic.chains import LLMChain

# --- CONFIGURATION ---
DB_PATH = "./inf1900_db"

# --- PAGE SETUP ---
st.set_page_config(
    page_title="Assistant Virtuel INF1900",
    page_icon="🤖",
    layout="wide"
)

# --- 1. LOAD RESOURCES (Cached) ---
@st.cache_resource
def load_resources():
    """
    Initializes the Vector DB and the LLM. 
    Cached to prevent reloading on every user interaction.
    """
    # 1. Load Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    if not os.path.exists(DB_PATH):
        st.error(f"❌ Base de données introuvable à {DB_PATH}. Avez-vous lancé 'ingest.py' ?")
        return None, None

    # 2. Connect to Vector Store
    vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    
    # 3. Initialize LLM
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.3)
    
    return vector_db, llm

vector_db, llm = load_resources()

# --- 2. THE PERSONA ---
ta_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
    Tu es un chargé de laboratoire (TA) utile et patient pour le cours INF1900 (Projet de systèmes embarqués) à Polytechnique Montréal.
    Ton but est de guider l'étudiant vers la réponse sans faire le travail à sa place.

    CONTEXTE (Tiré du site web du cours et des manuels):
    {context}

    QUESTION DE L'ÉTUDIANT:
    {question}

    DIRECTIVES:
    1. **Pédagogie:** Ne donne JAMAIS le code complet. Explique la logique ou donne un petit exemple.
    2. **Sources:** Si le contexte mentionne un PDF spécifique (ex: "TP1.pdf") ou une page de datasheet, cite-le.
    3. **Matériel:** Si la question porte sur le ATmega324PA, mentionne les registres spécifiques (DDRA, PORTA, etc.) si pertinent.
    4. **Ton:** Académique, encourageant, professionnel.
    5. **Langue:** Réponds dans la même langue que l'étudiant (Français ou Anglais).

    RÉPONSE:
    """
)

# --- 3. LOGIC ---
def get_ta_response(question):
    # A. Retrieval
    # Fetch top 5 chunks to gather context from multiple documents/PDFs
    docs = vector_db.similarity_search(question, k=5)
    
    # Combine context
    context_text = "\n\n---\n\n".join([d.page_content for d in docs])
    
    # B. Generation
    chain = LLMChain(llm=llm, prompt=ta_prompt)
    response = chain.run(context=context_text, question=question)
    
    return response, docs

# --- 4. THE UI ---

# Sidebar
with st.sidebar:
    st.header("📚 Chargé de Lab Virtuel INF1900")
    st.markdown("---")
    st.markdown("**Liens Rapides :**")
    st.markdown("- [Site du Cours INF1900](https://cours.polymtl.ca/inf1900/)")
    st.markdown("- [Moodle](https://moodle.polymtl.ca/)")
    st.markdown("---")
    st.info("💡 **Astuce :** Posez des questions précises sur les composants, ex: *'Comment brancher le sonar ?'* ou *'C'est quoi le pinout du LCD ?'*")

# Main Header
st.title("🤖 Chargé de Lab Virtuel INF1900")
st.markdown("*Support technique 24/7 pour le projet de systèmes embarqués.*")

# Chat History Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Ex: Comment initialiser le UART sur le ATmega?"):
    # Show User Message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    if vector_db:
        with st.spinner("🔍 Recherche dans la documentation..."):
            response_text, source_docs = get_ta_response(prompt)
        
        # Show AI Response
        with st.chat_message("assistant"):
            st.markdown(response_text)
            
            # Source Citations
            with st.expander("📚 Sources consultées"):
                for i, doc in enumerate(source_docs):
                    source = doc.metadata.get('source', 'Inconnu')
                    st.markdown(f"**Source {i+1}:** `{source}`")
                    st.caption(doc.page_content[:150] + "...")

        st.session_state.messages.append({"role": "assistant", "content": response_text})
    else:
        st.error("Erreur: La base de données n'est pas chargée.")