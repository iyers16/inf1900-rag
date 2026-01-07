import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

from langchain_community.document_loaders import RecursiveUrlLoader, PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# --- CONFIGURATION ---
ENTRY_URL = "https://cours.polymtl.ca/inf1900/"
DB_PATH = "./inf1900_db"

# --- HELPERS ---

def caption_image(img_url):
    """
    Placeholder: Returns a generic tag for images.
    In a full production build, this would send the image bytes to Gemini 1.5 Flash.
    """
    return f"[Image Reference: {img_url} - Technical Diagram/Photo]"

def process_pdf(pdf_url):
    """
    Downloads and extracts text from a specific PDF URL.
    Returns the text content wrapped in markers.
    """
    try:
        print(f"    📄 Processing PDF: {pdf_url}")
        loader = PyPDFLoader(pdf_url)
        pages = loader.load()
        full_text = "\n".join([p.page_content for p in pages])
        return f"\n--- START PDF ({pdf_url}) ---\n{full_text}\n--- END PDF ---\n"
    except Exception as e:
        print(f"    ❌ Failed to process PDF {pdf_url}: {e}")
        return ""

def enrich_document(doc):
    """
    Main Logic: Takes raw HTML, finds linked PDFs/Images, and appends their content 
    to the text chunk so the RAG model can 'read' the linked files.
    """
    url = doc.metadata['source']
    soup = BeautifulSoup(doc.page_content, "html.parser")
    
    print(f"🔗 Enriching page: {url}")

    # 1. Extract Main Text
    text_content = soup.get_text(separator="\n", strip=True)
    
    # 2. Find and Process Internal PDFs
    pdf_contents = []
    for link in soup.find_all('a', href=True):
        full_link = urljoin(url, link['href'])
        
        # Filter for PDF and ensure we stay on course domain
        if link['href'].lower().endswith('.pdf') and "cours.polymtl.ca" in full_link:
            pdf_text = process_pdf(full_link)
            pdf_contents.append(pdf_text)

    # 3. Find and Tag Images
    img_captions = []
    for img in soup.find_all('img', src=True):
        full_src = urljoin(url, img['src'])
        if "icon" not in img['src'].lower(): # Skip UI icons
            img_captions.append(caption_image(full_src))

    # 4. Update Document
    doc.page_content = text_content + "\n".join(pdf_contents) + "\n".join(img_captions)
    return doc

# --- MAIN EXECUTION ---

def ingest_course():
    print(f"🚀 Starting crawl of {ENTRY_URL}...")
    
    # 1. Load Raw HTML (Shallow crawl to find links)
    loader = RecursiveUrlLoader(
        url=ENTRY_URL,
        max_depth=3,
        extractor=lambda x: x, # Return raw HTML
        prevent_outside=True 
    )
    raw_docs = loader.load()
    print(f"✅ Found {len(raw_docs)} raw pages.")

    # 2. Enrich Documents (Fetch PDFs/Images)
    print("⚙️  Enriching documents (this may take a moment)...")
    enriched_docs = []
    for doc in raw_docs:
        try:
            enriched_docs.append(enrich_document(doc))
        except Exception as e:
            print(f"Skipped {doc.metadata['source']}: {e}")

    # 3. Split Text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    splits = text_splitter.split_documents(enriched_docs)
    print(f"✂️  Split into {len(splits)} chunks.")

    # 4. Vectorize & Save
    print("🧠 Vectorizing with Gemini (Embeddings)...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=DB_PATH
    )
    print(f"🎉 Success! Database saved to {DB_PATH}")

if __name__ == "__main__":
    ingest_course()