import os
import re
import json
import tempfile
import requests
import streamlit as st
import sqlite3
from PIL import Image

# ChromaDB & Embeddings
import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# FlashRank & BM25
from flashrank import Ranker, RerankRequest
from rank_bm25 import BM25Okapi

# --- Streamlit Sayfa Ayarları ---
st.set_page_config(
    page_title="👑 Queen Assistant - Royal Study Hub", 
    page_icon="👑", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- HAREKETLİ LACİVERT & QUEEN TEMALI ÖZEL CSS STİLLERİ ---
st.markdown("""
<style>
    /* Hareketli Arka Plan (Lacivert / Gece Mavisi Degrade Animasyonu) */
    .stApp {
        background: linear-gradient(135deg, #070913, #0f172a, #1e1b4b, #090d16);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
        color: #e2e8f0;
    }
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Kraliyet Queen Başlık Banner */
    .main-header {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #0f172a 100%);
        border: 1px solid rgba(234, 179, 8, 0.4);
        padding: 26px;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 8px 32px rgba(30, 27, 75, 0.7);
        position: relative;
        overflow: hidden;
    }
    .main-header h1 {
        margin: 0;
        font-size: 30px;
        font-weight: 800;
        letter-spacing: 1px;
        color: #f8fafc;
        text-shadow: 0 2px 12px rgba(234, 179, 8, 0.3);
    }
    .main-header p {
        margin: 8px 0 0 0;
        font-size: 14px;
        color: #cbd5e1;
        letter-spacing: 0.5px;
    }

    /* Sidebar Tasarımı */
    [data-testid="stSidebar"] {
        background-color: #0b0f19;
        border-right: 1px solid rgba(59, 130, 246, 0.2);
    }

    /* Sohbet Kutuları */
    .stChatMessage {
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 12px;
        border: 1px solid rgba(59, 130, 246, 0.25);
        background: rgba(15, 23, 42, 0.75);
        backdrop-filter: blur(10px);
    }

    /* Butonlar (Lacivert & Altın Vurgulu) */
    .stButton button {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        border-radius: 8px;
        border: 1px solid rgba(234, 179, 8, 0.5);
        font-weight: 600;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }
    .stButton button:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%);
        box-shadow: 0 0 15px rgba(59, 130, 246, 0.6);
        border-color: #facc15;
    }

    /* Dosya Yükleyici Alanı */
    [data-testid="stFileUploader"] {
        background-color: rgba(15, 23, 42, 0.85);
        border: 2px dashed rgba(59, 130, 246, 0.4);
        border-radius: 12px;
        padding: 15px;
    }
</style>
""", unsafe_allow_html=True)

# --- Model & Sunucu Konfigürasyonu ---
DEFAULT_LLM_URL = "http://127.0.0.1:59125/v1/chat/completions"
FOUNDRY_MODEL = "Phi-4-mini-instruct-cuda-gpu:5"

# --- HIZLI YANITLAR VE EASTER EGG SÖZLÜĞÜ ---
HIZLI_CEVAPLAR = {
    "selam": "Selammm! Kraliyet sarayına hoş geldin, bugün sana nasıl yardımcı olabilirim?",
    "merhaba": "Merhaba! Majesteleri Queen Assistant hizmetinizde, bugün hangi konuları konuşuyoruz?",
    "naber": "İyilik sağlık, sarayda işler yolunda, sen nasılsın?",
    "nasılsın": "Çok teşekkür ederim, sistemler tam gaz ve mükemmel çalışıyor! Sen nasılsın?",
    "iyiyim": "Harika! Keyfinin yerinde olmasına sevindim. Bugün sarayda ne yapmak istersin?",
    "iyi": "Harika! Keyfinin yerinde olmasına sevindim. Bugün sarayda ne yapmak istersin?",
    "günaydın": "Günaydın! Sarayda harika bir gün geçirmeni dilerim.",
    "iyi akşamlar": "İyi akşamlar! Akşam sohbeti veya çalışması için hazırım.",
    "ufuk kimdir": "Ufuk sarayın en parlak, vizyoner ve projeyi yöneten dahi kurucusudur!",
}

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def load_reranker():
    return Ranker(model_name="ms-marco-TinyBERT-L-2-v2")

embedding_function = load_embedding_model()
ranker = load_reranker()

# ChromaDB İstemcisi
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="ders_notlari")

# --- SQLite Veritabanı Entegrasyonu ---
conn = sqlite3.connect("queen_assistant.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    page INTEGER,
    chunk TEXT
)
""")
conn.commit()

def reciprocal_rank_fusion(dense_results, sparse_results, k=60):
    scores = {}
    doc_map = {}
    for rank, doc in enumerate(dense_results):
        doc_id = doc["id"]
        doc_map[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0) + (1.0 / (k + rank + 1))
    for rank, doc in enumerate(sparse_results):
        doc_id = doc["id"]
        doc_map[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0) + (1.0 / (k + rank + 1))
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_map[doc_id] for doc_id, _ in sorted_docs]

def hibrit_arama(soru, top_k=5):
    try:
        if collection.count() == 0:
            return []
        
        soru_vector = embedding_function.embed_query(soru)
        dense_db_res = collection.query(query_embeddings=[soru_vector], n_results=top_k)
        dense_docs = []
        if dense_db_res and dense_db_res["documents"] and dense_db_res["documents"][0]:
            for idx, text in enumerate(dense_db_res["documents"][0]):
                dense_docs.append({
                    "id": dense_db_res["ids"][0][idx],
                    "text": text,
                    "meta": dense_db_res["metadatas"][0][idx]
                })
        all_data = collection.get()
        if not all_data or not all_data.get("documents") or len(all_data["documents"]) == 0:
            return dense_docs[:3]
        all_docs = all_data["documents"]
        all_metas = all_data["metadatas"]
        all_ids = all_data["ids"]
        tokenized_corpus = [doc.lower().split() for doc in all_docs]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = soru.lower().split()
        bm25_scores = bm25.get_scores(tokenized_query)
        top_sparse_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
        sparse_docs = []
        for i in top_sparse_indices:
            sparse_docs.append({
                "id": all_ids[i],
                "text": all_docs[i],
                "meta": all_metas[i]
            })
        fused_docs = reciprocal_rank_fusion(dense_docs, sparse_docs)
        if not fused_docs:
            return []
        passages = [{"id": d["id"], "text": d["text"], "meta": d["meta"]} for d in fused_docs]
        rerank_req = RerankRequest(query=soru, passages=passages)
        reranked_results = ranker.rerank(rerank_req)
        return reranked_results[:4]
    except Exception:
        return []

def normalize_llm_url(url):
    if not url:
        return DEFAULT_LLM_URL
    url = str(url).strip().rstrip("/")
    if not url.endswith("/chat/completions"):
        if not url.endswith("/v1"):
            url += "/v1"
        url += "/chat/completions"
    return url

def clean_output_text(text):
    if '</think>' in text.lower():
        parts = re.split(r'</think>', text, flags=re.IGNORECASE)
        text = parts[-1]
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<think>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'</think>', '', text, flags=re.IGNORECASE)

    # Sonsuz döngü tekrar filtresi
    text = re.sub(r'([^\n.!?]+)(?:\s*\1){2,}', r'\1', text)

    english_patterns = [
        r'Okay,\s+the\s+user\s+is\s+asking[^.!?]*[.!?]',
        r'I\s+need\s+to\s+provide[^.!?]*[.!?]',
        r'First,\s+I\s+should[^.!?]*[.!?]',
        r'Now,\s+I\s+need[^.!?]*[.!?]',
        r'The\s+word\s+"[^"]+"\s+in\s+Turkish[^.!?]*[.!?]',
        r'In\s+summary,\s+the\s+word[^.!?]*[.!?]',
        r'This\s+is\s+a\s+common[^.!?]*[.!?]',
        r'The\s+plural\s+form[^.!?]*[.!?]',
        r'It\s+is\s+a\s+common[^.!?]*[.!?]',
        r'Let\s+me\s+recall[^.!?]*[.!?]',
        r'To\s+answer\s+this[^.!?]*[.!?]',
        r'First,\s+I\s+should\s+recall[^.!?]*[.!?]',
        r'Now,\s+I\s+need\s+to\s+translate[^.!?]*[.!?]'
    ]
    for pattern in english_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)

    paragraphs = text.split('\n\n')
    cleaned_paragraphs = []
    for p in paragraphs:
        p_clean = p.strip()
        if not p_clean:
            continue
        p_lower = p_clean.lower()
        if any(kw in p_lower for kw in ["user is asking", "i need to", "let me", "first, i", "the word", "translates to", "in summary", "general definition"]):
            continue
        cleaned_paragraphs.append(p_clean)

    return '\n\n'.join(cleaned_paragraphs).strip()

def yapay_zekaya_sor_stream(soru, baglam_listesi=None, llm_url=None):
    endpoint = normalize_llm_url(llm_url or st.session_state.get("llm_url", DEFAULT_LLM_URL))

    context = ""
    if baglam_listesi:
        context = "\n\n---\n\n".join(doc.get("text", "") for doc in baglam_listesi)

    system_prompt = """
Sen Queen Assistant adlı akıllı, yardımsever ve uzman bir akademik asistan ve sohbet arkadaşısın.

YÖNERGELER:
1. Eğer aşağıda özel bir "DERS NOTLARI / DÖKÜMANLAR" bağlamı verilmişse öncelikle bu belgelere sadık kalarak yanıtla.
2. Eğer herhangi bir döküman veya bağlam verilmemişse, tamamen kendi geniş yapay zeka bilgi birikiminle, özgürce, akıcı ve samimi bir şekilde yanıt ver.
3. Asla iç düşünce (<think>...</think>) veya İngilizce analitik kalıplar kullanma. Asla kelime veya cümleleri ard arda tekrarlama. Sadece net ve saf Türkçe yanıt üret.
"""

    if context:
        user_prompt = f"DERS NOTLARI / DÖKÜMANLAR:\n{context}\n\nSORU:\n{soru}"
    else:
        user_prompt = f"SORU:\n{soru}"

    payload = {
        "model": FOUNDRY_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.5,
        "top_p": 0.9,
        "max_tokens": 800,
        "stream": True
    }

    try:
        response = requests.post(endpoint, json=payload, stream=True, timeout=120)
        if response.status_code != 200:
            yield f"Sunucu Hatası ({response.status_code})"
            return

        raw_output = ""
        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8").strip()
            if not line_str.startswith("data:"):
                continue
            data_str = line_str[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                data = json.loads(data_str)
                delta = data["choices"][0].get("delta", {})
                if "reasoning" in delta or "reasoning_content" in delta or "thought" in delta:
                    continue
                text = delta.get("content", "")
                if text:
                    raw_output += text
            except Exception:
                continue

        cleaned_output = clean_output_text(raw_output)
        if not cleaned_output:
            cleaned_output = "Yanıt oluşturulamadı."

        words = cleaned_output.split(" ")
        chunk_buffer = ""
        for i, word in enumerate(words):
            chunk_buffer += word + " "
            if len(chunk_buffer) > 20 or i == len(words) - 1:
                yield chunk_buffer
                chunk_buffer = ""

    except requests.exceptions.ConnectionError:
        yield "Yerel modele bağlanılamadı."
    except requests.exceptions.Timeout:
        yield "Model zaman aşımına uğradı."
    except Exception as e:
        yield f"Hata oluştu: {e}"

# --- KRALİYET BAŞLIK BANNER ---
st.markdown("""
<div class="main-header">
    <h1>👑 Queen Assistant</h1>
    <p>Kraliyet Akademik Asistanı & Yapay Zeka Sohbet Sarayı</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 👑 Saray Ayarları")
    st.session_state["llm_url"] = st.text_input("Foundry Endpoint URL", value=DEFAULT_LLM_URL, key="unique_llm_url_input")
    
    st.markdown("---")
    st.markdown("### 📂 Arşiv & Belgeler")
    uploaded_file = st.file_uploader("PDF veya Görsel Yükle", type=["pdf", "png", "jpg", "jpeg"], key="unique_file_uploader")

    if uploaded_file is not None:
        file_key = f"processed_{uploaded_file.name}"
        if st.session_state.get(file_key) != True:
            file_extension = uploaded_file.name.split(".")[-1].lower()
            
            if file_extension == "pdf":
                with st.spinner("PDF saray arşivine işleniyor..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    loader = PyPDFLoader(tmp_path)
                    pages = loader.load()
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                    chunks = text_splitter.split_documents(pages)
                    
                    documents, metadatas, ids = [], [], []
                    sqlite_data = []
                    
                    for idx, chunk in enumerate(chunks):
                        page_num = chunk.metadata.get("page", 0) + 1
                        doc_text = chunk.page_content
                        
                        documents.append(doc_text)
                        metadatas.append({"source": uploaded_file.name, "page": page_num})
                        ids.append(f"{uploaded_file.name}_p{page_num}_c{idx}")
                        
                        # SQLite için kayıt listesine ekle
                        sqlite_data.append((uploaded_file.name, page_num, doc_text))
                    
                    # ChromaDB'ye ekle
                    embeddings = embedding_function.embed_documents(documents)
                    collection.add(documents=documents, embeddings=embeddings, metadatas=metadatas, ids=ids)
                    
                    # SQLite'a kaydet
                    cursor.executemany("INSERT INTO documents (filename, page, chunk) VALUES (?, ?, ?)", sqlite_data)
                    conn.commit()
                    
                    os.remove(tmp_path)
                    st.session_state[file_key] = True
                    st.success(f"👑 '{uploaded_file.name}' arşive ve SQLite veritabanına eklendi!")
                    
            elif file_extension in ["png", "jpg", "jpeg"]:
                st.image(uploaded_file, caption="Yüklenen Görsel", use_container_width=True)
                with st.spinner("Görsel saraya kaydediliyor..."):
                    img_doc = f"Yüklenen Görsel Dosyası Adı: {uploaded_file.name}. Kullanıcı bu görseli yükledi ve incelenmesini istiyor."
                    img_embedding = embedding_function.embed_query(img_doc)
                    try:
                        collection.add(
                            documents=[img_doc],
                            embeddings=[img_embedding],
                            metadatas=[{"source": uploaded_file.name, "type": "image"}],
                            ids=[f"img_{uploaded_file.name}"]
                        )
                        # SQLite'a görsel kaydı
                        cursor.execute("INSERT INTO documents (filename, page, chunk) VALUES (?, ?, ?)", (uploaded_file.name, 0, img_doc))
                        conn.commit()
                    except Exception:
                        pass
                    st.session_state[file_key] = True
                    st.success(f"👑 '{uploaded_file.name}' kaydedildi!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if soru := st.chat_input("Sarayda bir şeyler sorun...", key="benzersiz_chat_input_key"):
    st.session_state.messages.append({"role": "user", "content": soru})
    with st.chat_message("user"):
        st.markdown(soru)

    temiz_soru = re.sub(r'[^\w\s]', '', soru).strip().lower()

    # 1. Aşama: Hızlı yanıt sözlüğü
    bulunan_hizli_cevap = None
    if temiz_soru in HIZLI_CEVAPLAR:
        bulunan_hizli_cevap = HIZLI_CEVAPLAR[temiz_soru]
    else:
        for anahtar, yanit in HIZLI_CEVAPLAR.items():
            if anahtar in temiz_soru and len(temiz_soru.split()) <= 3:
                bulunan_hizli_cevap = yanit
                break

    if bulunan_hizli_cevap:
        with st.chat_message("assistant"):
            st.markdown(bulunan_hizli_cevap)
        st.session_state.messages.append({"role": "assistant", "content": bulunan_hizli_cevap})
    else:
        kaliteli_docs = []
        
        # 2. Aşama: Akıllı Belge Filtresi
        RAG_KEYWORDS = [
            "belge", "pdf", "dosya", "görsel", "resim", "fotoğraf", 
            "not", "notlar", "slayt", "kitap", "çalışma", "analiz", "özet", 
            "oku", "bak", "dosyada", "pdfte", "belgede", "sayfa", "ne anlatıyor", "bu"
        ]
        
        rag_gerekli = any(k in soru.lower() for k in RAG_KEYWORDS) and collection.count() > 0

        if rag_gerekli:
            with st.spinner("Arşiv taranıyor..."):
                en_alakali_docs = hibrit_arama(soru, top_k=4)
                if en_alakali_docs:
                    kaliteli_docs = en_alakali_docs

        with st.chat_message("assistant"):
            stream = yapay_zekaya_sor_stream(soru, kaliteli_docs, st.session_state.get("llm_url"))
            cevap = st.write_stream(stream)
        st.session_state.messages.append({"role": "assistant", "content": cevap})