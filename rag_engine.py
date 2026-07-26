from pathlib import Path

import chromadb
from flashrank import Ranker, RerankRequest
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR / "chroma_db"
CHROMA_PATH.mkdir(parents=True, exist_ok=True)

# ChromaDB istemcisi ve koleksiyonu
chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = chroma_client.get_or_create_collection(name="ders_notlari")

# FlashRank Reranker modeli (Sadece ilk çağrıldığında indirilir)
ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")


def dokuman_ekle_chroma(dosya_adi, sayfalar):
    """
    sayfalar: [ {"sayfa_no": 1, "metin": "..."}, {"sayfa_no": 2, "metin": "..."} ]
    şeklinde bir liste alır ve parçalayarak ChromaDB'ye yükler.
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)

    documents = []
    metadatas = []
    ids = []

    chunk_counter = 0

    for sayfa in sayfalar:
        sayfa_no = sayfa["sayfa_no"]
        metin = sayfa["metin"]

        chunks = text_splitter.split_text(metin)

        for chunk in chunks:
            chunk_counter += 1
            documents.append(chunk)
            metadatas.append({"dosya_adi": dosya_adi, "sayfa_no": sayfa_no})
            ids.append(f"{dosya_adi}_s{sayfa_no}_c{chunk_counter}")

    if documents:
        collection.upsert(documents=documents, metadatas=metadatas, ids=ids)

    return True


def gelismis_ara(soru, top_k=10, rerank_k=3):
    """
    1. Vektör arama ile en yakın parçaları bulur.
    2. FlashRank Reranker ile en alakalı parçaları seçer.
    """
    results = collection.query(query_texts=[soru], n_results=top_k)

    if not results or not results.get("documents") or not results["documents"][0]:
        return "", []

    docs = results["documents"][0]
    metas = results.get("metadatas", [[]])[0]

    passages = []
    for idx, (doc, meta) in enumerate(zip(docs, metas)):
        passages.append({"id": idx, "text": doc, "meta": meta})

    rerank_request = RerankRequest(query=soru, passages=passages)
    reranked_results = ranker.rerank(rerank_request)

    en_alakali_parcalar = reranked_results[:rerank_k]

    baglam_metni = ""
    kaynaklar = []

    for item in en_alakali_parcalar:
        metin = item["text"]
        meta = item["meta"]

        baglam_metni += f"\n---\n[Kaynak: {meta['dosya_adi']} - Sayfa {meta['sayfa_no']}]\n{metin}\n"

        kaynak_bilgisi = f"Kaynak: {meta['dosya_adi']} (Sayfa {meta['sayfa_no']})"
        if kaynak_bilgisi not in kaynaklar:
            kaynaklar.append(kaynak_bilgisi)

    return baglam_metni, kaynaklar
