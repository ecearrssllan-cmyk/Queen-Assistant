import os
from pathlib import Path
import sqlite3

import requests


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "rag_documents.db"
DEFAULT_LLM_URL = os.environ.get(
    "FOUNDRY_URL",
    "http://127.0.0.1:59125/v1/chat/completions"
)


def normalize_llm_url(url):
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        return DEFAULT_LLM_URL
    if cleaned.endswith("/v1/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def veritabanindan_ara(soru):
    """SQLite veritabaninda basit bir arama yapar."""
    conn = None
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT content FROM documents")
        satirlar = cursor.fetchall()
    except sqlite3.Error:
        return ""
    finally:
        if conn is not None:
            conn.close()

    if not satirlar:
        return ""

    en_alakali_bilgiler = []
    soru_kelimeleri = [kelime.lower() for kelime in soru.split() if kelime.strip()]

    for satir in satirlar:
        icerik = satir[0]
        if any(kelime in icerik.lower() for kelime in soru_kelimeleri):
            en_alakali_bilgiler.append(icerik)

    if not en_alakali_bilgiler:
        en_alakali_bilgiler = [satir[0] for satir in satirlar[:2]]

    return "\n".join(en_alakali_bilgiler[:2])


def yapay_zekaya_sor(soru, baglam, llm_url=None):
    """ "FOUNDRY_MODEL = "Phi-4-mini-instruct-cuda-gpu:5"" modeline soruyu ve veritabanindan gelen bilgiyi gonderir."""
    endpoint = normalize_llm_url(llm_url or DEFAULT_LLM_URL)
    prompt = f"""Sana bir bilgi baglami (Context) ve bir soru verilecek.
Gorevin, SADECE verilen baglami kullanarak soruyu cevaplamaktir. Baglamda bilgi yoksa uydurma ve 'Bu bilgiye sahip degilim.' de.

Baglam:
{baglam}

Soru: {soru}
Cevap:"""

    payload = {
       "model": "Phi-4-mini-instruct-cuda-gpu:5",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
    }

    try:
        response = requests.post(endpoint, json=payload, timeout=30)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        return f"Hata: Foundry servisi cevap vermedi (Kod: {response.status_code})"
    except Exception as e:
        return (
            "Hata: Yerel yapay zeka modeline baglanilamadi. "
            f"Endpoint: {endpoint}. Model sunucusunun acik oldugundan ve dogru portu kullandigindan emin ol. "
            f"Detay: {e}"
        )


def main():
    if not DB_PATH.exists():
        print(f"Uyari: Veritabani bulunamadi -> {DB_PATH}")
        print("Once database_setup.py calistirilmali.")

    print("\n" + "=" * 50)
    print("YEREL RAG ASISTANI CALISIYOR")
    print("Cikmak icin 'exit' yazabilirsin.")
    print("=" * 50 + "\n")

    while True:
        kullanici_sorusu = input("Siz: ")
        if kullanici_sorusu.lower() == "exit":
            print("Asistan kapatiliyor...")
            break

        if not kullanici_sorusu.strip():
            continue

        bulunan_baglam = veritabanindan_ara(kullanici_sorusu)
        cevap = yapay_zekaya_sor(kullanici_sorusu, bulunan_baglam)

        print(f"\nAsistan: {cevap}\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()
