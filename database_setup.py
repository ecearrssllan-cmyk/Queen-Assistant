from pathlib import Path
import sqlite3


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data"
DB_PATH = BASE_DIR / "rag_documents.db"


def build_database():
    DATA_PATH.mkdir(parents=True, exist_ok=True)

    bilgiler = [
        "Bu RAG projesinde veritabani olarak hafif ve sunucusuz olan SQLite kullanilmistir.",
        "Projenin ana yapay zeka modeli olarak Microsoft'un guclu yerel modeli Phi-4 tercih edilmistir.",
        "Metinleri anlamli sayilara (vektorlere) donusturmek icin Qwen 3 altyapisi kullanilmistir.",
        "RAG sistemi, yapay zekanin uydurma (hallusinasyon) yapmasini engelleyerek sadece yerel verilerden cevap uretmesini saglar.",
        "Sistem tamamen yerel (local) calistigi icin internete ihtiyac duymaz ve %100 veri gizliligi saglar.",
    ]

    bilgi_dosyasi = DATA_PATH / "bilgi_havuzu.txt"
    bilgi_dosyasi.write_text("\n".join(bilgiler) + "\n", encoding="utf-8")
    print("1. ADIM BASARILI: bilgi_havuzu.txt dosyasi olusturuldu.")

    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL
            )
            """
        )

        cursor.execute("DELETE FROM documents")
        cursor.executemany(
            "INSERT INTO documents (content) VALUES (?)",
            [(bilgi,) for bilgi in bilgiler],
        )

        conn.commit()
    finally:
        conn.close()

    print("2. ADIM BASARILI: rag_documents.db olusturuldu ve 5 adet bilgi kaydedildi!")


if __name__ == "__main__":
    build_database()
