import streamlit as st
import pypdf
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MIN_ABSTRAK_LEN = 2500  # panjang teks yang diambil setelah kata "abstrak" ditemukan

LABEL_NAMES = {
    0: "Machine Learning",
    1: "Internet of Things (IoT)",
    2: "Keamanan Siber"
}

TECH_KEYWORDS = [
    "machine learning", "kecerdasan buatan", "deep learning", "neural network",
    "klasifikasi", "prediksi", "data mining", "nlp", "computer vision", "algoritma",
    "iot", "internet of things", "sensor", "arduino", "smart home",
    "smart city", "rfid", "nodemcu",
    "keamanan siber", "cyber security", "kriptografi", "enkripsi",
    "malware", "phishing", "firewall", "keamanan jaringan",
]


@st.cache_resource
def load_model():
    """Load tokenizer & model IndoBERT (di-cache supaya tidak reload tiap interaksi)."""
    model_path = "daffaazzachrie7/ModelProjectIndobert"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return tokenizer, model


def extract_teks_pdf(uploaded_file):
    """
    Membaca file PDF halaman per halaman.
    Berhenti membaca lebih awal begitu kata "abstrak" ditemukan
    dan teks setelahnya sudah cukup panjang (efisiensi untuk PDF tebal).

    Return:
        teks_mentah (str): seluruh teks yang berhasil dibaca sampai proses berhenti
        start_idx (int): posisi kata "abstrak" ditemukan (-1 jika tidak ditemukan)
    """
    teks_mentah = ""
    start_idx = -1

    pdf_reader = pypdf.PdfReader(uploaded_file)
    for page in pdf_reader.pages:
        teks_ekstrak = page.extract_text()
        if teks_ekstrak:
            teks_mentah += teks_ekstrak + "\n"

        idx = teks_mentah.lower().find("abstrak")
        if idx != -1:
            start_idx = idx
            if len(teks_mentah) - start_idx >= MIN_ABSTRAK_LEN:
                break

    return teks_mentah, start_idx


def potong_bagian_abstrak(teks_mentah, start_idx):
    """
    Mengambil potongan teks abstrak berbahasa Indonesia dari teks mentah.

    Return tuple (teks_dokumen, status)
        status = "ok"            -> teks_dokumen siap dipakai
        status = "bukan_indonesia" -> dokumen terdeteksi bukan berbahasa Indonesia
        status = "kosong"        -> tidak ada teks sama sekali
    """
    if not teks_mentah:
        return "", "kosong"

    if start_idx == -1:
        # Kata "abstrak" tidak ditemukan. Cek apakah ini jurnal berbahasa Inggris.
        if "abstract" in teks_mentah.lower():
            return "", "bukan_indonesia"
        else:
            # Tidak ada "abstrak" maupun "abstract" -> ambil dari awal dokumen
            return teks_mentah[:MIN_ABSTRAK_LEN], "ok"

    return teks_mentah[start_idx: start_idx + MIN_ABSTRAK_LEN], "ok"


def cek_keyword_teknologi(teks_dokumen):
    """Return True jika minimal 1 keyword teknologi ditemukan di dalam teks."""
    teks_lower = teks_dokumen.lower()
    found_keywords = [word for word in TECH_KEYWORDS if word in teks_lower]
    return len(found_keywords) >= 1


def prediksi_topik(tokenizer, model, teks_dokumen):
    """Jalankan model IndoBERT dan kembalikan hasil prediksi terurut dari probabilitas tertinggi."""
    inputs = tokenizer(teks_dokumen, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = F.softmax(outputs.logits, dim=1).squeeze().tolist()

    hasil_prediksi = []
    for i, prob in enumerate(probabilities):
        hasil_prediksi.append({
            "topik": LABEL_NAMES[i],
            "probabilitas": round(prob * 100, 2)
        })

    return sorted(hasil_prediksi, key=lambda x: x["probabilitas"], reverse=True)
