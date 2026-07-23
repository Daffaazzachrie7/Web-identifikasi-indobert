import streamlit as st
import pandas as pd
from streamlit_option_menu import option_menu

from utils import (
    load_model,
    extract_teks_pdf,
    potong_bagian_abstrak,
    cek_keyword_teknologi,
    prediksi_topik,
)




st.set_page_config(
    page_title="Sistem Klasifikasi Jurnal",
    page_icon="📄",
    layout="centered"
)


hide_st_style = """
            <style>
            #MainMenu {visibility: hidden;}
            
            footer {visibility: hidden;}
            
            [data-testid="stToolbar"] {visibility: hidden !important;}
            
            [data-testid="collapsedControl"] {visibility: visible !important;}
            </style>
            """
st.markdown(hide_st_style, unsafe_allow_html=True)

if "riwayat" not in st.session_state:
    st.session_state.riwayat = pd.DataFrame(columns=["NO", "Judul Jurnal", "Topik Jurnal", "Confidence"])

if "menu" not in st.session_state:
    st.session_state.menu = "Home"

tokenizer, model = load_model()


#  SIDEBAR (gaya seperti contoh: dark, ikon + label, item aktif ter-highlight)

with st.sidebar:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            background-color: #14141f;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1rem;
        }
        .sidebar-logo {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 0 4px 18px 4px;
        }
        .sidebar-logo-icon {
            background: linear-gradient(135deg, #7b61ff, #5b8dff);
            width: 34px;
            height: 34px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
        }
        .sidebar-logo-text {
            color: #f2f2f7;
            font-weight: 700;
            font-size: 18px;
        }
        </style>
        <div class="sidebar-logo">
            <div class="sidebar-logo-text">Dashboard</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    selected = option_menu(
        menu_title=None,
        options=["Home", "Riwayat", "About"],
        icons=["house", "clock-history", "info-circle"],
        default_index=["Home", "Riwayat", "About"].index(st.session_state.menu),
        styles={
            "container": {"padding": "0!important", "background-color": "#14141f"},
            "icon": {"color": "#c9c9d6", "font-size": "16px"},
            "nav-link": {
                "font-size": "15px",
                "color": "#c9c9d6",
                "text-align": "left",
                "margin": "4px 0",
                "padding": "10px 14px",
                "border-radius": "10px",
            },
            "nav-link-selected": {
                "background-color": "#3d3557",
                "color": "#ffffff",
                "font-weight": "600",
            },
        },
    )
    st.session_state.menu = selected


#  HALAMAN: HOME

if st.session_state.menu == "Home":
    st.markdown("<h1 style='text-align: center;'>Deteksi Topik Jurnal</h1>", unsafe_allow_html=True)
    st.write("---")

    uploaded_file = st.file_uploader("Tarik dan letakkan file PDF di sini", type=["pdf"])

    if st.button("Mulai Analisis", type="primary", use_container_width=True):

        if uploaded_file is None:
            st.warning("Harap unggah file terlebih dahulu.")

        else:
            with st.spinner('Membaca dokumen dan memproses analisis...'):
                try:
                    teks_mentah, start_idx = extract_teks_pdf(uploaded_file)
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat membaca file: {e}")
                    teks_mentah, start_idx = "", -1

                teks_dokumen, status = potong_bagian_abstrak(teks_mentah, start_idx)

                if status == "kosong":
                    st.warning("Dokumen kosong atau teks tidak dapat dibaca.")

                elif status == "bukan_indonesia":
                    st.warning("⚠️ Harap memasukan jurnal berbahasa Indonesia.")

                else:
                    with st.expander("Lihat Teks yang Berhasil Diekstrak"):
                        st.write(teks_dokumen[:1000] + "..." if len(teks_dokumen) > 1000 else teks_dokumen)

                    if teks_dokumen.strip() == "":
                        st.warning("Dokumen kosong atau teks tidak dapat dibaca.")

                    elif not cek_keyword_teknologi(teks_dokumen):
                        st.error("❌ Jurnal Tidak diketahui!")

                    else:
                        hasil_prediksi = prediksi_topik(tokenizer, model, teks_dokumen)

                        st.success("✅ Dokumen berhasil dianalisis!")

                        st.markdown("### Hasil Prediksi:")
                        for i, hasil in enumerate(hasil_prediksi):
                            col1, col2 = st.columns([1, 4])
                            with col1:
                                if i == 0:
                                    st.markdown(f"**{hasil['topik']}**")
                                else:
                                    st.write(hasil["topik"])
                            with col2:
                                st.progress(hasil["probabilitas"] / 100.0)
                                st.caption(f"{hasil['probabilitas']}%")

                        no_baru = len(st.session_state.riwayat) + 1
                        topik_tertinggi = hasil_prediksi[0]["topik"]
                        conf_tertinggi = f"{hasil_prediksi[0]['probabilitas']}%"

                        data_baru = pd.DataFrame({
                            "NO": [no_baru],
                            "Judul Jurnal": [uploaded_file.name],
                            "Topik Jurnal": [topik_tertinggi],
                            "Confidence": [conf_tertinggi]
                        })
                        st.session_state.riwayat = pd.concat([st.session_state.riwayat, data_baru], ignore_index=True)


#  HALAMAN: RIWAYAT

elif st.session_state.menu == "Riwayat":
    st.markdown("<h1 style='text-align: center;'>Riwayat Deteksi Topik</h1>", unsafe_allow_html=True)
    st.write("---")
    if len(st.session_state.riwayat) == 0:
        st.info("Belum ada riwayat deteksi. Silakan unggah dokumen di halaman Home.")
    else:
        st.dataframe(st.session_state.riwayat.set_index("NO"), use_container_width=True)


#  HALAMAN: ABOUT

elif st.session_state.menu == "About":
    st.markdown("<h1 style='text-align: center;'>About</h1>", unsafe_allow_html=True)
    st.write("---")
    st.info("""
        Sistem ini telah dilatih menggunakan data yang bersumber langsung dari portal publikasi resmi nasional, yaitu Portal Garuda. Model yang dipakai adalah IndoBERT. IndoBERT di-finetuning menggunakan balanced dataset yang terdiri dari 1500 dokumen abstrak jurnal ilmiah di bidang Teknologi.
    """)
