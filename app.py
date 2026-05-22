import streamlit as st
import torch
import pandas as pd
import numpy as np
from transformers import BertTokenizer, BertModel
import os

# 1. Definisikan ulang arsitektur Classifier Head lu (Wajib sama dengan saat training)
class ClassifierHead(torch.nn.Module):
    def __init__(self, input_dim=768, num_labels=5):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, 256)
        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(0.3)
        self.fc2 = torch.nn.Linear(256, num_labels)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# 2. Fungsi Load Model (Memuat model dasar dan bobot classifier)
@st.cache_resource
def load_models():
    # 1. Cari tau lokasi persis folder tempat app.py ini berada
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # 2. Gabungin lokasi tadi sama nama file & foldernya
    path_folder_bert = os.path.join(BASE_DIR, 'model_mental_health_indobert_base (1)')
    path_classifier = os.path.join(BASE_DIR, 'classifier_head (1).pt')
    
    # Load Model Dasar IndoBERT
    base_model = BertModel.from_pretrained(path_folder_bert)
    tokenizer = BertTokenizer.from_pretrained(path_folder_bert)
    
    # Load Bobot Classifier pakai path absolut yang udah digabung tadi
    classifier = ClassifierHead(num_labels=5)
    classifier.load_state_dict(torch.load(path_classifier, map_location=torch.device('cpu')))
    
    base_model.eval()
    classifier.eval()
    return base_model, tokenizer, classifier

base_model, tokenizer, classifier = load_models()
target_cols = ['Depresi', 'Kecemasan', 'Trauma', 'Stres', 'Netral']

# 3. FUNGSI REKOMENDASI AKTIVITAS
def get_recommendation(label, prob):
    if label == 'Depresi':
        if prob >= 0.8:
            return "🚨 **Tindakan Disarankan:** Tingkat indikasi sangat tinggi. Sangat disarankan untuk segera menghubungi tenaga profesional (Psikolog Klinis/Psikiater). Kamu tidak sendirian, jangan ragu mencari bantuan klinis atau menghubungi layanan konseling (seperti Yayasan Pulih atau Hotline 119 ext 8)."
        else:
            return "💡 **Saran Aktivitas:** Coba luangkan waktu untuk beristirahat sejenak, bercerita dengan teman terdekat yang bisa dipercaya, dan pertimbangkan untuk berkonsultasi ke konselor jika perasaan hampa/sedih ini terus berlanjut."
            
    elif label == 'Kecemasan':
        if prob >= 0.8:
            return "🚨 **Tindakan Disarankan:** Indikasi kecemasan tinggi. Coba lakukan teknik grounding (metode 5-4-3-2-1) atau pernapasan dalam sekarang juga. Sangat disarankan untuk berkonsultasi dengan profesional guna mendapatkan teknik manajemen kecemasan yang tepat."
        else:
            return "💡 **Saran Aktivitas:** Kurangi paparan pemicu cemas (puasa media sosial/berita sementara waktu), kurangi konsumsi kafein, dan coba lakukan relaksasi ringan atau meditasi sebelum tidur."
            
    elif label == 'Trauma':
        if prob >= 0.8:
            return "🚨 **Tindakan Disarankan:** Penanganan trauma membutuhkan bantuan ahlinya. Sangat disarankan untuk menjadwalkan sesi dengan Psikolog Klinis/Psikiater yang berspesialisasi dalam trauma (terapi EMDR/CBT) agar mendapatkan pemulihan yang aman."
        else:
            return "💡 **Saran Aktivitas:** Hindari memaksakan diri untuk berhadapan dengan pemicu memori buruk. Ciptakan ruang atau lingkungan yang membuatmu merasa aman, serta cari dukungan dari *support system* terdekat."
            
    elif label == 'Stres':
        if prob >= 0.8:
            return "🚨 **Tindakan Disarankan:** Tubuh dan pikiranmu butuh jeda segera! Ambil cuti/istirahat penuh dari rutinitas, delegasikan tugas jika memungkinkan, dan pertimbangkan ngobrol dengan konselor jika beban terasa terlalu berat dipikul sendiri."
        else:
            return "💡 **Saran Aktivitas:** Lakukan peregangan ringan, tidur yang cukup (7-8 jam), dengarkan musik santai, atau lakukan hobi yang kamu suka untuk menurunkan tingkat ketegangan saraf."
            
    elif label == 'Netral':
        return "✨ **Saran Aktivitas:** Kondisi teks terdeteksi stabil atau memuat emosi positif. Pertahankan pola hidup sehat, terus bersyukur, dan nikmati hari-harimu! Jangan lupa *stay hydrated*."

# UI Web
st.title("Deteksi Dini Kesehatan Mental")
st.write("Skripsi by Angga - Implementasi IndoBERT")
st.caption("⚠️ **Disclaimer:** Sistem ini merupakan purwarupa (prototype) deteksi dini berbasis teks dan **TIDAK** dapat menggantikan diagnosis medis resmi dari profesional (Psikiater/Psikolog).")

teks_input = st.text_area("Masukkan keluh kesah yang lo rasakan (minimal beberapa kata):")

if st.button("Analisis Teks"):
    if teks_input.strip() == "":
        st.warning("Ketik sesuatu dulu dong, Bro!")
    else:
        # --- PROSES INFERENSI 2 TAHAP ---
        # A. Ekstraksi Fitur (Ubah teks jadi Embeddings)
        inputs = tokenizer(teks_input, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs_bert = base_model(**inputs)
            # Ambil token [CLS] sebagai fitur kalimat
            embeddings = outputs_bert.last_hidden_state[:, 0, :]
            
            # B. Klasifikasi (Masukkan Embeddings ke Classifier Head)
            logits = classifier(embeddings)
            probs = torch.sigmoid(logits).numpy()[0]
        
        st.write("---")
        st.write("### 🔍 Hasil Analisis:")
        
        # Pakai threshold 0.3 sesuai hasil tuning
        threshold = 0.3
        ada_hasil = False
        
        # Tempat untuk nampung rekomendasi biar rapi ditampilinnya
        rekomendasi_list = []
        
        for i, label in enumerate(target_cols):
            if probs[i] > threshold:
                st.success(f"Terindikasi: **{label}** (Keyakinan: {probs[i]*100:.1f}%)")
                rekomendasi_list.append(get_recommendation(label, probs[i]))
                ada_hasil = True
        
        if not ada_hasil:
            st.info(f"Komentar ini tidak menunjukkan indikasi kuat pada emosi negatif manapun (Semua skor di bawah {threshold*100}%).")
            # Kasih rekomendasi netral
            st.write("### 📝 Rekomendasi:")
            st.success(get_recommendation('Netral', 1.0))
        else:
            # Tampilkan rekomendasi berdasarkan label yang terdeteksi
            st.write("### 📝 Rekomendasi & Tindakan:")
            for rek in rekomendasi_list:
                # Bikin kotak info/warning biar desain webnya makin cakep
                if "🚨" in rek:
                    st.error(rek)
                else:
                    st.info(rek)
        
        # --- GRAFIK PROBABILITAS ---
        st.write("---")
        st.write("📊 **Detail Probabilitas Semua Kategori:**")
        df_probs = pd.DataFrame({'Kategori': target_cols, 'Probabilitas': probs})
        st.bar_chart(df_probs.set_index('Kategori'))