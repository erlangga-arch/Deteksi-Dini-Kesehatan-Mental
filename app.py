import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel
import os
import json

# ==========================================
# 1. ARSITEKTUR CUSTOM DARI COLAB
# ==========================================
class FullFineTunedIndoBERT(nn.Module):
    """
    IndoBERT dengan full fine-tuning (semua layer dilatih).
    Sesuai dengan arsitektur training di Colab.
    """
    def __init__(self, model_path, num_labels=5, dropout_rate=0.3):
        super().__init__()
        # Load base model dari path lokal
        self.bert = AutoModel.from_pretrained(model_path)
        hidden_size = self.bert.config.hidden_size  # 768

        # Arsitektur classifier head persis seperti di Colab
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_labels)
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        # Ambil representasi kalimat utuh dari token [CLS]
        pooled_output = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(pooled_output)
        return logits

# ==========================================
# 2. FUNGSI LOAD MODEL & ASSETS
# ==========================================
@st.cache_resource
def load_model_and_assets():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # Pastikan nama file/folder sesuai dengan yang ada di folder lu
    path_model_dir = os.path.join(BASE_DIR, 'bert_backbone')
    path_state_dict = os.path.join(BASE_DIR, 'model_ft_state_dict.pt')
    path_thresholds = os.path.join(BASE_DIR, 'optimal_thresholds.json')
    
    # A. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(path_model_dir)
    
    # B. Bangun Arsitektur Custom
    model = FullFineTunedIndoBERT(model_path=path_model_dir, num_labels=5)
    
    # C. Suntikkan Bobot (State Dict)
    # map_location='cpu' penting agar web bisa jalan di server tanpa GPU
    model.load_state_dict(torch.load(path_state_dict, map_location=torch.device('cpu')))
    model.eval()
    
    # D. Load Optimal Thresholds
    with open(path_thresholds, 'r') as f:
        data = json.load(f)
        # Gabungkan list labels dan thresholds dari JSON jadi format kamus (dictionary)
        thresholds = dict(zip(data["labels"], data["thresholds"]))
        
    return tokenizer, model, thresholds

tokenizer, model, optimal_thresholds = load_model_and_assets()
target_cols = ['Depresi', 'Kecemasan', 'Trauma', 'Stres', 'Netral']

# ==========================================
# 3. FUNGSI REKOMENDASI AKTIVITAS
# ==========================================
def get_recommendation(label, prob, threshold):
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

# ==========================================
# 4. UI STREAMLIT
# ==========================================
st.title("Deteksi Dini Kesehatan Mental")
st.write("Skripsi by Angga - Implementasi IndoBERT (Full Fine-Tuned)")
st.caption("⚠️ **Disclaimer:** Sistem ini merupakan purwarupa (prototype) deteksi dini berbasis teks dan **TIDAK** dapat menggantikan diagnosis medis resmi dari profesional (Psikiater/Psikolog).")

teks_input = st.text_area("Masukkan keluh kesah yang lo rasakan (minimal beberapa kata):")

if st.button("Analisis Teks"):
    if teks_input.strip() == "":
        st.warning("Ketik sesuatu dulu dong, Bro!")
    else:
        with st.spinner("Menganalisis teks dengan IndoBERT..."):
            
            # --- PROSES INFERENSI ---
            inputs = tokenizer(teks_input, return_tensors="pt", truncation=True, padding=True, max_length=128)
            
            with torch.no_grad():
                # Masukkan ke model custom
                logits = model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    token_type_ids=inputs.get('token_type_ids', None)
                )
                
                # Ubah logits jadi probabilitas menggunakan Sigmoid (Multi-label)
                probs = torch.sigmoid(logits).numpy()[0]
            
            st.write("---")
            st.write("### 🔍 Hasil Analisis:")
            
            ada_hasil = False
            rekomendasi_list = []
            
            # --- EVALUASI DENGAN OPTIMAL THRESHOLD ---
            for i, label in enumerate(target_cols):
                # Ambil threshold dari file JSON (default 0.5 jika tidak ditemukan)
                kelas_threshold = optimal_thresholds.get(label, 0.5) 
                
                if probs[i] >= kelas_threshold:
                    st.success(f"Terindikasi: **{label}** (Keyakinan: {probs[i]*100:.1f}%) | *Batas Deteksi: {kelas_threshold*100:.1f}%*")
                    rekomendasi_list.append(get_recommendation(label, probs[i], kelas_threshold))
                    ada_hasil = True
            
            if not ada_hasil:
                st.info("Komentar ini tidak menunjukkan indikasi kuat pada emosi negatif manapun.")
                st.write("### 📝 Rekomendasi:")
                st.success(get_recommendation('Netral', 1.0, 0.0))
            else:
                st.write("### 📝 Rekomendasi & Tindakan:")
                for rek in rekomendasi_list:
                    if "🚨" in rek:
                        st.error(rek)
                    else:
                        st.info(rek)
            
            # --- GRAFIK PROBABILITAS ---
            st.write("---")
            st.write("📊 **Detail Probabilitas Semua Kategori:**")
            
            df_probs = pd.DataFrame({
                'Kategori': target_cols, 
                'Probabilitas (%)': [p * 100 for p in probs],
                'Batas Threshold (%)': [optimal_thresholds.get(l, 0.5) * 100 for l in target_cols]
            })
            st.bar_chart(df_probs.set_index('Kategori'))