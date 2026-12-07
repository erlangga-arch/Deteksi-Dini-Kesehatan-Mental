# 🧠 Deteksi Dini Kesehatan Mental (Indonesian Mental Health Early Detection)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Backbone](https://img.shields.io/badge/Backbone-IndoBERT-green.svg)](https://huggingface.co/indobenchmark/indobert-base-p1)
[![Task](https://img.shields.io/badge/Task-Multi--Label%20Classification-orange.svg)]()

An open-source Natural Language Processing (NLP) web application built with **Streamlit** and **PyTorch** for **multi-label mental health psychological indication classification** in Indonesian text, powered by a **Full Fine-Tuned IndoBERT** architecture and label-specific **optimal probability thresholds**.

---

## 📖 Overview

Mental health expressions on Indonesian social media often involve overlapping psychological states written in informal, unstructured language. Standard sentiment analysis tools typically reduce text into broad polarity classes (positive/negative/neutral), missing nuanced psychological indicators.

**Deteksi Dini Kesehatan Mental** addresses this gap by performing multi-label classification across **five psychological dimensions**:
- **Depression** (*Depresi*)
- **Anxiety** (*Kecemasan*)
- **Trauma** (*Trauma*)
- **Stress** (*Stres*)
- **Neutral** (*Netral*)

Originally developed as an undergraduate Computer Science thesis project and released as open-source software, this repository provides a complete, CPU-ready inference application for researchers, developers, and health-tech builders working on Indonesian NLP.

---

## ✨ Key Technical Highlights

- **Custom Full Fine-Tuned IndoBERT Architecture (`FullFineTunedIndoBERT`):** Fine-tunes all encoder layers of the local `bert_backbone` paired with a multi-layer classification head (`768 -> 512 -> 256 -> 5` with `LayerNorm`, `ReLU`, and `Dropout`) to capture subtle contextual cues, idioms, and informal Indonesian expressions.
- **Per-Label Optimal Threshold Calibration (`optimal_thresholds.json`):** Instead of relying on a naive `0.5` cutoff across all classes, the inference engine applies calibrated probability thresholds per label to handle class imbalance and optimize detection accuracy.
- **Interactive Streamlit Web Interface (`app.py`):** Features cached model loading (`@st.cache_resource`), real-time text analysis, actionable self-care/professional-help recommendations based on confidence levels, and interactive probability comparison charts.

---

## 📂 Repository Structure

```text
Deteksi-Dini-Kesehatan-Mental/
├── bert_backbone/            # Local IndoBERT pretrained configuration and tokenizer files
├── .gitattributes            # Git LFS / repository file attributes configuration
├── .gitignore                # Ignored environment and cache files
├── app.py                    # Main Streamlit web application & inference pipeline
├── model_ft_state_dict.pt    # Fine-tuned PyTorch model weights (state dictionary)
├── optimal_thresholds.json   # Calibrated per-label classification probability thresholds
├── requirements.txt          # Python package dependencies
├── LICENSE                   # MIT License
└── README.md                 # Project documentation
```

---

## 🏗️ Tech Stack

- **Language:** Python 3.9+
- **Deep Learning & NLP:** PyTorch (`torch`), Hugging Face `transformers`
- **Web Interface & Visualization:** Streamlit (`streamlit`), Pandas (`pandas`), NumPy (`numpy`)

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/erlangga-arch/Deteksi-Dini-Kesehatan-Mental.git
cd Deteksi-Dini-Kesehatan-Mental
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Streamlit Application
Ensure `bert_backbone/`, `model_ft_state_dict.pt`, and `optimal_thresholds.json` remain in the root directory alongside `app.py`, then launch the app:

```bash
streamlit run app.py
```

The application will open automatically in your browser at `http://localhost:8501`.

---

## ⚙️ How Inference Works

1. **Tokenization:** Input Indonesian text is tokenized using the local `bert_backbone` tokenizer (`max_length=128`).
2. **Forward Pass:** Tokens pass through the `FullFineTunedIndoBERT` encoder, extracting the `[CLS]` token representation (`last_hidden_state[:, 0, :]`) into the custom sequential classifier head (`model_ft_state_dict.pt`) on CPU.
3. **Sigmoid Activation & Thresholding:** Raw logits are transformed into independent probabilities via Sigmoid activation ($\sigma(x)$) and evaluated against label-specific cutoffs stored in `optimal_thresholds.json`.
4. **Contextual Guidance & Visualization:** Detected indicators trigger tiered activity/counseling recommendations alongside a bar chart comparing predicted probabilities against each class threshold.

---

## 🗺️ Open-Source Roadmap

- [ ] Refactor the `FullFineTunedIndoBERT` model and inference logic into a standalone, `pip`-installable Python package.
- [ ] Provide a containerized Docker image and REST API (FastAPI) endpoint for seamless integration into third-party applications.
- [ ] Add automated unit tests and GitHub Actions CI workflows.
- [ ] Expand support for longer text sequences and regional Indonesian dialects/slang.

---

## 🤝 Contributing

Contributions, bug reports, and feature suggestions are welcome! Feel free to open an [issue](https://github.com/erlangga-arch/Deteksi-Dini-Kesehatan-Mental/issues) or submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add new improvement'`)
4. Push to the Branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## ⚠️ Disclaimer

This software is developed strictly for **academic research, educational, and early-screening support purposes**. It is **not** a clinical diagnostic tool and must not replace professional psychological or medical evaluation.

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

## 👤 Author

**Muhammad Erlangga**
- GitHub: [@erlangga-arch](https://github.com/erlangga-arch)