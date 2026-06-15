# 💊 Dawai Saathi: Bilingual AI Medicine Assistant

Dawai Saathi is a data-driven, bilingual (Telugu/English) medical assistant designed to bridge the gap between complex global pharmaceutical labels and everyday users (specifically Indian households). 

This application is built on a hybrid architecture: a **70% Data Science/NLP pipeline** for precise information retrieval, and a **30% Generative AI layer** for empathetic, deterministic voice synthesis.

## 🚀 System Architecture

### 🧠 Layer 1: NLP Noise Filtering & Translation
* **The "Mom Translator":** Pre-processes user input by stripping common stopwords (tablet, mg, syrup) and mapping localized Indian brand names (e.g., *Dolo-650*) to their FDA generic equivalents (e.g., *Acetaminophen*).

### 📊 Layer 2: The TF-IDF Search & Machine Learning Engine
* **Fuzzy Search via TF-IDF:** Traditional SQL searches fail when users misspell drugs (e.g., *citrizen* instead of *cetirizine*). I built a custom search engine using **TF-IDF Vectorization (Term Frequency-Inverse Document Frequency)** combined with **Cosine Similarity**. This maps the mathematical distance between character n-grams, allowing the system to auto-correct severe typos.
* **Confidence Thresholding:** The TF-IDF engine is safeguarded by a 40% cosine similarity threshold to prevent dangerous drug misclassifications.
* **Predictive Risk Classifier:** Deploys a trained `RandomForestClassifier` to predict whether an unknown drug is OTC or Prescription-only based on route and dosage form features.

### 🤖 Layer 3: Generative AI Synthesis
* **Deterministic Prompt Engineering:** Integrates Google's **Gemini 2.5 Flash** to synthesize simple, 3-sentence medical summaries. Enforces absolute idempotency by locking the `temperature` parameter to `0.0`, eliminating hallucination risks in healthcare contexts.
* **Dual-Language Audio Pipeline:** Executes a structured prompt to fetch both English and Telugu translations in a single API call. Uses `gTTS` to generate immediate `.mp3` playback.

## 🛠️ Tech Stack
* **Frontend:** Streamlit (Custom CSS, Glassmorphism UI, Session State)
* **Data Science (Layer 2):** Scikit-Learn (TF-IDF, Random Forest), Pandas, NumPy
* **AI/LLM:** Google Generative AI (Gemini API)
* **Audio:** gTTS (Google Text-to-Speech)

## 💻 Local Installation & Setup
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file and add your API Key: `GEMINI_API_KEY=your_key_here`
4. **Initialize Layer 2:** Run `python train_engine.py` to generate the TF-IDF matrices and ML `.pkl` weights.
5. Run the app: `streamlit run app.py`