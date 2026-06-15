import streamlit as st
import pandas as pd
import numpy as np
import pickle
import difflib
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from gtts import gTTS
import os
from dotenv import load_dotenv

# 🔌 Load environment variables
load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

# ==========================================
# 1. PAGE CONFIGURATION & STATE MANAGEMENT
# ==========================================
st.set_page_config(
    page_title="Dawai Saathi | AI Medicine Companion", 
    page_icon="💊", 
    layout="centered"  
)

if 'search_query' not in st.session_state:
    st.session_state.search_query = ""
if 'results' not in st.session_state:
    st.session_state.results = None

# ==========================================
# 2. BILINGUAL UI LOCALIZATION DICTIONARY
# ==========================================
ui_strings = {
    "తెలుగు (Telugu)": {
        "title": "💊 Dawai Saathi", 
        "subtitle": "మీ స్మార్ట్ మెడిసిన్ ప్రొఫైలర్ & అసిస్టెంట్", # Changed to "Your Smart Medicine Profiler & Assistant"
        "search_header": "🔍 Search Portal", 
        "placeholder": "ఉదాహరణకు: dolo 650, omez, cetirizine",
        "btn_analyze": "మెడిసిన్ ప్రొఫైల్‌ను విశ్లేషించండి",
        "findings": "📊 సిస్టమ్ ఫలితాలు",
        "match": "ఆటో-కరెక్టెడ్ మ్యాచ్:",
        "generic": "సక్రియ పదార్ధం (Generic Name):",
        "tech_details": "🔬 సాంకేతిక వివరాలు చూడండి",
        "form": "మందు రూపం (Form)",
        "route": "తీసుకునే విధానం (Route)",
        "voice_guidance": "🗣️ స్మార్ట్ ఫార్మసిస్ట్ వాయిస్ గైడెన్స్",
        "summary": "జనరేట్ చేయబడిన సారాంశం:",
        "play": "వినడానికి ప్లే బటన్ క్లిక్ చేయండి:",
        "how_to_use": "📌 ఎలా ఉపయోగించాలి:",
        "step1": "1. మందు పేరును టైప్ చేయండి లేదా ఎంచుకోండి.",
        "step2": "2. భద్రతా వర్గీకరణను తనిఖీ చేయండి.",
        "step3": "3. మీ భాషలో వాయిస్ సూచనలను వినండి.",
        "cabinet_title": "👩‍👧 అమ్మ మెడిసిన్ బాక్స్",
        "cabinet_caption": "సిస్టమ్‌ను పరీక్షించడానికి ఒక మందును ఎంచుకోండి:", # Changed to "Select a medicine to test the system"
        "not_found": "❌ మందు దొరకలేదు: ప్రస్తుత డేటాబేస్‌లో దీనికి నమ్మకమైన మ్యాచ్ కనుగొనబడలేదు."
    },
    "English": {
        "title": "💊 Dawai Saathi",
        "subtitle": "Your Data-Driven Medicine Assistant", # Removed the "AI-Powered" hype
        "search_header": "🔍 Search Portal",
        "placeholder": "e.g., dolo 650, omez, cetirizine",
        "btn_analyze": "Analyze Medicine Profile",
        "findings": "📊 System Findings",
        "match": "Auto-Corrected Match:",
        "generic": "Generic Name/Active Ingredient:",
        "tech_details": "🔬 View Technical Details",
        "form": "Form Factor",
        "route": "Administration Route",
        "voice_guidance": "🗣️ Smart Pharmacist Voice Guidance",
        "summary": "Generated Summary:",
        "play": "Click play below to listen:",
        "how_to_use": "📌 How to use:",
        "step1": "1. Type or select a medicine name.",
        "step2": "2. View safety classification.",
        "step3": "3. Listen to voice instructions.",
        "cabinet_title": "👩‍👧 Mom's Medicine Cabinet",
        "cabinet_caption": "Click a common medicine to test the system:", # Changed from "test the AI"
        "not_found": "❌ Medicine Not Found: We could not find a confident match in the database."
    }
}

with st.sidebar:
    st.markdown("### 🌐 UI Language / భాషను ఎంచుకోండి")
    lang_choice = st.radio(
        "Select App Language:",
        options=["తెలుగు (Telugu)", "English"],
        label_visibility="collapsed"
    )
    ln = ui_strings[lang_choice]

st.markdown("""
    <style>
    .main-title { font-size: 2.8rem; font-weight: 800; text-align: center; margin-bottom: 0.1rem; color: #0068C9; }
    .subtitle { font-size: 1.1rem; text-align: center; margin-bottom: 2rem; opacity: 0.7; font-weight: 500; }
    .stCard {
        background: #ffffff;
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 20px;
    }
    div[data-testid="stMetricContainer"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 10px 15px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD THE BRAINS (CACHED FOR SPEED)
# ==========================================
@st.cache_resource
def load_resources():
    df = pd.read_csv('medicines_clean.csv').fillna("")
    df['Generic Name'] = df['Generic Name'].astype(str).replace(r'\s+', ' ', regex=True).str.strip()
    df['Brand Name'] = df['Brand Name'].astype(str).replace(r'\s+', ' ', regex=True).str.strip()
    df['Search_Text'] = df['Brand Name'] + " " + df['Generic Name']
    
    with open('tfidf_vectorizer.pkl', 'rb') as f: matcher_vec = pickle.load(f)
    with open('tfidf_matrix.pkl', 'rb') as f: matcher_matrix = pickle.load(f)
    with open('classifier_vectorizer.pkl', 'rb') as f: class_vec = pickle.load(f)
    with open('risk_classifier_model.pkl', 'rb') as f: class_model = pickle.load(f)
        
    return df, matcher_vec, matcher_matrix, class_vec, class_model

df, matcher_vec, matcher_matrix, class_vec, class_model = load_resources()

# ==========================================
# 4. CORE ENGINE FUNCTIONS
# ==========================================
def clean_query(raw_query):
    query = raw_query.lower().strip()
    
    # 🇮🇳 THE "MOM TRANSLATOR" (Indian Brands -> Global Generics)
    indian_brands = {
        "dolo": "acetaminophen",
        "crocin": "acetaminophen",
        "calpol": "acetaminophen",
        "paracetamol": "acetaminophen",
        "brufen": "ibuprofen",
        "alerid": "cetirizine",
        "okacet": "cetirizine",
        "omez": "omeprazole",
        "pan 40": "pantoprazole",
        "pan": "pantoprazole",
        "moxikind": "amoxicillin",
        "azee": "azithromycin",
        "glycomet": "metformin",
        "thyronorm": "levothyroxine",
        "disprin": "aspirin",
        "voveran": "diclofenac",
        "benadryl": "diphenhydramine",
        "rantac": "ranitidine",
        "allegra": "fexofenadine"
    }
    
    for brand, generic in indian_brands.items():
        if brand in query:
            query = query.replace(brand, generic)
    
    noise_words = [
        'tablet', 'tablets', 'capsule', 'syrup', 'mg', 'ml', 'ip', 'bp', 
        'power', 'powder', 'cream', 'gel', 'ointment', 'drop', 'drops',
        '650', '500', '250', '200', '100', '40', '20', '10', '5'
    ]
    
    words = query.split()
    cleaned_words = [w for w in words if w not in noise_words]
    
    if len(cleaned_words) == 0:
        return query
    return " ".join(cleaned_words)

def get_best_match(raw_query):
    query = clean_query(raw_query)
    
    exact_match = df[(df['Generic Name'].str.lower() == query) | (df['Brand Name'].str.lower() == query)]
    if not exact_match.empty: return exact_match.iloc[0]

    partial_match = df[df['Generic Name'].str.lower().str.contains(query, regex=False, na=False) | 
                       df['Brand Name'].str.lower().str.contains(query, regex=False, na=False)]
    if not partial_match.empty: return df.loc[partial_match['Generic Name'].str.len().idxmin()]

    query_vec = matcher_vec.transform([query])
    similarity = cosine_similarity(query_vec, matcher_matrix)
    if np.max(similarity) < 0.40: return None
    return df.iloc[np.argmax(similarity)]

def predict_risk(row):
    for col in ['Product Type', 'Marketing Category']:
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip() != "":
            db_type = str(row[col]).upper()
            if 'OTC' in db_type: return "Low Risk (OTC) - Verified by FDA Database"
            elif 'PRESCRIPTION' in db_type or 'RX' in db_type: return "High Risk (Prescription Required) - Verified by FDA Database"

    generic_name = str(row['Generic Name']).lower()
    known_otc_drugs = ['cetirizine', 'paracetamol', 'ibuprofen', 'loratadine', 'aspirin', 'acetaminophen']
    if any(otc in generic_name for otc in known_otc_drugs): return "Low Risk (OTC) - AI Override"

    features = str(row['Generic Name']) + " " + str(row['Dosage Form']) + " " + str(row['Route'])
    x_new = class_vec.transform([features])
    return "High Risk (Prescription Required) - AI Prediction" if class_model.predict(x_new)[0] == 1 else "Low Risk (OTC) - AI Prediction"

def generate_bilingual_audio(api_key, row):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    prompt = f"""You are an expert pharmacist speaking to a patient.
    Analyze this medicine: "{row['Generic Name']}" (Brand: {row['Brand Name']}).
    
    Generate exactly 3 simple sentences explaining:
    1. Medical purpose / what it cures.
    2. How and when to safely take it.
    3. One primary safety warning.
    
    Output your response in exactly this format with a '---' structural break:
    [Provide the 3 clear sentences in plain English script here]
    ---
    [Provide the exact same 3 simple sentences translated into clean Telugu script here]
    
    Do not add markdown formatting or extra text."""

    # 🎯 Removed 'seed' to fix SDK compatibility error, kept temperature at 0.0 for determinism
    deterministic_config = {
        "temperature": 0.0
    }

    response = model.generate_content(prompt, generation_config=deterministic_config)
    parts = response.text.split('---')
    
    eng_text = parts[0].strip()
    tel_text = parts[1].strip() if len(parts) > 1 else "సారాంశం అందుబాటులో లేదు."

    eng_audio = "english_instructions.mp3"
    gTTS(text=eng_text, lang='en').save(eng_audio)
    
    tel_audio = "telugu_instructions.mp3"
    gTTS(text=tel_text, lang='te').save(tel_audio)
    
    return eng_text, tel_text, eng_audio, tel_audio

# ==========================================
# 5. SIDEBAR FUNCTIONALITY (MOM'S CABINET)
# ==========================================
with st.sidebar:
    st.markdown("---")
    st.markdown(f"### {ln['cabinet_title']}")
    st.caption(ln['cabinet_caption'])
    
    if st.button("💊 Dolo-650 (Paracetamol)", use_container_width=True):
        st.session_state.search_query = "dolo 650"
    if st.button("💊 Alerid (Cetirizine)", use_container_width=True):
        st.session_state.search_query = "alerid"
    if st.button("💊 Omez (Omeprazole)", use_container_width=True):
        st.session_state.search_query = "omez"
    if st.button("💊 Glycomet (Metformin)", use_container_width=True):
        st.session_state.search_query = "glycomet"
        
    st.markdown("---")
    st.markdown(f"### {ln['how_to_use']}")
    st.markdown(ln['step1'])
    st.markdown(ln['step2'])
    st.markdown(ln['step3'])

# ==========================================
# 6. MAIN CONTROLLER & APPLICATION CARD VIEW
# ==========================================
st.markdown(f'<div class="main-title">{ln["title"]}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="subtitle">{ln["subtitle"]}</div>', unsafe_allow_html=True)

st.markdown('<div class="stCard">', unsafe_allow_html=True)
st.markdown(f"### {ln['search_header']}")
user_input = st.text_input(
    "Search Field:", 
    value=st.session_state.search_query,
    placeholder=ln['placeholder'],
    label_visibility="collapsed"
)
search_clicked = st.button(ln['btn_analyze'], use_container_width=True, type="primary")
st.markdown('</div>', unsafe_allow_html=True)

if search_clicked and user_input:
    with st.spinner("🤖 Pipelines analyzing..."):
        matched_row = get_best_match(user_input)
        if matched_row is None:
            st.session_state.results = "NOT_FOUND"
        else:
            risk_status = predict_risk(matched_row)
            if GEMINI_KEY:
                try:
                    eng_txt, tel_txt, eng_aud, tel_aud = generate_bilingual_audio(GEMINI_KEY, matched_row)
                    st.session_state.results = {
                        'brand': matched_row['Brand Name'],
                        'generic': matched_row['Generic Name'],
                        'form': str(matched_row['Dosage Form']).title(),
                        'route': str(matched_row['Route']).title(),
                        'risk': risk_status,
                        'eng_text': eng_txt,
                        'tel_text': tel_txt,
                        'eng_audio': eng_aud,
                        'tel_audio': tel_aud
                    }
                except Exception as e:
                    st.error(f"LLM Engine Error: {e}")
            else:
                st.session_state.results = "OFFLINE"

if st.session_state.results == "NOT_FOUND":
    st.error(ln['not_found'])
elif st.session_state.results == "OFFLINE":
    st.warning("⚠️ Voice Engine Offline: GEMINI_API_KEY missing.")
elif isinstance(st.session_state.results, dict):
    res = st.session_state.results
    
    st.markdown(f"### {ln['findings']}")
    st.markdown('<div class="stCard">', unsafe_allow_html=True)
    st.markdown(f"#### **{ln['match']}** `{res['brand']}`")
    st.caption(f"**{ln['generic']}** {res['generic']}")
    
    with st.expander(ln['tech_details']):
        m_col1, m_col2 = st.columns(2)
        m_col1.metric(label=ln['form'], value=res['form'])
        m_col2.metric(label=ln['route'], value=res['route'])
        
    if "High Risk" in res['risk']:
        st.error(f"⚠️ {res['risk']}")
    else:
        st.success(f"✅ {res['risk']}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(f"### {ln['voice_guidance']}")
    st.markdown('<div class="stCard">', unsafe_allow_html=True)
    
    if lang_choice == "తెలుగు (Telugu)":
        st.markdown(f"✨ **{ln['summary']}**")
        st.info(res['tel_text'])
        st.markdown(f"🎵 **{ln['play']}**")
        st.audio(res['tel_audio'], format="audio/mp3")
    else:
        st.markdown(f"✨ **{ln['summary']}**")
        st.info(res['eng_text'])
        st.markdown(f"🎵 **{ln['play']}**")
        st.audio(res['eng_audio'], format="audio/mp3")
        
    st.markdown('</div>', unsafe_allow_html=True)