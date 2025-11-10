import streamlit as st
from PIL import Image, ImageEnhance
import numpy as np
import os
import random
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

st.set_page_config(page_title="A2 Digit Demo")

# ------------------ Загружаем и подготавливаем датасет ------------------
@st.cache_data(show_spinner=True)
def load_dataset(dataset_path="dataset"):
    X = []
    y = []
    for label in os.listdir(dataset_path):
        label_path = os.path.join(dataset_path, label)
        if os.path.isdir(label_path):
            for fname in os.listdir(label_path):
                fpath = os.path.join(label_path, fname)
                try:
                    img = Image.open(fpath).convert("L").resize((28,28))
                    X.append(np.array(img).flatten())
                    y.append(int(label))
                except:
                    pass
    return np.array(X), np.array(y)

X, y = load_dataset()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# обучаем KNN
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# ------------------ Streamlit session state ------------------
if "variants" not in st.session_state:
    st.session_state["variants"] = []
if "picked" not in st.session_state:
    st.session_state["picked"] = None

st.title("Handwritten Digit – A2 SOTA Demo")

# ------------------ Upload ------------------
uploaded = st.file_uploader("Upload your drawing", type=["png","jpg","jpeg"])

if uploaded and st.session_state["picked"] is None and len(st.session_state["variants"])==0:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Original input", width=300)
    
    if st.button("Generate 12 SOTA variants"):
        variants = []
        for _ in range(12):
            v = img.copy()
            v = v.rotate(random.randint(-20,20))
            v = ImageEnhance.Brightness(v).enhance(random.uniform(0.7,1.3))
            v = ImageEnhance.Contrast(v).enhance(random.uniform(0.7,1.3))
            variants.append(v)
        st.session_state["variants"] = variants

# ------------------ Show variants and pick ------------------
if st.session_state["variants"] and st.session_state["picked"] is None:
    st.subheader("Pick Best Variant")
    cols = st.columns(4)
    for i, v in enumerate(st.session_state["variants"]):
        with cols[i % 4]:
            st.image(v, caption=f"var {i}", width=100)
            if st.button(f"select {i}", key=f"sel_{i}"):
                st.session_state["picked"] = v

# ------------------ Prediction ------------------
if st.session_state["picked"]:
    st.subheader("Prediction")
    st.image(st.session_state["picked"], caption="Selected", width=200)
    
    if st.button("Run prediction", key="pred_btn"):
        t0 = time.time()
        img_gray = st.session_state["picked"].convert("L").resize((28,28))
        img_flat = np.array(img_gray).flatten().reshape(1,-1)
        
        pred_class = model.predict(img_flat)[0]
        latency = (time.time() - t0) * 1000
        
        st.write(f"Prediction: **digit_{pred_class}**")
        st.write(f"Latency: {latency:.1f} ms")
        
        # симулируем retrain + метрики
        st.button("Retrain on selected variant (simulated)", key="retrain_btn")
        y_pred_test = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred_test)
        f1 = f1_score(y_test, y_pred_test, average='macro')
        st.write(f"Accuracy vs A1 baseline (simulated): {acc*100:.2f}%")
        st.write(f"F1-score vs A1 baseline (simulated): {f1*100:.2f}%")
