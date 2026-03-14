import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from PIL import Image

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="PrediMaintenance Pro", page_icon="⚡", layout="wide")

# --- STYLE CSS AVANCÉ ---
def apply_custom_css(is_login=True):
    if is_login:
        bg_style = "linear-gradient(135deg, #1e3c72 0%, #2a5298 100%)"
    else:
        bg_style = "#0E1117"
        
    st.markdown(f"""
        <style>
        .stApp {{
            background: {bg_style} !important;
            color: #FFFFFF !important;
        }}
        h1, h2, h3, p, span, label, .stMarkdown, [data-testid="stMetricValue"] {{
            color: #FFFFFF !important;
        }}
        .custom-card {{
            background-color: rgba(255, 255, 255, 0.05);
            padding: 25px;
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 25px;
        }}
        .stButton>button {{
            background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%) !important;
            color: #1e3c72 !important;
            font-weight: bold !important;
            border-radius: 12px !important;
            border: none !important;
            box-shadow: 0 4px 15px rgba(0,242,254,0.3);
        }}
        [data-testid="stSidebar"] {{ background-color: #161B22 !important; border-right: 1px solid #30363d; }}
        </style>
        """, unsafe_allow_html=True)

# --- SYSTÈME DE CONNEXION ---
def login_system():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:
        apply_custom_css(is_login=True)
        _, col_login, _ = st.columns([1, 1.2, 1])
        with col_login:
            st.write("#")
            st.markdown("<div style='text-align: center;'><img src='https://cdn-icons-png.flaticon.com/512/2991/2991148.png' width='80'></div>", unsafe_allow_html=True)
            st.markdown("<h1 style='text-align: center;'>Accès Terminal</h1>", unsafe_allow_html=True)
            u = st.text_input("Identifiant", key="user_id")
            p = st.text_input("Mot de passe", type="password", key="user_pass")
            if st.button("SE CONNECTER"):
                if u == "admin" and p == "admin":
                    st.session_state.logged_in = True
                    st.rerun()
                else:
                    st.error("Identifiants incorrects.")
        return False
    return True

# --- CHARGEMENT DES DONNÉES ---
@st.cache_data
def load_data():
    # Remplacez "data.csv" par votre chemin de fichier
    return pd.read_csv("data.csv").drop_duplicates()

# --- APPLICATION PRINCIPALE ---
def main():
    apply_custom_css(is_login=False)
    df = load_data()
    X = df.drop('fail', axis=1)
    y = df['fail']

    with st.sidebar:
        try:
            img_p = Image.open("WhatsApp Image 2026-03-12 at 23.21.02.jpeg")
            st.image(img_p, width=100)
        except: st.write("👤 Admin Connecté")
        st.markdown("---")
        page = st.radio("MENU PRINCIPAL", ["🏠 Accueil", "📊 Dashboard", "🤖 Entraînement", "🔍 Diagnostic Live", "📜 Historique"])
        st.markdown("---")
        if st.button("Déconnexion"):
            st.session_state.logged_in = False
            st.rerun()

    # --- PAGE ACCUEIL ---
    if page == "🏠 Accueil":
        st.title("🏠 Système PrediMaintenance Pro")
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        col_img, col_txt = st.columns([0.8, 2])
        with col_img:
            # Nouvelle image colorée et petite
            st.image("https://cdn-icons-png.flaticon.com/512/7858/7858975.png", width=140)
        with col_txt:
            st.subheader("Surveillance Industrielle Intelligente")
            st.write("""
            Bienvenue dans votre terminal de gestion. Cette application utilise l'IA pour transformer 
            vos données capteurs en décisions stratégiques.
            
            **Explorez les fonctionnalités via le menu de gauche :**
            * **Dashboard** : Vue globale de la santé de vos machines.
            * **Entraînement** : Créez et optimisez vos propres modèles d'IA.
            * **Diagnostic Live** : Testez des scénarios en temps réel.
            * **Historique** : Archive complète des incidents détectés.
            """)
        st.markdown('</div>', unsafe_allow_html=True)

    # --- PAGE DASHBOARD ---
    elif page == "📊 Dashboard":
        st.title("📊 Analyses Statistique")
        st.write("Visualisez la distribution des données et les corrélations entre capteurs.")
        
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Points de Données", len(df), "📄")
        with c2: st.metric("Pannes Identifiées", df['fail'].sum(), "⚠️", delta_color="inverse")
        with c3: st.metric("Disponibilité", f"{(1-df['fail'].mean())*100:.1f}%", "✅")

        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.subheader("Matrice de Corrélation des Capteurs")
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#0E1117')
        sns.heatmap(df.corr(), annot=True, cmap="magma", ax=ax, annot_kws={"color": "white"})
        ax.tick_params(colors='white')
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    # --- PAGE ENTRAÎNEMENT ---
    elif page == "🤖 Entraînement":
        st.title("🤖 Laboratoire d'Apprentissage")
        st.write("Entraînez un modèle pour qu'il apprenne à reconnaître les signes d'une panne.")
        
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        algo = st.selectbox("Choisir l'algorithme à configurer", ["Random Forest", "Régression Logistique", "Régression Linéaire"])
        
        if st.button("LANCER L'ENTRAÎNEMENT"):
            st.write(f"⚙️ **Calcul des patterns pour : {algo}...**")
            if algo == "Random Forest":
                model = RandomForestClassifier().fit(X_train, y_train)
            elif algo == "Régression Logistique":
                sc = StandardScaler()
                model = LogisticRegression().fit(sc.fit_transform(X_train), y_train)
            else:
                model = LinearRegression().fit(X_train, y_train)
            
            y_pred = (model.predict(X_test) > 0.5).astype(int) if algo == "Régression Linéaire" else model.predict(X_test)
            
            st.success("🎯 Modèle entraîné avec succès !")
            res_col = st.columns(4)
            res_col[0].metric("Précision Globale", f"{accuracy_score(y_test, y_pred):.1%}")
            res_col[1].metric("Qualité (Précision)", f"{precision_score(y_test, y_pred):.1%}")
            res_col[2].metric("Sensibilité (Recall)", f"{recall_score(y_test, y_pred):.1%}")
            res_col[3].metric("Score F1", f"{f1_score(y_test, y_pred):.1%}")
        st.markdown('</div>', unsafe_allow_html=True)

    # --- PAGE DIAGNOSTIC LIVE ---
    elif page == "🔍 Diagnostic Live":
        st.title("🔍 Diagnostic en Temps Réel")
        st.write("Ajustez les curseurs pour simuler des données de capteurs et voir la prédiction de l'IA.")
        
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        col_sliders = st.columns(2)
        input_data = {}
        
        # Génération dynamique des sliders
        for i, col in enumerate(X.columns):
            with col_sliders[i % 2]:
                input_data[col] = st.slider(f"Capteur: {col}", float(df[col].min()), float(df[col].max()), float(df[col].mean()))
        
        # Utilisation d'un modèle pré-entraîné pour le live
        model_live = RandomForestClassifier().fit(X, y)
        prediction = model_live.predict_proba(pd.DataFrame([input_data]))[0][1]
        
        st.markdown("---")
        if prediction > 0.5:
            st.error(f"🚨 ALERTE : Risque de défaillance critique estimé à {prediction:.1%}")
        else:
            st.success(f"✅ OPÉRATIONNEL : État de santé machine stable (Risque : {prediction:.1%})")
        st.markdown('</div>', unsafe_allow_html=True)

    # --- PAGE HISTORIQUE ---
    elif page == "📜 Historique":
        st.title("📜 Historique des Pannes")
        st.write("Consultez et exportez la liste de tous les incidents détectés dans la base de données.")
        
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        fails_df = df[df['fail'] == 1]
        st.dataframe(fails_df, use_container_width=True)
        
        csv = fails_df.to_csv(index=False).encode('utf-8')
        st.download_button(label="📥 Télécharger l'historique (CSV)", data=csv, file_name='incidents_pannes.csv', mime='text/csv')
        st.markdown('</div>', unsafe_allow_html=True)

# Lancement
if login_system():
    main()