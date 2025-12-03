# heart_ml_app.py
"""
Heart Disease – ML Demo

Piccola applicazione Streamlit che:
- carica un dataset pubblico su malattia cardiaca
- allena un modello binario (malattia sì/no)
- mostra alcune metriche di performance
- permette di fare una previsione per un singolo paziente
"""
import streamlit as st
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# *PAGE CONFIG 
st.set_page_config(page_title="Heart Disease – ML Demo", layout="wide", page_icon="❤️")

# *SIDEBAR - IPERPARAMETRI -------------------------------------------
st.sidebar.header("🎛️ Iperparametri del Modello")

st.sidebar.markdown(
    "Regola questi parametri per vedere come influenzano "
    "l'overfitting del modello."
)

max_depth = st.sidebar.slider(
    "max_depth (profondità alberi)",
    min_value=1,
    max_value=20,
    value=10,
    step=1,
    help="Limita la profondità massima degli alberi. Valori bassi = modello più semplice, meno overfitting.",
)

min_samples_leaf = st.sidebar.slider(
    "min_samples_leaf (campioni per foglia)",
    min_value=1,
    max_value=30,
    value=5,
    step=1,
    help="N° minimo di campioni in ogni foglia. Valori alti = modello più semplice, meno overfitting.",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "💡 **Suggerimento:** prova a aumentare `min_samples_leaf` "
    "o ridurre `max_depth` per ridurre l'overfitting."
)

# *VARS  -----------------------------------------------------------
# Data path
DATA_PATH = Path("data/health/heart.csv")

# Cols selezionate come feature
FEATURE_COLS = ["age", "trestbps", "chol", "thalch", "oldpeak"]

# Etichette leggibili in italiano per l'UI
FEATURE_LABELS = {
    "age": "Età (anni)",
    "trestbps": "Pressione a riposo (mm Hg)",
    "chol": "Colesterolo (mg/dl)",
    "thalch": "Freq. cardiaca max (bpm)",
    "oldpeak": "Depressione ST (oldpeak)",
}
TARGET_LABEL = "Presenza di malattia (target)"

# *UTILS -----------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    """Legge il csv e crea la colonna target binaria."""
    df = pd.read_csv(DATA_PATH)

    # num: 0 = sano, 1–4 = malattia
    df["target"] = (df["num"] > 0).astype(int)

    cols = FEATURE_COLS + ["target"]
    return df[cols]


@st.cache_resource
def train_model(df: pd.DataFrame, max_depth: int, min_samples_leaf: int):
    """
    Allena un RandomForest e calcola:
    - accuracy su train e test
    - baseline (classe più frequente)
    - importanza delle feature
    """
    X = df[FEATURE_COLS]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)

    # baseline: predire sempre la classe più frequente
    majority_class = int(y_test.value_counts().idxmax())
    baseline_pred = [majority_class] * len(y_test)
    baseline_acc = accuracy_score(y_test, baseline_pred) # calcola acc se y_pred fosse sempre 1 = malato contro y_true

    metrics = {
        "acc_train": acc_train,
        "acc_test": acc_test,
        "baseline_acc": baseline_acc,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "gap": acc_train - acc_test,  # gap per misurare overfitting
    }

    # importanza delle feature
    fi = pd.Series(
        model.feature_importances_,
        index=[FEATURE_LABELS[c] for c in FEATURE_COLS],
    ).sort_values(ascending=True)

    return model, metrics, fi


######################################################################
# ------------------------------ ST APP ---------------------------- #
######################################################################

df = load_data()

st.title("❤️ Heart Disease – ML Demo")
st.caption(
    "Esempio didattico: modello binario (malattia sì/no) su 5 feature "
    "numeriche. Non è uno strumento medico reale."
)

# *PANORAMICA --------------------------------------------------------

st.subheader("🔍 Panoramica del dataset")

col_a, col_b, col_c = st.columns(3)

n_patients = len(df)
positive_rate = df["target"].mean()

col_a.metric("Numero pazienti", n_patients)
col_b.metric("Con malattia (%)", f"{positive_rate:.1%}")
col_c.metric(
    "Sani vs malati",
    f"{(1 - positive_rate):.1%} sani / {positive_rate:.1%} malati",
)

with st.expander("Mostra prime righe del dataset"):
    st.dataframe(df.head())

# *ESPLORAZIONE VARIABILI --------------------------------------------

st.subheader("📊 Esplorazione delle variabili")

st.markdown(
    "**Domande:** La variabile ha una distribuzione normale? Ci sono outlier?"
)

# Selectbox per scegliere la variabile
selected_col = st.selectbox(
    "Seleziona una variabile da esplorare",
    options=FEATURE_COLS,
    format_func=lambda x: FEATURE_LABELS[x],
)

selected_label = FEATURE_LABELS[selected_col]

# Due colonne per i grafici
col_hist, col_violin = st.columns(2)

# --- Istogramma distribuzione ---
with col_hist:
    st.markdown(f"**Distribuzione: {selected_label}**")
    
    fig_hist, ax_hist = plt.subplots(figsize=(5, 4))
    
    # Istogramma con KDE per vedere se è normale
    sns.histplot(
        data=df,
        x=selected_col,
        kde=True,
        bins=20,
        ax=ax_hist,
        color="steelblue",
        edgecolor="white",
    )
    
    # Linee verticali per media e mediana
    mean_val = df[selected_col].mean()
    median_val = df[selected_col].median()
    
    ax_hist.axvline(mean_val, color="red", linestyle="--", linewidth=2, label=f"Media: {mean_val:.1f}")
    ax_hist.axvline(median_val, color="green", linestyle="-", linewidth=2, label=f"Mediana: {median_val:.1f}")
    
    ax_hist.set_xlabel(selected_label)
    ax_hist.set_ylabel("Frequenza")
    ax_hist.set_title(f"Istogramma di {selected_label}")
    ax_hist.legend(fontsize=8)
    plt.tight_layout()
    
    st.pyplot(fig_hist)
    
    # Suggerimento sulla normalità
    skewness = df[selected_col].skew()
    if abs(skewness) < 0.5:
        skew_msg = "✅ Distribuzione approssimativamente simmetrica (skewness bassa)"
    elif skewness > 0:
        skew_msg = "⚠️ Distribuzione asimmetrica a destra (coda verso valori alti)"
    else:
        skew_msg = "⚠️ Distribuzione asimmetrica a sinistra (coda verso valori bassi)"
    
    st.caption(f"Skewness: {skewness:.2f} → {skew_msg}")

# --- Violin plot sani vs malati ---
with col_violin:
    st.markdown(f"**Confronto Sani vs Malati: {selected_label}**")
    
    fig_violin, ax_violin = plt.subplots(figsize=(5, 4))
    
    # Creiamo una colonna leggibile per il target
    df_plot = df.copy()
    df_plot["Stato"] = df_plot["target"].map({0: "Sano", 1: "Malato"})
    
    sns.violinplot(
        data=df_plot,
        x="Stato",
        y=selected_col,
        palette={"Sano": "lightgreen", "Malato": "salmon"},
        ax=ax_violin,
    )
    
    # Aggiungiamo i punti per vedere gli outlier
    sns.stripplot(
        data=df_plot,
        x="Stato",
        y=selected_col,
        color="black",
        alpha=0.3,
        size=3,
        ax=ax_violin,
    )
    
    ax_violin.set_xlabel("Stato del paziente")
    ax_violin.set_ylabel(selected_label)
    ax_violin.set_title(f"{selected_label} per stato di salute")
    plt.tight_layout()
    
    st.pyplot(fig_violin)
    
    # Calcolo differenza tra gruppi
    mean_sani = df[df["target"] == 0][selected_col].mean()
    mean_malati = df[df["target"] == 1][selected_col].mean()
    diff_pct = ((mean_malati - mean_sani) / mean_sani) * 100
    
    if abs(diff_pct) > 10:
        diff_msg = f"📌 Differenza significativa: i malati hanno in media {abs(diff_pct):.1f}% {'in più' if diff_pct > 0 else 'in meno'}"
    else:
        diff_msg = "📌 Differenza contenuta tra i due gruppi"
    
    st.caption(diff_msg)

# --- Tabella statistiche descrittive ---
st.markdown(f"**Statistiche descrittive: {selected_label}**")

# Calcoliamo le statistiche richieste
serie = df[selected_col]
stats = {
    "Minimo": serie.min(),
    "1° Quartile (Q1)": serie.quantile(0.25),
    "Mediana (Q2)": serie.median(),
    "3° Quartile (Q3)": serie.quantile(0.75),
    "Massimo": serie.max(),
    "Media": serie.mean(),
    "Deviazione Std": serie.std(),
}

# Calcoliamo IQR e limiti per outlier
q1 = stats["1° Quartile (Q1)"]
q3 = stats["3° Quartile (Q3)"]
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

# Contiamo gli outlier
n_outliers = ((serie < lower_bound) | (serie > upper_bound)).sum()
stats["IQR"] = iqr
stats["Limite inferiore (Q1 - 1.5×IQR)"] = lower_bound
stats["Limite superiore (Q3 + 1.5×IQR)"] = upper_bound
stats["N° Outlier"] = n_outliers

# Creiamo il DataFrame per la visualizzazione
stats_df = pd.DataFrame({
    "Statistica": stats.keys(),
    "Valore": [f"{v:.2f}" if isinstance(v, float) else v for v in stats.values()]
})

col_stats, col_outlier = st.columns([2, 1])

with col_stats:
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

with col_outlier:
    if n_outliers > 0:
        st.warning(f"⚠️ Rilevati **{n_outliers} outlier** per questa variabile (valori fuori dall'intervallo [{lower_bound:.1f}, {upper_bound:.1f}])")
    else:
        st.success("✅ Nessun outlier rilevato (metodo IQR)")

st.markdown("---")

# * RF PERFORMANCE ---------------------------------------------------

model, metrics, feature_importances = train_model(df, max_depth, min_samples_leaf)

st.subheader("📏 Performance del modello")

col1, col2, col3 = st.columns(3)
col1.metric("Accuracy su train", f"{metrics['acc_train']:.2%}")
col2.metric("Accuracy su test", f"{metrics['acc_test']:.2%}")
col3.metric(
    "Baseline (classe più frequente)",
    f"{metrics['baseline_acc']:.2%}",
)

st.caption(
    "Se l'accuracy su test è simile a quella su train e migliore della "
    "baseline, il modello sta generalizzando in modo ragionevole."
)

# --- BARRA OVERFITTING ---
st.markdown("#### 🎯 Analisi Overfitting")

gap = metrics["gap"]
acc_train = metrics["acc_train"]
acc_test = metrics["acc_test"]

col_bar1, col_bar2 = st.columns([2, 1])

with col_bar1:
    # Visualizziamo train e test accuracy come barre affiancate
    fig_gap, ax_gap = plt.subplots(figsize=(6, 2.5))
    
    bars = ax_gap.barh(
        ["Test", "Train"],
        [acc_test, acc_train],
        color=["#2ecc71", "#3498db"],
        height=0.5,
    )
    
    # Aggiungiamo le etichette
    for bar, val in zip(bars, [acc_test, acc_train]):
        ax_gap.text(
            val + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{val:.1%}",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    
    # Linea della baseline
    ax_gap.axvline(
        metrics["baseline_acc"],
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Baseline: {metrics['baseline_acc']:.1%}",
    )
    
    ax_gap.set_xlim(0, 1.1)
    ax_gap.set_xlabel("Accuracy")
    ax_gap.set_title(f"Gap Train-Test: {gap:.1%}")
    ax_gap.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    
    st.pyplot(fig_gap)

with col_bar2:
    # Valutazione del gap
    st.markdown("**Valutazione del modello**")
    
    # Regole per valutare l'overfitting
    if gap < 0.05:
        st.success("✅ **Ottimo!** Gap < 5%")
        st.caption("Il modello generalizza bene. Train e test sono molto vicini.")
    elif gap < 0.10:
        st.warning("⚠️ **Accettabile.** Gap 5-10%")
        st.caption("Leggero overfitting. Considera di aumentare `min_samples_leaf`.")
    else:
        st.error("❌ **Overfitting!** Gap > 10%")
        st.caption("Il modello memorizza i dati. Riduci `max_depth` o aumenta `min_samples_leaf`.")
    
    # Confronto con baseline
    if acc_test > metrics["baseline_acc"] + 0.05:
        st.info(f"📈 Il modello batte la baseline di **{(acc_test - metrics['baseline_acc']):.1%}**")
    else:
        st.warning("⚠️ Il modello non migliora molto rispetto alla baseline")

# Mostriamo i parametri correnti nella sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("**📊 Risultati attuali:**")
st.sidebar.write(f"- Accuracy Train: **{acc_train:.1%}**")
st.sidebar.write(f"- Accuracy Test: **{acc_test:.1%}**")
st.sidebar.write(f"- Gap: **{gap:.1%}**")

if gap < 0.05:
    st.sidebar.success("✅ Buon bilanciamento!")
elif gap < 0.10:
    st.sidebar.warning("⚠️ Leggero overfitting")
else:
    st.sidebar.error("❌ Overfitting")

# *CORR & FEATURE IMPORTANCE -----------------------------------------

st.subheader("📈 Correlazioni e importanza delle variabili")

col_corr, col_imp = st.columns(2)

with col_corr:
    st.markdown("**Correlazione tra variabili e target**")

    # Rename cols for corr matrix plot
    df_corr = df.copy()
    rename_map = {col: FEATURE_LABELS[col] for col in FEATURE_COLS}
    rename_map["target"] = TARGET_LABEL
    df_corr = df_corr.rename(columns=rename_map)

    # compute corr matrix
    corr = df_corr.corr()

    # corr matrix heatmap with sns
    fig_corr, ax_corr = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=ax_corr,
    )
    ax_corr.set_title("Matrice di correlazione")
    st.pyplot(fig_corr)

with col_imp:
    st.markdown("**Importanza delle variabili (RandomForest)**")

    # Plot feature importances barchart with matplotlib
    fig_imp, ax_imp = plt.subplots(figsize=(5, 4))
    feature_importances.plot(kind="barh", ax=ax_imp)
    ax_imp.set_xlabel("Importanza (Gini)")
    ax_imp.set_ylabel("Variabile")
    ax_imp.set_title("Importanza delle variabili")
    plt.tight_layout()
    st.pyplot(fig_imp)

# *ANALISI VARIABILE PIÙ IMPORTANTE ----------------------------------

st.markdown("---")
st.markdown("#### 🔬 Focus sulla variabile più importante")

# Troviamo la variabile più importante
most_important_label = feature_importances.idxmax()
most_important_value = feature_importances.max()

# Reverse lookup: da etichetta italiana a nome colonna
LABEL_TO_COL = {v: k for k, v in FEATURE_LABELS.items()}
most_important_col = LABEL_TO_COL[most_important_label]

st.markdown(
    f"La variabile più importante per il modello è **{most_important_label}** "
    f"(importanza: {most_important_value:.3f})"
)

col_box, col_stats = st.columns(2)

with col_box:
    st.markdown(f"**Distribuzione di {most_important_label} per stato di salute**")
    
    # Prepariamo i dati
    df_focus = df.copy()
    df_focus["Stato"] = df_focus["target"].map({0: "Sano", 1: "Malato"})
    
    fig_focus, ax_focus = plt.subplots(figsize=(5, 4))
    
    # Boxplot con punti sovrapposti
    sns.boxplot(
        data=df_focus,
        x="Stato",
        y=most_important_col,
        palette={"Sano": "#2ecc71", "Malato": "#e74c3c"},
        ax=ax_focus,
    )
    sns.stripplot(
        data=df_focus,
        x="Stato",
        y=most_important_col,
        color="black",
        alpha=0.3,
        size=4,
        ax=ax_focus,
    )
    
    ax_focus.set_xlabel("Stato del paziente")
    ax_focus.set_ylabel(most_important_label)
    ax_focus.set_title(f"{most_important_label}: Sani vs Malati")
    plt.tight_layout()
    
    st.pyplot(fig_focus)

with col_stats:
    st.markdown("**Analisi comparativa**")
    
    # Calcoliamo le statistiche per gruppo
    mean_sani = df[df["target"] == 0][most_important_col].mean()
    mean_malati = df[df["target"] == 1][most_important_col].mean()
    std_sani = df[df["target"] == 0][most_important_col].std()
    std_malati = df[df["target"] == 1][most_important_col].std()
    
    # Tabella comparativa
    comparison_df = pd.DataFrame({
        "Statistica": ["Media", "Deviazione Std", "Mediana", "Min", "Max"],
        "Sani": [
            f"{mean_sani:.1f}",
            f"{std_sani:.1f}",
            f"{df[df['target'] == 0][most_important_col].median():.1f}",
            f"{df[df['target'] == 0][most_important_col].min():.1f}",
            f"{df[df['target'] == 0][most_important_col].max():.1f}",
        ],
        "Malati": [
            f"{mean_malati:.1f}",
            f"{std_malati:.1f}",
            f"{df[df['target'] == 1][most_important_col].median():.1f}",
            f"{df[df['target'] == 1][most_important_col].min():.1f}",
            f"{df[df['target'] == 1][most_important_col].max():.1f}",
        ],
    })
    
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    
    # Risposta alla domanda: più alta o più bassa nei malati?
    diff = mean_malati - mean_sani
    diff_pct = (diff / mean_sani) * 100 if mean_sani != 0 else 0
    
    st.markdown("---")
    st.markdown("**🤔 Nei malati questa variabile è più alta o più bassa?**")
    
    if diff > 0:
        direction = "PIÙ ALTA"
        icon = "📈"
    else:
        direction = "PIÙ BASSA"
        icon = "📉"
    
    st.markdown(
        f"{icon} Nei malati **{most_important_label}** è **{direction}** "
        f"rispetto ai sani ({diff:+.1f}, ovvero {diff_pct:+.1f}%)"
    )
    
    # Interpretazione clinica (basata sulla variabile)
    st.markdown("---")
    st.markdown("**💡 Ha senso clinicamente?**")
    
    interpretations = {
        "age": (
            "Sì, l'età è un fattore di rischio noto. "
            "Con l'avanzare dell'età aumenta il rischio cardiovascolare."
        ),
        "trestbps": (
            "Sì, la pressione alta (ipertensione) è un fattore di rischio "
            "ben documentato per le malattie cardiache."
        ),
        "chol": (
            "Dipende. Il colesterolo alto è un fattore di rischio, ma la relazione "
            "non è sempre lineare (conta anche HDL vs LDL)."
        ),
        "thalch": (
            "Sì, una frequenza cardiaca massima più bassa durante lo sforzo "
            "può indicare una ridotta capacità cardiaca."
        ),
        "oldpeak": (
            "Sì, la depressione del segmento ST durante l'esercizio è un "
            "indicatore classico di ischemia miocardica."
        ),
    }
    
    interpretation = interpretations.get(
        most_important_col,
        "Verifica con un esperto di dominio se questa relazione ha senso."
    )
    
    st.info(interpretation)

# *FORM PAZIENTE ----------------------------------------------------

st.subheader("🧪 Inserisci i dati del paziente")

cols = st.columns(3)
user_input: dict[str, float] = {}

for i, col_name in enumerate(FEATURE_COLS):
    serie = df[col_name]
    min_val = float(serie.min())
    max_val = float(serie.max())
    default = float(serie.median()) # settiamo il valore di deafault sulla mediana

    label = FEATURE_LABELS[col_name]

    with cols[i % 3]: # <---- watch out
        # prenndiamo lo user input con number input di streamlit
        user_input[col_name] = st.number_input(
            label,
            min_value=min_val,
            max_value=max_val,
            value=default,
        )

if st.button("Predici rischio"):
    input_df = pd.DataFrame([user_input])
    proba = model.predict_proba(input_df)[0]
    pred = int(proba[1] > 0.5)

    col_res1, col_res2 = st.columns(2)
    label_risk = "ALTO" if pred == 1 else "BASSO"
    col_res1.metric("Rischio stimato", label_risk)
    col_res2.metric("Probabilità di malattia", f"{proba[1]:.1%}")

    st.write("Valori inseriti:")
    pretty_input = {FEATURE_LABELS[k]: v for k, v in user_input.items()}
    st.json(pretty_input)

    st.info(
        "⚠️ Esempio didattico su un dataset pubblico. "
        "Non è uno strumento clinico e non va usato per decisioni reali."
    )