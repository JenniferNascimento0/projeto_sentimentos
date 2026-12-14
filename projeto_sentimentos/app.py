
import streamlit as st
import torch
import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Configuração da página
st.set_page_config(
    page_title="Análise de Sentimentos",
    page_icon="📊",
    layout="centered"
)

# Caminho do modelo treinado
CAMINHO_MODELO = "./modelo_bertimbau/modelo_bertimbau"

# Carregamento do modelo
@st.cache_resource
def carregar_modelo():
    tokenizer = AutoTokenizer.from_pretrained(CAMINHO_MODELO)
    model = AutoModelForSequenceClassification.from_pretrained(CAMINHO_MODELO)
    model.eval()
    return tokenizer, model

tokenizer, model = carregar_modelo()

# Classes do modelo
ROTULOS = {
    0: "Negativo",
    1: "Neutro",
    2: "Positivo"
}

# Interface
st.title("Análise de Sentimentos")
st.write(
    "Insira um tweet para identificar seu sentimento "
    "com o modelo BERTimbau."
)

texto = st.text_area(
    "Digite ou cole o texto:",
    placeholder="Ex.: Estou muito feliz com essa novidade!",
    height=150
)

if st.button("Analisar sentimento", type="primary"):
    if not texto.strip():
        st.warning("Digite um texto antes de analisar.")
    else:
        inicio = time.perf_counter()

        entradas = tokenizer(
            texto,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            saida = model(**entradas)
            probabilidades = torch.softmax(saida.logits, dim=1)
            indice = torch.argmax(probabilidades, dim=1).item()

        tempo = time.perf_counter() - inicio

        sentimento = ROTULOS[indice]
        confianca = probabilidades[0][indice].item() * 100

        st.subheader("Resultado da análise")

        if sentimento == "Positivo":
            st.success(f"Sentimento identificado: {sentimento}")
        elif sentimento == "Negativo":
            st.error(f"Sentimento identificado: {sentimento}")
        else:
            st.info(f"Sentimento identificado: {sentimento}")

        st.metric("Confiança da previsão", f"{confianca:.2f}%")
        st.metric("Tempo de inferência", f"{tempo:.3f} segundos")

        st.caption(
            "Classificação experimental baseada no modelo BERTimbau. "
            "A confiança representa a probabilidade estimada pelo modelo."
        )
