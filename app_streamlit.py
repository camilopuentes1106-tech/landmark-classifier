import streamlit as st
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import time

# --- Configuración de la página ---
st.set_page_config(page_title="Landmark Classifier", page_icon="📍", layout="centered")

# --- Carga del modelo optimizada (Caché interactivo) ---
@st.cache_resource
def load_model():
    return torch.jit.load('checkpoints/transfer_exported.pt')

model = load_model()
classes = model.class_names

# --- Interfaz Principal ---
st.title("Clasificador de Puntos de Referencia (Landmarks)")
st.caption("**Hecho por Juan Camilo Puentes**")
st.markdown("---")
st.markdown("Bienvenido a esta sencilla e interactiva aplicación web.")

# Sección agrupada e interactiva (Mejor diseño en Streamlit)
with st.expander("### Acerca del Modelo y Clases", expanded=False):
    st.markdown("""
    Esta aplicación utiliza la arquitectura convolucional **ResNet18**. Gracias a las técnicas de transferencia de aprendizaje (*transfer learning*), ha sido ajustada y entrenada específicamente para reconocer **50 clases únicas de puntos de referencia de todo el mundo**.
    """)

    formatted_classes = ", ".join([f"`{c}`" for c in classes])
    st.markdown("#### 📍 Clases Reconocidas por el Modelo:")
    st.markdown("El algoritmo está condicionado y fue entrenado exclusivamente para identificar las siguientes categorías exactas:")
    st.markdown(formatted_classes)

st.markdown("### Instrucciones para probar el algoritmo:")
st.markdown("""
Ve a un motor de búsqueda de imágenes (como Google Images) y busca fotografías de algunos de los puntos de referencia mencionados en la lista superior (por ejemplo, *05.Eiffel_Tower*, *10.Edinburgh_Castle*, *27.Colosseum*, etc.). Guarda un par de ejemplos en tu equipo informático y súbelos a esta aplicación para evaluar cómo se comporta nuestro modelo.

La aplicación analizará en vivo tu imagen y desplegará en pantalla el **TOP 5** de clases que el modelo considera más probables.
""")
st.markdown("---")

# --- Zona de Subida e Inferencia ---
uploaded_file = st.file_uploader("Sube una imagen de un landmark", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Mostrar la imagen
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Imagen a Clasificar', use_column_width=True)
    
    # 2. Botón ejecutor
    if st.button("Clasificar Imagen", type="primary"):
        # Barra de progreso propia de Streamlit
        progress_bar = st.progress(0, text="Preparando parámetros...")
        time.sleep(0.2)
        
        progress_bar.progress(30, text="Convirtiendo la imagen a tensores matemáticos...")
        timg = T.ToTensor()(img).unsqueeze_(0)
        time.sleep(0.2)
        
        progress_bar.progress(60, text="Pasando los datos por el modelo ResNet18...")
        softmax = model(timg).data.cpu().numpy().squeeze()
        time.sleep(0.2)
        
        progress_bar.progress(90, text="Ordenando las predicciones top...")
        idxs = np.argsort(softmax)[::-1]
        
        # Ocultar barra al terminar
        progress_bar.progress(100, text="¡Completado!")
        time.sleep(0.5)
        progress_bar.empty()
        
        # 3. Mostrar Resultados Hermosos
        st.subheader("🎉 Top 5 Resultados:")
        for i in range(5):
            p = softmax[idxs[i]]
            landmark_name = model.class_names[idxs[i]]
            # Formatear salida con porcentajes
            st.success(f"**{i+1}º Lugar:** {landmark_name} — Métrica de acierto (Probabilidad): {p:.2%}")

# --- Footer y Análisis Final ---
st.markdown("---")
st.markdown("""
## Análisis y Reflexiones sobre este Algoritmo
* **Usar transferencia** ayuda a que el modelo reconozca mejor los lugares **sin tener que entrenar todo desde cero**.
* **Funciona bien** cuando los landmarks tienen características claras o muy populares.
* **Solo reconoce las 50 clases del dataset**, entonces si le das algo distinto igual intenta predecir, **pero puede fallar**.
* **Puede confundirse** entre lugares que se parecen mucho, **por ejemplo, edificios similares**.
* **Depende bastante** de cómo entra la imagen dentro de estos: **tamaño, recorte, calidad**. Y si eso cambia mucho, **el resultado empeora**.
""")
