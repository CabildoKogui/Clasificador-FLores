
import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(layout="centered")

st.title('Clasificador de Flores Iris')
st.write('Introduce las características de la flor para predecir su especie.')

# --- Cargar el Modelo y el Codificador --- #
@st.cache_resource
def load_model():
    try:
        nn_model = joblib.load('/content/nn_model.joblib')
        return nn_model
    except FileNotFoundError:
        st.error("Error: El archivo 'nn_model.joblib' no se encontró. Asegúrate de que está en '/content/'.")
        return None
    except Exception as e:
        st.error(f"An error occurred while loading the model: {e}")
        return None

@st.cache_resource
def load_label_encoder():
    try:
        label_encoder = joblib.load('/content/label_encoder_species.joblib')
        return label_encoder
    except FileNotFoundError:
        st.error("Error: El archivo 'label_encoder_species.joblib' no se encontró. Asegúrate de que está en '/content/'.")
        return None
    except Exception as e:
        st.error(f"An error occurred while loading the label encoder: {e}")
        return None

nn_model = load_model()
label_encoder_species = load_label_encoder()

if nn_model is not None and label_encoder_species is not None:
    # --- Sliders para la entrada de datos --- #
    st.sidebar.header('Características de la Flor')
    sepal_length = st.sidebar.slider('Longitud del sépalo (cm)', 4.0, 8.0, 5.8)
    sepal_width = st.sidebar.slider('Ancho del sépalo (cm)', 2.0, 4.5, 3.0)
    petal_length = st.sidebar.slider('Longitud del pétalo (cm)', 1.0, 7.0, 4.0)
    petal_width = st.sidebar.slider('Ancho del pétalo (cm)', 0.1, 2.5, 1.3)

    # --- Preparar los datos de entrada --- #
    input_data = pd.DataFrame({
        'sepal length (cm)': [sepal_length],
        'sepal width (cm)': [sepal_width],
        'petal length (cm)': [petal_length],
        'petal width (cm)': [petal_width]
    })

    st.subheader('Características ingresadas:')
    st.write(input_data)

    # --- Botón de Predicción --- #
    if st.button('Clasificar Flor'):
        with st.spinner('Clasificando...'):
            # Hacer la predicción
            prediction_numeric = nn_model.predict(input_data)

            # Manejar el caso de que la predicción sea un array de 2D (probabilidades)
            if prediction_numeric.ndim > 1 and prediction_numeric.shape[1] > 1:
                prediction_numeric = np.argmax(prediction_numeric, axis=1)

            # Decodificar si el modelo predice números, o usar directamente si predice strings
            # Aquí asumimos que el modelo puede devolver el string directamente o un valor numérico que el encoder puede invertir
            try:
                predicted_species = label_encoder_species.inverse_transform(prediction_numeric)
                final_prediction = predicted_species[0]
            except ValueError: # Esto ocurre si prediction_numeric ya es un string
                final_prediction = prediction_numeric[0]

            st.success(f'La flor clasificada es: **{final_prediction}**')
else:
    st.warning("No se pudo cargar el modelo o el codificador de etiquetas. Por favor, verifica los mensajes de error anteriores.")
