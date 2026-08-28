import streamlit as st
import joblib
import pandas as pd
import os

st.title('Predicción de Precios de Vivienda en California')
st.write('Esta aplicación predice el precio promedio de una vivienda utilizando un modelo de regresión lineal.')

# Definir la ruta del directorio donde se guardaron los archivos
output_dir = './preprocessed_data_and_model'

# Cargar el modelo y el escalador
try:
    model_path = os.path.join(output_dir, 'linear_regression_model.joblib')
    scaler_path = os.path.join(output_dir, 'minmax_scaler.joblib')

    loaded_model = joblib.load(model_path)
    loaded_scaler = joblib.load(scaler_path)
    st.success('Modelo y escalador cargados exitosamente.')
except Exception as e:
    st.error(f'Error al cargar el modelo o el escalador: {e}')
    st.stop()

# Interfaz de usuario para la entrada de características
st.sidebar.header('Introduce las Características de la Vivienda')

def user_input_features():
    MedInc = st.sidebar.slider('Ingreso Mediano (MedInc)', 0.0, 15.0, 3.87)
    HouseAge = st.sidebar.slider('Edad Mediana de la Casa (HouseAge)', 1.0, 52.0, 30.0)
    AveRooms = st.sidebar.slider('Promedio de Habitaciones (AveRooms)', 0.0, 15.0, 5.0)
    AveBedrms = st.sidebar.slider('Promedio de Dormitorios (AveBedrms)', 0.0, 5.0, 1.0)
    Population = st.sidebar.slider('Población (Population)', 0.0, 36000.0, 1800.0)
    AveOccup = st.sidebar.slider('Ocupación Promedio (AveOccup)', 0.0, 100.0, 3.0)
    Latitude = st.sidebar.slider('Latitud (Latitude)', 32.0, 42.0, 34.0)
    Longitude = st.sidebar.slider('Longitud (Longitude)', -125.0, -114.0, -118.0)

    data = {
        'MedInc': MedInc,
        'HouseAge': HouseAge,
        'AveRooms': AveRooms,
        'AveBedrms': AveBedrms,
        'Population': Population,
        'AveOccup': AveOccup,
        'Latitude': Latitude,
        'Longitude': Longitude
    }
    features = pd.DataFrame(data, index=[0])
    return features

df_input = user_input_features()

st.subheader('Valores de Entrada Seleccionados')
st.write(df_input)

# Escalar las entradas del usuario
scaled_input = loaded_scaler.transform(df_input)
scaled_input_df = pd.DataFrame(scaled_input, columns=df_input.columns)

# Realizar la predicción
if st.button('Predecir Precio'):
    prediction = loaded_model.predict(scaled_input_df)
    st.subheader('El Precio Promedio de la Vivienda Predicho es:')
    st.write(f'**${prediction[0] * 100000:,.2f}**') # Multiplicar por 100,000 para obtener el valor en dólares reales

st.markdown("""
--- 
**Nota Importante:** El modelo de regresión lineal fue entrenado con datos escalados. Es crucial que las nuevas entradas también sean escaladas usando el mismo `MinMaxScaler` para obtener predicciones precisas.
""")
