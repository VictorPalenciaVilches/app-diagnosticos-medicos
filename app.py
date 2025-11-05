"""
Aplicación Streamlit para predicción de diagnósticos médicos
Ejecutar: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support
import seaborn as sns
import matplotlib.pyplot as plt
import base64

from model_utils import (
    preprocess_data, train_models, select_best_model,
    prepare_features_for_prediction, predict_diagnosis,
    get_confidence_level, DIAGNOSIS_MAP, DIAGNOSIS_COLORS,
    RANDOM_STATE
)
from sklearn.model_selection import train_test_split

# Configuración de la página
st.set_page_config(
    page_title="Sistema de Predicción de Diagnósticos Médicos",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inicializar session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'best_model' not in st.session_state:
    st.session_state.best_model = None
if 'best_model_name' not in st.session_state:
    st.session_state.best_model_name = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'use_scaled' not in st.session_state:
    st.session_state.use_scaled = False
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = []
if 'numeric_cols' not in st.session_state:
    st.session_state.numeric_cols = []
if 'model_metrics' not in st.session_state:
    st.session_state.model_metrics = {}
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'y_pred' not in st.session_state:
    st.session_state.y_pred = None

# Sidebar para navegación
st.sidebar.title(" Navegación")
st.sidebar.markdown("---")

# Opciones de navegación
if st.session_state.model_trained:
    page = st.sidebar.radio(
        "Selecciona una página:",
        ["Cargar y Entrenar Modelo", "Predicción Individual", "Predicción por Lotes"]
    )
else:
    page = "Cargar y Entrenar Modelo"
    st.sidebar.info(" Entrena un modelo primero para acceder a las otras páginas")
    st.sidebar.radio(
        "Página actual:",
        ["Cargar y Entrenar Modelo"],
        disabled=True
    )

# PÁGINA 1: CARGAR Y ENTRENAR MODELO
if page == "Cargar y Entrenar Modelo":
    st.title(" Cargar Dataset y Entrenar Modelo")
    st.markdown("---")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Sube el archivo CSV o Excel con el dataset",
        type=['csv', 'xlsx', 'xls'],
        help="El archivo debe contener la columna 'diagnosis' como variable objetivo"
    )
    
    if uploaded_file is not None:
        try:
            # Cargar archivo
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.success(f" Archivo cargado: {len(df)} registros, {len(df.columns)} columnas")
            
            # Vista previa
            with st.expander(" Vista previa del dataset"):
                st.dataframe(df.head(10), use_container_width=True)
                st.info(f"Total de registros: {len(df)}")
            
            # Verificar que existe la columna diagnosis
            if 'diagnosis' not in df.columns:
                st.error(" Error: El dataset debe contener una columna 'diagnosis' como variable objetivo")
            else:
                # Mostrar distribución de diagnósticos
                st.subheader(" Distribución de Diagnósticos")
                diagnosis_counts = df['diagnosis'].value_counts().sort_index()
                col1, col2, col3 = st.columns(3)
                for idx, count in diagnosis_counts.items():
                    disease = DIAGNOSIS_MAP.get(idx, f'Clase {idx}')
                    if idx == 1:
                        with col1:
                            st.metric(f" {disease}", count)
                    elif idx == 2:
                        with col2:
                            st.metric(f" {disease}", count)
                    elif idx == 3:
                        with col3:
                            st.metric(f" {disease}", count)
                
                # Botón para entrenar
                if st.button(" ENTRENAR MODELO", use_container_width=True, type="primary"):
                    with st.spinner("Procesando datos y entrenando modelos..."):
                        try:
                            # Preprocesar datos
                            X, y, numeric_cols = preprocess_data(df, target_col='diagnosis')
                            
                            # División train/test
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
                            )
                            
                            st.info(f" Datos de entrenamiento: {len(X_train)} registros | Datos de prueba: {len(X_test)} registros")
                            
                            # Entrenar modelos
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            status_text.text("Entrenando Logistic Regression...")
                            progress_bar.progress(33)
                            results = train_models(X_train, X_test, y_train, y_test, numeric_cols)
                            
                            status_text.text("Seleccionando mejor modelo...")
                            progress_bar.progress(66)
                            best_name, best_result = select_best_model(results)
                            
                            status_text.text("Guardando modelo...")
                            progress_bar.progress(100)
                            
                            # Guardar en session state
                            st.session_state.model_trained = True
                            st.session_state.best_model = best_result['model']
                            st.session_state.best_model_name = best_name
                            st.session_state.scaler = best_result['scaler']
                            st.session_state.use_scaled = best_result['use_scaled']
                            st.session_state.feature_names = X.columns.tolist()
                            st.session_state.numeric_cols = numeric_cols
                            st.session_state.y_test = y_test
                            st.session_state.y_pred = best_result['y_pred']
                            
                            # Guardar métricas
                            st.session_state.model_metrics = {
                                'accuracy': best_result['accuracy'],
                                'precision': best_result['precision'],
                                'recall': best_result['recall'],
                                'f1': best_result['f1']
                            }
                            
                            progress_bar.empty()
                            status_text.empty()
                            
                            st.success(f" Modelo entrenado exitosamente: **{best_name}**")
                            st.balloons()
                            
                            # Mostrar métricas
                            st.markdown("---")
                            st.subheader(" Métricas del Modelo")
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric("Accuracy", f"{best_result['accuracy']*100:.2f}%")
                            with col2:
                                st.metric("Precision", f"{best_result['precision']*100:.2f}%")
                            with col3:
                                st.metric("Recall", f"{best_result['recall']*100:.2f}%")
                            with col4:
                                st.metric("F1-Score", f"{best_result['f1']*100:.2f}%")
                            
                            # Matriz de confusión
                            st.markdown("---")
                            st.subheader(" Matriz de Confusión")
                            # y_test y y_pred están en formato 0,1,2, la matriz se calcula así
                            cm = confusion_matrix(y_test, best_result['y_pred'])
                            
                            fig, ax = plt.subplots(figsize=(10, 8))
                            # Las etiquetas se muestran en formato original 1,2,3 para el usuario
                            sns.heatmap(
                                cm,
                                annot=True,
                                fmt='d',
                                cmap='Blues',
                                xticklabels=[DIAGNOSIS_MAP[i] for i in sorted(DIAGNOSIS_MAP.keys())],
                                yticklabels=[DIAGNOSIS_MAP[i] for i in sorted(DIAGNOSIS_MAP.keys())],
                                ax=ax
                            )
                            ax.set_ylabel('Diagnóstico Real')
                            ax.set_xlabel('Diagnóstico Predicho')
                            ax.set_title(f'Matriz de Confusión - {best_name}')
                            st.pyplot(fig)
                            
                            # Feature importance
                            if hasattr(best_result['model'], 'feature_importances_'):
                                st.markdown("---")
                                st.subheader(" Importancia de Características (Top 15)")
                                importances = best_result['model'].feature_importances_
                                indices = np.argsort(importances)[::-1][:15]
                                
                                importance_df = pd.DataFrame({
                                    'Característica': [X.columns[i] for i in indices],
                                    'Importancia': importances[indices]
                                })
                                
                                fig = px.bar(
                                    importance_df,
                                    x='Importancia',
                                    y='Característica',
                                    orientation='h',
                                    title="Top 15 Características Más Importantes"
                                )
                                fig.update_layout(height=500, yaxis={'categoryorder': 'total ascending'})
                                st.plotly_chart(fig, use_container_width=True)
                            
                            # Reiniciar la página para mostrar las opciones del sidebar
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f" Error al entrenar el modelo: {str(e)}")
                            st.exception(e)
        
        except Exception as e:
            st.error(f" Error al cargar el archivo: {str(e)}")
            st.exception(e)

# PÁGINA 2: PREDICCIÓN INDIVIDUAL
elif page == "Predicción Individual":
    if not st.session_state.model_trained:
        st.error(" Por favor, entrena un modelo primero en la página 'Cargar y Entrenar Modelo'")
        st.stop()
    
    st.title(" Predicción Individual de Diagnóstico")
    st.markdown("---")
    
    with st.form("prediction_form"):
        st.subheader("Datos del Paciente")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("###  Datos Demográficos")
            gender = st.radio("Sexo", ["male", "female"], horizontal=True)
            age = st.number_input("Edad (años)", min_value=0, max_value=120, value=30, step=1)
            origin = st.selectbox("Origen", ["urban", "rural"])
            occupation = st.selectbox(
                "Ocupación",
                ["homemaker", "student", "professional", "unemployed", "retired", "other"]
            )
        
        with col2:
            st.markdown(" Síntomas Principales")
            fever = st.checkbox("Fiebre (Fever)")
            headache = st.checkbox("Dolor de cabeza (Headache)")
            myalgias = st.checkbox("Mialgias (Myalgias)")
            vomiting = st.checkbox("Vómito (Vomiting)")
            jaundice = st.checkbox("Ictericia (Jaundice)")
            hemorrhages = st.checkbox("Hemorragias (Hemorrhages)")
        
        st.markdown(" Resultados de Laboratorio")
        col1, col2 = st.columns(2)
        
        with col1:
            hematocrit = st.number_input("Hematocrito (%)", min_value=0.0, max_value=100.0, value=45.0, step=0.1)
            hemoglobin = st.number_input("Hemoglobina (g/dL)", min_value=0.0, max_value=25.0, value=15.0, step=0.1)
            platelets = st.number_input("Plaquetas (x10³/µL)", min_value=0.0, max_value=1000.0, value=250.0, step=1.0)
            white_blood_cells = st.number_input("Leucocitos (x10³/µL)", min_value=0.0, max_value=50.0, value=7.0, step=0.1)
        
        with col2:
            AST = st.number_input("AST (U/L)", min_value=0.0, max_value=500.0, value=25.0, step=1.0)
            ALT = st.number_input("ALT (U/L)", min_value=0.0, max_value=500.0, value=25.0, step=1.0)
            creatinine = st.number_input("Creatinina (mg/dL)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
            bilirubin = st.number_input("Bilirrubina total (mg/dL)", min_value=0.0, max_value=50.0, value=1.0, step=0.1)
        
        submitted = st.form_submit_button(" PREDECIR DIAGNÓSTICO", use_container_width=True, type="primary")
        
        if submitted:
            # Preparar datos de entrada
            input_data = {
                'gender': gender,
                'age': age,
                'origin': origin,
                'occupation': occupation,
                'fever': fever,
                'headache': headache,
                'myalgias': myalgias,
                'vomiting': vomiting,
                'jaundice': jaundice,
                'hemorrhages': hemorrhages,
                'hematocrit': hematocrit,
                'hemoglobin': hemoglobin,
                'platelets': platelets,
                'white_blood_cells': white_blood_cells,
                'AST': AST,
                'ALT': ALT,
                'creatinine': creatinine,
                'bilirubin': bilirubin
            }
            
            with st.spinner("Procesando predicción..."):
                try:
                    # Preparar características
                    features = prepare_features_for_prediction(
                        input_data,
                        st.session_state.feature_names
                    )
                    
                    # Realizar predicción
                    predicted_class, probabilities = predict_diagnosis(
                        st.session_state.best_model,
                        features,
                        st.session_state.scaler,
                        st.session_state.use_scaled,
                        st.session_state.numeric_cols
                    )
                    
                    predicted_disease = DIAGNOSIS_MAP[predicted_class]
                    max_prob = max(probabilities.values())
                    confidence = get_confidence_level(max_prob)
                    
                    # Mostrar resultado
                    st.markdown("---")
                    st.header(" Resultado de la Predicción")
                    
                    # Color según diagnóstico
                    color = DIAGNOSIS_COLORS.get(predicted_disease, '#808080')
                    
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.markdown(f"### Diagnóstico Predicho:")
                        st.markdown(
                            f"<h2 style='color: {color};'>{predicted_disease}</h2>",
                            unsafe_allow_html=True
                        )
                        st.metric("Confianza", confidence)
                        st.metric("Probabilidad", f"{max_prob:.2f}%")
                    
                    with col2:
                        # Gráfico de barras de probabilidades
                        prob_df = pd.DataFrame({
                            'Enfermedad': list(probabilities.keys()),
                            'Probabilidad (%)': list(probabilities.values())
                        })
                        
                        fig = px.bar(
                            prob_df,
                            x='Enfermedad',
                            y='Probabilidad (%)',
                            color='Enfermedad',
                            color_discrete_map=DIAGNOSIS_COLORS,
                            text='Probabilidad (%)',
                            title="Probabilidades de Predicción"
                        )
                        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                        fig.update_layout(yaxis_range=[0, 100], showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Tabla de probabilidades
                    st.markdown("### Probabilidades Detalladas:")
                    prob_table = pd.DataFrame({
                        'Enfermedad': list(probabilities.keys()),
                        'Probabilidad (%)': [f"{p:.2f}" for p in probabilities.values()]
                    })
                    st.dataframe(prob_table, use_container_width=True, hide_index=True)
                    
                except Exception as e:
                    st.error(f" Error al realizar la predicción: {str(e)}")
                    st.exception(e)

# PÁGINA 3: PREDICCIÓN POR LOTES
elif page == "Predicción por Lotes":
    if not st.session_state.model_trained:
        st.error(" Por favor, entrena un modelo primero en la página 'Cargar y Entrenar Modelo'")
        st.stop()
    
    st.title(" Predicción por Lotes")
    st.markdown("---")
    
    uploaded_file = st.file_uploader(
        "Sube un archivo CSV o Excel con datos de múltiples pacientes",
        type=['csv', 'xlsx', 'xls']
    )
    
    if uploaded_file is not None:
        try:
            # Cargar archivo
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.success(f" Archivo cargado: {len(df)} registros")
            
            # Vista previa
            st.subheader(" Vista Previa del Archivo")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Verificar columnas
            available_cols = set(df.columns)
            missing_cols = set(st.session_state.feature_names) - available_cols
            
            if missing_cols:
                st.warning(f" Faltan las siguientes columnas: {list(missing_cols)[:10]}")
                st.info("Las columnas faltantes se completarán con valores por defecto (0)")
            
            if st.button(" PROCESAR PREDICCIONES", use_container_width=True, type="primary"):
                with st.spinner("Procesando predicciones..."):
                    try:
                        predictions = []
                        probabilities_list = []
                        
                        # Procesar cada fila
                        progress_bar = st.progress(0)
                        for idx, row in df.iterrows():
                            # Preparar características desde la fila
                            features = pd.DataFrame(0, index=[0], columns=st.session_state.feature_names)
                            
                            # Mapear columnas que existen
                            for col in st.session_state.feature_names:
                                if col in df.columns:
                                    if col in st.session_state.numeric_cols:
                                        val = pd.to_numeric(row[col], errors='coerce')
                                        features[col] = val if not pd.isna(val) else 0
                                    else:
                                        # Binarias
                                        val = row[col]
                                        if pd.isna(val):
                                            features[col] = 0
                                        elif isinstance(val, (int, float)):
                                            features[col] = int(val)
                                        else:
                                            features[col] = 1 if str(val).lower() in ['1', 'yes', 'true', 'sí'] else 0
                            
                            # Realizar predicción
                            predicted_class, probabilities = predict_diagnosis(
                                st.session_state.best_model,
                                features,
                                st.session_state.scaler,
                                st.session_state.use_scaled,
                                st.session_state.numeric_cols
                            )
                            
                            predictions.append(predicted_class)
                            probabilities_list.append(probabilities)
                            
                            # Actualizar barra de progreso
                            progress_bar.progress((idx + 1) / len(df))
                        
                        progress_bar.empty()
                        
                        # Crear DataFrame de resultados
                        results_df = df.copy()
                        results_df['Diagnóstico_Predicho'] = [DIAGNOSIS_MAP[p] for p in predictions]
                        results_df['Prob_Dengue'] = [p[DIAGNOSIS_MAP[1]] for p in probabilities_list]
                        results_df['Prob_Malaria'] = [p[DIAGNOSIS_MAP[2]] for p in probabilities_list]
                        results_df['Prob_Leptospirosis'] = [p[DIAGNOSIS_MAP[3]] for p in probabilities_list]
                        
                        st.success(f" Predicciones completadas para {len(results_df)} registros")
                        
                        # Mostrar resultados
                        st.subheader(" Resultados de las Predicciones")
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Métricas si hay diagnóstico real
                        if 'diagnosis' in df.columns:
                            st.markdown("---")
                            st.subheader(" Métricas de Evaluación")
                            
                            # Tanto y_true como predictions están en formato 1,2,3
                            y_true = df['diagnosis'].values  # Formato original 1,2,3
                            y_pred = np.array(predictions)  # También en formato 1,2,3 (de predict_diagnosis)
                            
                            # Accuracy
                            accuracy = accuracy_score(y_true, y_pred)
                            col1, col2, col3, col4 = st.columns(4)
                            
                            precision, recall, f1, _ = precision_recall_fscore_support(
                                y_true, y_pred, average='weighted', zero_division=0
                            )
                            
                            with col1:
                                st.metric("Accuracy", f"{accuracy*100:.2f}%")
                            with col2:
                                st.metric("Precision", f"{precision*100:.2f}%")
                            with col3:
                                st.metric("Recall", f"{recall*100:.2f}%")
                            with col4:
                                st.metric("F1-Score", f"{f1*100:.2f}%")
                            
                            # Matriz de confusión
                            cm = confusion_matrix(y_true, y_pred)
                            fig, ax = plt.subplots(figsize=(10, 8))
                            sns.heatmap(
                                cm,
                                annot=True,
                                fmt='d',
                                cmap='Blues',
                                xticklabels=[DIAGNOSIS_MAP[i] for i in sorted(DIAGNOSIS_MAP.keys())],
                                yticklabels=[DIAGNOSIS_MAP[i] for i in sorted(DIAGNOSIS_MAP.keys())],
                                ax=ax
                            )
                            ax.set_ylabel('Diagnóstico Real')
                            ax.set_xlabel('Diagnóstico Predicho')
                            ax.set_title('Matriz de Confusión')
                            st.pyplot(fig)
                            
                            # Reporte de clasificación
                            st.markdown("### Reporte de Clasificación")
                            report = classification_report(
                                y_true,
                                y_pred,
                                target_names=[DIAGNOSIS_MAP[i] for i in sorted(DIAGNOSIS_MAP.keys())],
                                output_dict=True
                            )
                            report_df = pd.DataFrame(report).transpose()
                            st.dataframe(report_df, use_container_width=True)
                        
                        # Descargar resultados
                        st.markdown("---")
                        csv = results_df.to_csv(index=False)
                        b64 = base64.b64encode(csv.encode()).decode()
                        href = f'<a href="data:file/csv;base64,{b64}" download="predicciones.csv">📥 Descargar resultados como CSV</a>'
                        st.markdown(href, unsafe_allow_html=True)
                        
                    except Exception as e:
                        st.error(f" Error al procesar predicciones: {str(e)}")
                        st.exception(e)
        
        except Exception as e:
            st.error(f" Error al cargar el archivo: {str(e)}")
            st.exception(e)


