"""
Funciones auxiliares para preprocesamiento, entrenamiento y predicción
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from xgboost import XGBClassifier
from typing import Dict, Tuple, Optional, List

# Configurar random state para reproducibilidad
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DIAGNOSIS_MAP = {1: 'Dengue', 2: 'Malaria', 3: 'Leptospirosis'}
# Mapeo inverso: de valores del modelo (0,1,2) a valores originales (1,2,3)
REVERSE_DIAGNOSIS_MAP = {0: 1, 1: 2, 2: 3}  # 0->Dengue(1), 1->Malaria(2), 2->Leptospirosis(3)
DIAGNOSIS_COLORS = {
    'Dengue': '#FF6B6B',
    'Malaria': '#FFD93D',
    'Leptospirosis': '#6BCF7F'
}

def preprocess_data(df: pd.DataFrame, target_col: str = 'diagnosis') -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Preprocesar datos para entrenamiento
    
    Args:
        df: DataFrame con los datos
        target_col: Nombre de la columna objetivo
    
    Returns:
        X: DataFrame con características
        y: Serie con variable objetivo (convertida a 0,1,2)
        numeric_cols: Lista de columnas numéricas
    """
    # Verificar que existe la columna objetivo
    if target_col not in df.columns:
        raise ValueError(f"La columna '{target_col}' no existe en el dataset")
    
    # Separar características y objetivo
    y = df[target_col].copy()
    X = df.drop(columns=[target_col])
    
    # IMPORTANTE: Convertir valores de diagnóstico de 1,2,3 a 0,1,2
    # Los modelos de scikit-learn y XGBoost esperan que las clases empiecen desde 0
    y = y - 1  # 1->0 (Dengue), 2->1 (Malaria), 3->2 (Leptospirosis)
    
    # Identificar columnas numéricas
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    # Manejo de valores faltantes
    # Eliminar columnas con más del 50% de valores faltantes
    threshold = 0.5
    cols_to_drop = [col for col in X.columns if X[col].isnull().sum() / len(X) > threshold]
    if cols_to_drop:
        X = X.drop(columns=cols_to_drop)
        numeric_cols = [col for col in numeric_cols if col not in cols_to_drop]
    
    # Para columnas numéricas, imputar con la media
    for col in numeric_cols:
        if col in X.columns and X[col].isnull().any():
            X[col] = X[col].fillna(X[col].mean())
    
    # Para columnas categóricas/binarias, imputar con 0 o moda
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    for col in categorical_cols:
        if col in X.columns and X[col].isnull().any():
            X[col] = X[col].fillna(0)
    
    # Eliminar filas restantes con valores faltantes
    X = X.dropna()
    y = y.loc[X.index]
    
    return X, y, numeric_cols

def train_models(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                 y_train: pd.Series, y_test: pd.Series, 
                 numeric_cols: List[str]) -> Dict:
    """
    Entrenar múltiples modelos y compararlos
    
    Returns:
        Diccionario con resultados de todos los modelos
    """
    # Escalar características numéricas para Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    if numeric_cols:
        X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
        X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
    
    # Definir modelos
    models = {
        'Logistic Regression': LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
            multi_class='ovr'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            max_depth=10,
            min_samples_split=5
        ),
        'XGBoost': XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric='mlogloss',
            use_label_encoder=False
        )
    }
    
    results = {}
    
    for name, model in models.items():
        # Usar datos escalados para Logistic Regression
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)
        
        # Calcular métricas
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted', zero_division=0
        )
        
        results[name] = {
            'model': model,
            'scaler': scaler if name == 'Logistic Regression' else None,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'use_scaled': name == 'Logistic Regression'
        }
    
    return results

def select_best_model(results: Dict) -> Tuple[str, Dict]:
    """Seleccionar el mejor modelo basado en F1-Score"""
    best_name = max(results.keys(), key=lambda k: results[k]['f1'])
    return best_name, results[best_name]

def prepare_features_for_prediction(input_data: Dict, feature_names: List[str]) -> pd.DataFrame:
    """
    Preparar características para predicción desde un diccionario de entrada
    
    Args:
        input_data: Diccionario con valores de entrada
        feature_names: Lista de nombres de características esperadas
    
    Returns:
        DataFrame con características preparadas
    """
    # Crear DataFrame con todas las características inicializadas en 0
    features = pd.DataFrame(0, index=[0], columns=feature_names)
    
    # Mapear valores de entrada a características
    # Demográficos
    if 'gender' in input_data:
        if input_data['gender'] == 'male':
            if 'male' in feature_names:
                features['male'] = 1
            if 'female' in feature_names:
                features['female'] = 0
        else:
            if 'male' in feature_names:
                features['male'] = 0
            if 'female' in feature_names:
                features['female'] = 1
    
    if 'age' in input_data and 'age' in feature_names:
        features['age'] = input_data['age']
    
    if 'origin' in input_data:
        if input_data['origin'] == 'urban':
            if 'urban_origin' in feature_names:
                features['urban_origin'] = 1
            if 'rural_origin' in feature_names:
                features['rural_origin'] = 0
        else:
            if 'urban_origin' in feature_names:
                features['urban_origin'] = 0
            if 'rural_origin' in feature_names:
                features['rural_origin'] = 1
    
    # Ocupación
    if 'occupation' in input_data:
        occupation = str(input_data['occupation']).lower()
        for col in feature_names:
            if 'occupation' in col.lower() or col.lower() in ['homemaker', 'student', 'professional', 'unemployed', 'retired']:
                if occupation in col.lower():
                    features[col] = 1
                    break
    
    # Síntomas (binarios)
    symptom_cols = ['fever', 'headache', 'myalgias', 'vomiting', 'jaundice', 'hemorrhages']
    for symptom in symptom_cols:
        if symptom in input_data and symptom in feature_names:
            features[symptom] = 1 if input_data[symptom] else 0
    
    # Laboratorio
    lab_cols = ['hematocrit', 'hemoglobin', 'platelets', 'white_blood_cells', 
                'AST', 'ALT', 'creatinine', 'bilirubin']
    for lab in lab_cols:
        if lab in input_data and lab in feature_names:
            features[lab] = input_data[lab]
    
    # Asignar directamente cualquier característica cuyo nombre coincida
    for key, value in input_data.items():
        if key in feature_names:
            if isinstance(value, bool):
                features[key] = int(value)
            else:
                features[key] = value

    # Asegurar que todas las columnas estén presentes
    features = features.reindex(columns=feature_names, fill_value=0)
    
    return features

def predict_diagnosis(model, features: pd.DataFrame, scaler: Optional[StandardScaler] = None,
                     use_scaled: bool = False, numeric_cols: Optional[List[str]] = None) -> Tuple[int, Dict[str, float]]:
    """
    Realizar predicción de diagnóstico
    
    Returns:
        Tupla con (diagnóstico predicho en formato original 1,2,3, diccionario de probabilidades)
    """
    features_scaled = features.copy()
    
    if use_scaled and scaler is not None and numeric_cols:
        features_scaled[numeric_cols] = scaler.transform(features[numeric_cols])
        probs = model.predict_proba(features_scaled)[0]
    else:
        probs = model.predict_proba(features)[0]
    
    # El modelo predice en formato 0,1,2, debemos convertirlo a 1,2,3
    predicted_class_model = int(model.predict(features)[0])  # 0, 1, o 2
    predicted_class = REVERSE_DIAGNOSIS_MAP[predicted_class_model]  # Convierte a 1, 2, o 3
    
    # Las probabilidades están en el orden: [Dengue(0), Malaria(1), Leptospirosis(2)]
    probabilities = {
        DIAGNOSIS_MAP[1]: float(probs[0]) * 100,  # Dengue (clase 0 del modelo)
        DIAGNOSIS_MAP[2]: float(probs[1]) * 100,  # Malaria (clase 1 del modelo)
        DIAGNOSIS_MAP[3]: float(probs[2]) * 100   # Leptospirosis (clase 2 del modelo)
    }
    
    return predicted_class, probabilities

def get_confidence_level(max_probability: float) -> str:
    """Determinar nivel de confianza basado en la probabilidad máxima"""
    if max_probability >= 80:
        return "Alta"
    elif max_probability >= 60:
        return "Media"
    elif max_probability >= 40:
        return "Baja"
    else:
        return "Muy Baja"
