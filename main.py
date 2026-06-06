import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from src.preprocessing import load_data, preprocess_data
from src.features import add_features, get_feature_columns
from src.models import ENSOEnsemble

def main():
    # 1. Carga y Preprocesamiento
    print("Cargando datos...")
    train, test = load_data()
    if train is None: return
    
    train, test = preprocess_data(train, test)
    
    # 2. Feature Engineering
    print("Generando features...")
    TARGET = 'target_ONI_next_month'
    KEEP = ['id', 'Date', 'Year', 'month_num', 'Global Temperature Anomalies',
            'Global Precipitation', 'Nino 1+2 SST', 'Nino 1+2 SST Anomalies',
            'Nino 3 SST', 'Nino 3 SST Anomalies', 'Nino 3.4 SST',
            'Nino 3.4 SST Anomalies', 'Nino 4 SST', 'Nino 4 SST Anomalies',
            'TNI OISST', 'TNI HadISST', 'PNA', 'OLR', 'SOI', 'MEI.ext', 'MEI.v2', 'ONI']

    tr = train[KEEP + [TARGET]].copy()
    te = test[KEEP].copy()
    te[TARGET] = np.nan

    combined = pd.concat([tr, te], ignore_index=True).sort_values('Date').reset_index(drop=True)
    combined = add_features(combined)
    
    FEAT_COLS = get_feature_columns(combined, TARGET)
    
    # 3. Preparación de Matrices
    mask_train = combined['Date'] <= pd.Timestamp('2014-11-01')
    mask_test = ~mask_train

    X_tr = combined.loc[mask_train, FEAT_COLS]
    y_tr = combined.loc[mask_train, TARGET]
    X_te = combined.loc[mask_test, FEAT_COLS]

    imputer = SimpleImputer(strategy='median')
    X_tr_imp = imputer.fit_transform(X_tr)
    X_te_imp = imputer.transform(X_te)

    # 4. Modelado
    ensemble = ENSOEnsemble()
    ensemble.cross_validate(X_tr_imp, y_tr)
    
    print("\nEntrenando ensemble final...")
    ensemble.fit(X_tr_imp, y_tr)
    
    # 5. Predicciones
    y_pred_test = ensemble.predict(X_te_imp)
    y_pred_test = np.clip(y_pred_test, -2.8, 2.8)
    
    # 6. Guardar Resultados
    test_ids = combined.loc[mask_test, 'id'].values
    submission = pd.DataFrame({
        'id': test_ids,
        'target_ONI_next_month': y_pred_test
    }).sort_values('id')
    
    submission.to_csv('data/submission.csv', index=False)
    print("\nProceso completado. Archivo 'data/submission.csv' generado.")

if __name__ == "__main__":
    main()
