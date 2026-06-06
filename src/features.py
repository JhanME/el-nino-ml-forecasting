import pandas as pd
import numpy as np

def add_features(df):
    """
    Genera features temporales, lags, estadísticas móviles e índices climáticos.
    """
    d = df.copy()
    
    # Lags de ONI
    for lag in [1, 2, 3, 6, 12]:
        d[f'ONI_lag{lag}'] = d['ONI'].shift(lag)
        
    # Rolling stats de ONI
    for w in [3, 6, 12]:
        d[f'ONI_rmean{w}'] = d['ONI'].shift(1).rolling(w).mean()
        d[f'ONI_rstd{w}'] = d['ONI'].shift(1).rolling(w).std()
        
    # Diferencias
    d['ONI_diff1'] = d['ONI'].diff(1)
    d['ONI_diff3'] = d['ONI'].diff(3)
    d['ONI_diff12'] = d['ONI'].diff(12)
    
    # SOI lags
    for lag in [1, 2, 3, 6]:
        d[f'SOI_lag{lag}'] = d['SOI'].shift(lag)
        
    # MEI lags
    for lag in [1, 2, 3]:
        d[f'MEI_lag{lag}'] = d['MEI.v2'].shift(lag)
        
    # Nino 3.4 SST Anomalies lags
    for lag in [1, 2, 3, 6]:
        d[f'N34A_lag{lag}'] = d['Nino 3.4 SST Anomalies'].shift(lag)
    d['N34A_rmean3'] = d['Nino 3.4 SST Anomalies'].shift(1).rolling(3).mean()
    
    # Nino 1+2 (región costera peruana)
    for lag in [1, 2, 3]:
        d[f'N12A_lag{lag}'] = d['Nino 1+2 SST Anomalies'].shift(lag)
        
    # TNI lags
    for lag in [1, 2]:
        d[f'TNI_lag{lag}'] = d['TNI OISST'].shift(lag)
        
    # Estacionalidad cíclica
    d['month_sin'] = np.sin(2 * np.pi * d['month_num'] / 12)
    d['month_cos'] = np.cos(2 * np.pi * d['month_num'] / 12)
    
    # Tendencia temporal (asumiendo inicio en 1950 hasta aprox 2024)
    d['year_norm'] = (d['Year'] - 1950) / 74.0
    
    # Interacciones
    d['ONI_x_SOI'] = d['ONI'].fillna(0) * d['SOI'].fillna(0)
    d['N34_x_TNI'] = d['Nino 3.4 SST Anomalies'].fillna(0) * d['TNI OISST'].fillna(0)
    
    return d

def get_feature_columns(df, target='target_ONI_next_month'):
    """Retorna la lista de columnas que se usarán como features."""
    exclude = [
        'id', 'Date', 'Year', 'Month', 'month_num', target,
        'Global Temperature Anomalies', 'Global Precipitation', 'Nino 1+2 SST',
        'Nino 1+2 SST Anomalies', 'Nino 3 SST', 'Nino 3 SST Anomalies',
        'Nino 3.4 SST', 'Nino 3.4 SST Anomalies', 'Nino 4 SST',
        'Nino 4 SST Anomalies', 'TNI OISST', 'TNI HadISST', 'PNA', 'OLR',
        'SOI', 'MEI.ext', 'MEI.v2', 'ONI'
    ]
    return [c for c in df.columns if c not in exclude]
