import pandas as pd
import numpy as np

def load_data(train_path='data/train.csv', test_path='data/test.csv'):
    """Carga los datasets de entrenamiento y prueba."""
    try:
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        return train, test
    except FileNotFoundError as e:
        print(f"Error: No se encontraron los archivos CSV en la carpeta 'data/'. {e}")
        return None, None

def preprocess_data(train, test):
    """Realiza el preprocesamiento básico de fechas y mapeo de meses."""
    month_map = {
        'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4, 'MAY': 5, 'JUN': 6,
        'JUL': 7, 'AUG': 8, 'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12
    }

    for df in [train, test]:
        df['Date'] = pd.to_datetime(df['Date'])
        df['month_num'] = df['Month'].map(month_map)

    train = train.sort_values('Date').reset_index(drop=True)
    test = test.sort_values('Date').reset_index(drop=True)

    return train, test
