import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error

class ENSOEnsemble:
    def __init__(self, random_state=42):
        self.rf = RandomForestRegressor(
            n_estimators=600, max_depth=9, min_samples_leaf=2,
            max_features=0.6, random_state=random_state, n_jobs=-1
        )
        self.gbm = GradientBoostingRegressor(
            n_estimators=600, learning_rate=0.04, max_depth=4,
            min_samples_leaf=2, subsample=0.8, random_state=random_state
        )
        self.ridge = Ridge(alpha=0.5)
        self.models = [('RandomForest', self.rf), ('GradientBoosting', self.gbm), ('Ridge', self.ridge)]

    def cross_validate(self, X, y):
        """Realiza validación cruzada temporal."""
        tscv = TimeSeriesSplit(n_splits=5)
        results = {}
        print('\n--- Validación Cruzada Temporal (5 folds) ---')
        for name, model in self.models:
            scores = cross_val_score(model, X, y, cv=tscv, scoring='neg_root_mean_squared_error')
            results[name] = -scores
            print(f'  {name:18s}: RMSE = {-scores.mean():.4f} ± {scores.std():.4f}')
        return results

    def fit(self, X, y):
        """Entrena todos los modelos del ensemble."""
        for name, model in self.models:
            model.fit(X, y)

    def predict(self, X):
        """Realiza una predicción ponderada."""
        p_rf = self.rf.predict(X)
        p_gbm = self.gbm.predict(X)
        p_rdg = self.ridge.predict(X)
        return (3 * p_rf + 3 * p_gbm + 1 * p_rdg) / 7

    def get_feature_importance(self, feature_names):
        """Retorna la importancia de las variables basada en Gradient Boosting."""
        import pandas as pd
        return pd.Series(self.gbm.feature_importances_, index=feature_names).sort_values(ascending=False)
