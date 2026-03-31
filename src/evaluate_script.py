# src/evaluate_script.py
import argparse, os, json, logging, joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    r2_score, mean_absolute_percentage_error
)
 
# On garde l'import mlflow mais on ne l'utilise que pour les chiffres simples
import mlflow
 
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
 
parser = argparse.ArgumentParser()
parser.add_argument('--model_input', type=str, required=True)
parser.add_argument('--test_data',   type=str, required=True)
parser.add_argument('--eval_output', type=str, required=True)
args = parser.parse_args()
 
# 1. Chargement
model  = joblib.load(f'{args.model_input}/model.pkl')
X_test = pd.read_csv(f'{args.test_data}/X_test.csv')
y_test = pd.read_csv(f'{args.test_data}/y_test.csv').squeeze()
 
# 2. Predictions
y_pred = np.maximum(model.predict(X_test), 0)
 
# 3. Metriques
mae  = float(mean_absolute_error(y_test, y_pred))
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
r2   = float(r2_score(y_test, y_pred))
mape = float(mean_absolute_percentage_error(y_test, y_pred) * 100)
 
metrics = {
    'mae': mae,
    'rmse': rmse,
    'r2': r2,
    'mape': mape,
    'n_test': int(len(y_test))
}
 
# On tente uniquement le log_metrics (les chiffres passent souvent mieux que les fichiers)
try:
    mlflow.log_metrics(metrics)
except Exception as e:
    log.warning(f"MLflow metrics log failed, continuing... {e}")
 
log.info(f'MAE={mae:.2f}j | RMSE={rmse:.2f}j | R2={r2:.3f} | MAPE={mape:.1f}%')
 
# 4. SAUVEGARDE DIRECTE (Azure ML récupère tout ce qui est dans eval_output)
os.makedirs(args.eval_output, exist_ok=True)
 
# Graphique de diagnostic
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(y_test, y_pred, alpha=0.2, s=10, color='steelblue')
lim = max(y_test.max(), y_pred.max())
axes[0].plot([0, lim], [0, lim], 'r--', lw=2)
axes[0].set(xlabel='Reel (jours)', ylabel='Predit (jours)', title=f'Predit vs Reel')
 
residuals = y_test.values - y_pred
axes[1].hist(residuals, bins=50, color='steelblue', alpha=0.7)
axes[1].axvline(0, color='red', linestyle='--', lw=2)
axes[1].set(xlabel='Residus (jours)', title='Distribution des residus')
plt.tight_layout()
fig.savefig(os.path.join(args.eval_output, 'diagnostics.png'))
plt.close()
 
# Feature Importance
if hasattr(model, 'feature_importances_'):
    imp = pd.DataFrame({
        'feature': X_test.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)
    fig2, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp['feature'], imp['importance'])
    plt.tight_layout()
    fig2.savefig(os.path.join(args.eval_output, 'feature_importance.png'))
    plt.close()
 
# Export JSON
with open(os.path.join(args.eval_output, 'metrics.json'), 'w') as fh:
    json.dump(metrics, fh, indent=2)
 
log.info('Evaluation terminee. Fichiers enregistres dans eval_output.')