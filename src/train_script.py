import argparse, os, logging, joblib, shutil
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
 
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
 
parser = argparse.ArgumentParser()
parser.add_argument('--train_data',    type=str,   required=True)
parser.add_argument('--model_type',    type=str,   default='random_forest')
parser.add_argument('--n_estimators',  type=int,   default=100)
parser.add_argument('--max_depth',     type=int,   default=10)
parser.add_argument('--learning_rate', type=float, default=0.1)
parser.add_argument('--model_output',  type=str,   required=True)
args = parser.parse_args()
 
# Chargement
X_train = pd.read_csv(f'{args.train_data}/X_train.csv')
y_train = pd.read_csv(f'{args.train_data}/y_train.csv').squeeze()
log.info(f'X_train : {X_train.shape}')
 
# Selection du modele
models = {
    'random_forest': RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=42, n_jobs=-1
    ),
    'gradient_boosting': GradientBoostingRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        random_state=42
    ),
    'ridge': Ridge(alpha=1.0),
}
try:
    import lightgbm as lgb
    models['lightgbm'] = lgb.LGBMRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        random_state=42, n_jobs=-1, verbose=-1
    )
except ImportError:
    log.warning('lightgbm non disponible')
 
if args.model_type not in models:
    raise ValueError(f'model_type inconnu: {args.model_type}')
model = models[args.model_type]
 
# Entrainement + MLflow
with mlflow.start_run():
    mlflow.log_params({
        'model_type':    args.model_type,
        'n_estimators':  args.n_estimators,
        'max_depth':     args.max_depth,
        'learning_rate': args.learning_rate,
        'n_train':       len(X_train),
    })
 
    log.info(f'Entrainement {args.model_type}...')
    model.fit(X_train, y_train)
 
    y_pred_train = model.predict(X_train)
    train_mae = float(mean_absolute_error(y_train, y_pred_train))
    train_r2  = float(model.score(X_train, y_train))
   
    mlflow.log_metrics({'train_mae': train_mae, 'train_r2': train_r2})
    log.info(f'Train MAE={train_mae:.2f} | R2={train_r2:.4f}')
 
    os.makedirs(args.model_output, exist_ok=True)
    # mlflow.sklearn.log_model(model, artifact_path='model')
   
    # 1. Log des métriques (ça, ça devrait passer)
    mlflow.log_metric("mae", train_mae)
    mlflow.log_metric("r2", train_r2)
 
    # 2. Sauvegarde PHYSIQUE du modèle (Indispensable pour l'étape suivante)
    os.makedirs(args.model_output, exist_ok=True)
    model_path = os.path.join(args.model_output, "model.pkl")
    joblib.dump(model, model_path)
 
    print(f"✅ Modèle sauvegardé localement dans : {model_path}")
    joblib.dump(model, f'{args.model_output}/model.pkl')
 
    for fname in ['scaler.pkl', 'feature_names.txt']:
        src = f'{args.train_data}/{fname}'
        if os.path.exists(src):
            shutil.copy(src, f'{args.model_output}/{fname}')
 
log.info(f'Modele sauvegarde -> {args.model_output}')