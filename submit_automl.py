from azure.ai.ml import MLClient 
from azure.ai.ml.automl import regression 
from azure.identity import DefaultAzureCredential 
  
ml_client = MLClient.from_config(DefaultAzureCredential()) 
  
# Remplacer par le nom de votre job pipeline terminé 
PIPELINE_JOB = 'NOM_DU_JOB_PIPELINE' 
  
automl_job = regression( 
    target_column_name='delivery_days', 
    primary_metric='normalized_root_mean_squared_error', 
    compute='cluster-cpu', 
    experiment_name='olist-delivery-days', 
    limits=dict( 
        timeout_minutes=30, 
        trial_timeout_minutes=6, 
        max_trials=20, 
        enable_early_termination=True, 
    ), 
    featurization='off',   # features deja preparees 
) 
submitted = ml_client.jobs.create_or_update(automl_job) 
print(f'AutoML soumis : {submitted.studio_url}')