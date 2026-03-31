# src/preprocess.py 
from azure.ai.ml.entities import CommandComponent 
from azure.ai.ml import Input, Output 
from azure.ai.ml.constants import AssetTypes 
import os 
  
# PROJECT_ROOT pointe vers olist-pipeline/ (parent du dossier src/) 
# os.path.abspath(__file__)         = .../olist-pipeline/src/preprocess.py 
# os.path.dirname(...)              = .../olist-pipeline/src/ 
# os.path.dirname(os.path.dirname(...)) = .../olist-pipeline/  <- PROJECT_ROOT 
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) 
  
preprocess_olist = CommandComponent( 
    name='preprocess_olist', 
    version='2', 
    display_name='1 - Preprocess Olist', 
    description='Jointure 3 CSV + nettoyage + calcul delivery_days', 
    environment='azureml:olist-train-env:1', 
    code=PROJECT_ROOT,          # upload tout olist-pipeline/ sur le cluster 
    command=( 
        'python src/preprocess_script.py ' 
        '--raw_orders ${{inputs.raw_orders}} ' 
        '--raw_items ${{inputs.raw_items}} ' 
        '--raw_products ${{inputs.raw_products}} ' 
        '--clean_output ${{outputs.clean_output}}' 
    ), 
    inputs={ 
        'raw_orders':   Input(type=AssetTypes.URI_FILE), 
        'raw_items':    Input(type=AssetTypes.URI_FILE), 
        'raw_products': Input(type=AssetTypes.URI_FILE), 
    }, 
    outputs={ 
        'clean_output': Output(type=AssetTypes.URI_FOLDER), 
    }, 
)