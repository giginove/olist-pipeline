from azure.ai.ml import MLClient 
from azure.identity import DefaultAzureCredential 
ml_client = MLClient.from_config(DefaultAzureCredential()) 
for name in ['olist-orders', 'olist-order-items', 'olist-products']: a = ml_client.data.get(name, version='1') 
print(f'✓ {a.name} v{a.version}') 
