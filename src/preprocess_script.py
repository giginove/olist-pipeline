# src/preprocess_script.py 
import argparse, os, logging 
import pandas as pd 
import numpy as np 
  
logging.basicConfig(level=logging.INFO) 
log = logging.getLogger(__name__) 
  
parser = argparse.ArgumentParser() 
parser.add_argument('--raw_orders',   type=str, required=True) 
parser.add_argument('--raw_items',    type=str, required=True) 
parser.add_argument('--raw_products', type=str, required=True) 
parser.add_argument('--clean_output', type=str, required=True) 
args = parser.parse_args() 
  
# Chargement des 3 CSV 
orders   = pd.read_csv(args.raw_orders) 
items    = pd.read_csv(args.raw_items) 
products = pd.read_csv(args.raw_products) 
log.info(f'Orders:{len(orders):,} | Items:{len(items):,} | Products:{len(products):,}') 
  
# Jointures 
df = (orders 
      .merge(items,    on='order_id',   how='inner') 
      .merge(products, on='product_id', how='left')) 
  
# Filtre : livrees uniquement 
df = df[df['order_status'] == 'delivered'].copy() 
  
# Variable cible delivery_days 
df['order_purchase_timestamp']      = pd.to_datetime(df['order_purchase_timestamp']) 
df['order_delivered_customer_date'] = pd.to_datetime(df['order_delivered_customer_date']) 
df['delivery_days'] = ( df['order_delivered_customer_date']  - df['order_purchase_timestamp']).dt.days 
  
# Filtres qualite 
df = df[(df['delivery_days'] >= 0) & (df['delivery_days'] <= 120)] 
df = df[(df['price'] > 0) & (df['freight_value'] >= 0)] 
df = df.drop_duplicates(subset=['order_id', 'order_item_id'])
keep = ['order_id','order_item_id','order_purchase_timestamp', 
'price','freight_value','product_weight_g', 
'product_length_cm','product_height_cm','product_width_cm', 
'product_category_name','delivery_days'] 
df = df[keep].dropna(subset=['delivery_days','price','product_weight_g']) 
log.info(f'Shape finale : {df.shape} | delivery_days moyen : {df["delivery_days"].mean():.1f}j') 
os.makedirs(args.clean_output, exist_ok=True) 
df.to_csv(f'{args.clean_output}/clean.csv', index=False) 
log.info (f'Sauvegarde -> {args.clean_output}/clean.csv')