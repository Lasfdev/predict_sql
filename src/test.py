import os
import joblib
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# buscando o path no env
env_path = Path(__file__).resolve().parent.parent / '.env'
load_dotenv(dotenv_path=env_path)
path = os.getenv("PATH_DATASET_VALID")

# carregando o modelo salvo
model_loaded= joblib.load('model_price_car.joblib')

# carrendo os dados de validacao
new_data = pd.read_csv(path)

# retirando a variavel label do dataset 
price = new_data['Price']
new_data = new_data.drop(columns=['Price'],errors='ignore')

# fazendo as predicoes com o modelo salvo
predict = model_loaded.predict(new_data)

price_format = []

# formatando os dados de predicoes
for valor in predict:
    format_price = f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    price_format.append(format_price)


# cria o dataset com as colunas de predições e labels de preços 
predict_price = pd.DataFrame({
    'price': price,
    'predict': price_format
}).reset_index(drop=True)

predict_price

# path 
path_file = Path(Path(__file__).resolve().parent.parent/"data") / 'data_predic.csv'

# Salva em um arquivo CSV
predict_price.to_csv(path_file, index=False)