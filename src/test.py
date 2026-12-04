# %%
import os
import joblib
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# %%
# buscando o dataset valid
env_path = Path(__file__).resolve().parent.parent / '.env'
load_dotenv(dotenv_path=env_path)
path = os.getenv("PATH_DATASET_VALID")

# %%
model_loaded= joblib.load('model_price_car.joblib')

new_data = pd.read_csv(path)

# %%
price = new_data['Price']
new_data = new_data.drop(columns=['Price'],errors='ignore')


# %%
predict = model_loaded.predict(new_data)

print(predict)


# %%
price_format = []

# Se 'previsoes' for o array que saiu do model.predict()
for valor in predict: # Mostra os 10 primeiros
    format_price = f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    price_format.append(format_price)



# %%
price
# %%
price_format

# %%
# cria o dataset com as colunas de predições e labels de preços 
predict_price = pd.DataFrame({
    'price': price,
    'predict': price_format
}).reset_index(drop=True)

# %%
predict_price
# %%
# caminho
path_file = Path(Path(__file__).resolve().parent.parent/"data") / 'data_predic.csv'

# Salva em um arquivo CSV
predict_price.to_csv(path_file, index=False)

