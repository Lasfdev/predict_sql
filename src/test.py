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
modelo_carregado = joblib.load('modelo_preco_carros.joblib')

novos_dados = pd.read_csv(path)

# %%
price = novos_dados['Price']
novos_dados = novos_dados.drop(columns=['Price'],errors='ignore')


# %%
previsoes = modelo_carregado.predict(novos_dados)

print(previsoes)


# %%
price_format = []

# Se 'previsoes' for o array que saiu do model.predict()
for valor in previsoes: # Mostra os 10 primeiros
    print(f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))


# %%
price
