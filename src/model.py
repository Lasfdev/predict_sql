# %%
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

# %%
# carregando o dataset 
load_dotenv(dotenv_path=".env")

# %%
path = os.getenv("PATH_DATASET")

# %%
df = pd.read_csv(path,sep=',')
df.head()


# %%
# definindo o experimento 
mlflow.set_experiment("predic_price_car")
mlflow.sklearn.autolog()


# %%
df.isna().sum()

# %%
import seaborn as sns 

# %%
# cria o scatter plot (grafico de dispersão)
plt.figure(figsize=(8,5))
sns.regplot(
    data=df,
    x='Airbags',
    y='Price',
    scatter_kws={'alpha': 0.5}, # deixa os pontinhos transparente
    line_kws={'color': 'red'}  # destaca a linha de tendência
)

plt.title('Influência da Variável no preço')
plt.xlabel('manfacturer')
plt.ylabel('preço')
plt.show()

# %%
y = df['Price']

# %%
features = ['Prod. year','Category','Leather interior','Engine volume','Mileage','Cylinders','Gear box type','Drive wheels','Doors','Airbags']
X = df[features]

# %%
# divisão 70% para treino e 30% para conunto temporário
X_train,X_temp,y_train,y_temp = train_test_split(X,y, test_size=0.30, random_state=42)

# %%
# dividindo o conjunto temporário em 15% test e 15% validação
X_val,X_test,y_val,y_test = train_test_split(X_temp,y_temp, test_size=0.50, random_state=42)

# %%
# Salvando o dataset valid 
df_valid = pd.concat([X_val, y_val], axis=1)

# caminho
caminho_arquivo = Path(Path(__file__).resolve().parent.parent/"data") / 'dados_validacao.csv'

# Salva em um arquivo CSV
df_valid.to_csv(caminho_arquivo, index=False)

# %%
df[features].info()

categorical = ['Category','Leather interior','Engine volume','Mileage','Gear box type','Drive wheels','Doors']

# %%
# Remove 'km' (e espaços extras) e transforma a coluna em número decimal (float)
df['Mileage'] = df['Mileage'].str.replace('km', '', regex=False).str.strip().astype(float)
# %%
df[['doors', 'letras']] = df['Doors'].str.split('-', n=1, expand=True)


# %%
df = df.drop(columns=['Doors'])
df = df.drop(columns=['letras'])

# %%
df
# %%
df['Doors'].astype