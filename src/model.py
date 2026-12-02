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
from process_data import clear_data
from sklearn.preprocessing import FunctionTransformer,OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor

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
df = df.drop(columns=['ID'],errors='ignore')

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
dados_limpos = clear_data(df)

# %%
dados_limpos

# %%
dados_limpos

# %%
# Encerra a execução que ficou travada aberta
mlflow.end_run()


# %%
with mlflow.start_run(run_name='Arvore_predic'):
    # limpa os dados
    etapa_limpeza = FunctionTransformer(clear_data)

    # pipeline 1º
    pipeline_limpeza = Pipeline([
        ('limpeza', etapa_limpeza),
    ])
    # %%
    categorical_columns = ['Category','Leather interior','Engine volume','Mileage','Gear box type','Drive wheels','Doors']
    number_columns = ['Mileage','Prod. year','Cylinders','Airbags','Doors']
    # problem_columns['']

    # %%
    # Transformando os dados numéricos: preenche nulos com a média e padroniza
    transformador_numerico = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    # Transformando os dados categóricos: preenche nulos e aplica One-Hot Encoding
    transformador_categorico = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Unindo os transformadores com ColumnTransformer
    preprocessador = ColumnTransformer(
        transformers = [
            ('clear', pipeline_limpeza, ['Doors', 'Mileage']),
            ('num', transformador_numerico, number_columns),
            ('cat', transformador_categorico, categorical_columns)
        ]
    )

    # %%
    modelo_arvore = DecisionTreeRegressor(
        criterion='squared_error', # Mede o erro quadrático (padrão para preços)
        max_depth=6,               # Profundidade máxima da árvore (evita decorar os dados)
        min_samples_split=10,      # Mínimo de exemplos para dividir um nó
        min_samples_leaf=5,        # Mínimo de exemplos que uma ponta final (folha) deve ter
        random_state=42            # Garante que o resultado seja sempre o mesmo
    )

    # %%

    pipeline_final = Pipeline([
        ('preprocessamento_1', preprocessador),
        ('modelo', modelo_arvore)
    ])

    pipeline_final.fit(X_train, y_train)
    previsoes = pipeline_final.predict(X_test)

