import os

os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), ".matplotlib")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Carregando o dataset de treino
data = pd.read_csv("genresTrain.csv")

# Visualizando informacoes basicas para a analise exploratoria
print("Primeiras linhas do dataset:")
print(data.head())

print("\nInformacoes gerais:")
print(data.info())

print("\nQuantidade de amostras por genero:")
print(data["GENRE"].value_counts())

# Separando as variaveis explicativas e a coluna alvo
X = data.drop("GENRE", axis=1)
Y = data["GENRE"]

scaler = StandardScaler()

# Dividindo o dataset em treino e teste
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Criando e treinando o modelo KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, Y_train)

# Fazendo previsoes
Y_pred = knn.predict(X_test)

# Calculando a categorization accuracy no mesmo estilo da formula em R
tabela = pd.crosstab(Y_pred, Y_test)
catacc = tabela.to_numpy().diagonal().sum() / X_test.shape[0]

# Exibindo metricas no terminal
print("\nCategorization accuracy:")
print(catacc)

print("\nMatriz de confusao:")
print(confusion_matrix(Y_test, Y_pred))

print("\nRelatorio de classificacao:")
relatorio_classificacao = classification_report(Y_test, Y_pred)
relatorio_classificacao_dict = classification_report(Y_test, Y_pred, output_dict=True)
print(relatorio_classificacao)

# Preparando os dados do relatorio de classificacao para gerar graficos
classes = [classe for classe in relatorio_classificacao_dict.keys() if classe in knn.classes_]
metricas = pd.DataFrame(relatorio_classificacao_dict).T.loc[
    classes, ["precision", "recall", "f1-score", "support"]
]

# Salvando os graficos em um unico PDF
with PdfPages("avaliacao_knn.pdf") as pdf:
    # Grafico 1: distribuicao das classes no dataset
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    data["GENRE"].value_counts().sort_index().plot(kind="bar", ax=ax1, color="steelblue")
    ax1.set_title("Distribuicao de Generos no Dataset de Treino")
    ax1.set_xlabel("Genero")
    ax1.set_ylabel("Quantidade")
    ax1.tick_params(axis="x", rotation=45)
    fig1.tight_layout()
    pdf.savefig(fig1)
    plt.close(fig1)

    # Grafico 2: matriz de confusao do modelo
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(
        Y_test,
        Y_pred,
        xticks_rotation=45,
        cmap="Blues",
        ax=ax2,
    )
    ax2.set_title("Matriz de Confusao - KNN")
    fig2.tight_layout()
    pdf.savefig(fig2)
    plt.close(fig2)

    # Grafico 3: precision, recall e f1-score por genero
    fig3, ax3 = plt.subplots(figsize=(12, 7))
    metricas[["precision", "recall", "f1-score"]].plot(kind="bar", ax=ax3)
    ax3.set_title("Relatorio de Classificacao - Metricas por Genero")
    ax3.set_xlabel("Genero")
    ax3.set_ylabel("Valor da Metrica")
    ax3.set_ylim(0, 1)
    ax3.tick_params(axis="x", rotation=45)
    ax3.legend(title="Metrica")
    fig3.tight_layout()
    pdf.savefig(fig3)
    plt.close(fig3)

    # Grafico 4: support por genero
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    metricas["support"].plot(kind="bar", ax=ax4, color="seagreen")
    ax4.set_title("Relatorio de Classificacao - Support por Genero")
    ax4.set_xlabel("Genero")
    ax4.set_ylabel("Quantidade de Amostras no Teste")
    ax4.tick_params(axis="x", rotation=45)
    fig4.tight_layout()
    pdf.savefig(fig4)
    plt.close(fig4)

print("\nArquivo PDF gerado com sucesso: avaliacao_knn.pdf")
