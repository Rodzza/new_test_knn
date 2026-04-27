import os
import textwrap

os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), ".matplotlib")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def add_text_page(pdf, title, lines):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    y = 0.95
    ax.text(0.06, y, title, fontsize=18, fontweight="bold", va="top")
    y -= 0.06

    for line in lines:
        wrapped = textwrap.fill(line, width=88)
        ax.text(0.08, y, wrapped, fontsize=11, family="monospace", va="top")
        line_count = wrapped.count("\n") + 1
        y -= 0.03 * line_count + 0.012

    pdf.savefig(fig)
    plt.close(fig)


pseudocode_page_1 = [
    "PSEUDOCODIGO DA APLICACAO KNN",
    "",
    "INICIO",
    "",
    "importar bibliotecas necessarias",
    "configurar pasta local para arquivos temporarios do matplotlib",
    "",
    "carregar o arquivo 'genresTrain.csv' em uma tabela chamada data",
    "",
    "mostrar as primeiras linhas da tabela",
    "mostrar informacoes gerais da tabela",
    "mostrar a quantidade de amostras por genero",
    "",
    "definir X como todas as colunas de data, exceto 'GENRE'",
    "definir Y como a coluna 'GENRE'",
    "",
    "criar um padronizador chamado scaler usando StandardScaler",
    "",
    "dividir X e Y em conjuntos de treino e teste",
    "usar 80 por cento para treino",
    "usar 20 por cento para teste",
    "usar random_state = 42",
    "usar estratificacao com base em Y",
    "",
    "ajustar o scaler usando X_train e transformar X_train",
    "transformar X_test usando o mesmo scaler",
    "",
    "criar modelo KNN com 5 vizinhos",
    "treinar o modelo com X_train e Y_train",
    "",
    "gerar previsoes Y_pred usando X_test",
    "",
    "criar tabela cruzada entre Y_pred e Y_test",
    "calcular categorization accuracy",
    "catacc = soma da diagonal principal / numero de exemplos em X_test",
]


pseudocode_page_2 = [
    "CONTINUACAO",
    "",
    "mostrar categorization accuracy",
    "mostrar matriz de confusao",
    "mostrar relatorio de classificacao",
    "",
    "abrir arquivo PDF chamado 'avaliacao_knn.pdf'",
    "",
    "criar grafico de barras com a distribuicao dos generos",
    "salvar grafico no PDF",
    "",
    "criar grafico visual da matriz de confusao",
    "salvar grafico no PDF",
    "",
    "fechar arquivo PDF",
    "",
    "mostrar mensagem informando que o PDF foi gerado com sucesso",
    "",
    "FIM",
]


concept_page = [
    "VERSAO CONCEITUAL",
    "",
    "1. Ler os dados",
    "2. Entender os dados",
    "3. Separar entradas e resposta",
    "4. Dividir em treino e teste",
    "5. Padronizar as variaveis numericas",
    "6. Criar o modelo KNN",
    "7. Treinar o modelo",
    "8. Fazer previsoes",
    "9. Comparar previsoes com respostas reais",
    "10. Calcular metricas",
    "11. Gerar graficos",
    "12. Salvar os resultados em PDF",
    "",
    "Esse fluxo e uma estrutura muito comum em problemas de classificacao supervisionada.",
]


explanation_page = [
    "COMO LER ESSE PSEUDOCODIGO",
    "",
    "Pseudocodigo e uma forma intermediaria entre a ideia e o codigo real.",
    "Ele nao precisa seguir a sintaxe exata do Python.",
    "O objetivo dele e mostrar a logica do programa de forma clara.",
    "",
    "No seu caso, a aplicacao segue tres blocos principais:",
    "analise exploratoria inicial, preparacao dos dados, treinamento do modelo e avaliacao dos resultados.",
    "",
    "A etapa de padronizacao e importante porque o KNN calcula distancias.",
    "Quando as variaveis estao em escalas parecidas, nenhuma coluna domina a decisao apenas por ter valores numericos maiores.",
    "",
    "Isso ajuda bastante no aprendizado porque voce consegue enxergar primeiro o raciocinio e depois a implementacao.",
]


with PdfPages("pseudocodigo_knn.pdf") as pdf:
    add_text_page(pdf, "Pseudocodigo KNN", pseudocode_page_1)
    add_text_page(pdf, "Pseudocodigo KNN", pseudocode_page_2)
    add_text_page(pdf, "Pseudocodigo KNN", concept_page)
    add_text_page(pdf, "Pseudocodigo KNN", explanation_page)
