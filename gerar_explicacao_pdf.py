import os
import textwrap

os.environ["MPLCONFIGDIR"] = os.path.join(os.getcwd(), ".matplotlib")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def add_page(pdf, title, paragraphs):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    y = 0.95
    ax.text(0.06, y, title, fontsize=18, fontweight="bold", va="top")
    y -= 0.05

    for paragraph in paragraphs:
        wrapped = textwrap.fill(paragraph, width=88)
        ax.text(0.06, y, wrapped, fontsize=11, va="top")
        line_count = wrapped.count("\n") + 1
        y -= 0.03 * line_count + 0.025

    pdf.savefig(fig)
    plt.close(fig)


with PdfPages("explicacao_knn_aplicacao.pdf") as pdf:
    add_page(
        pdf,
        "Explicacao do Codigo KNN",
        [
            "Este documento explica o arquivo knn_aplication.py passo a passo. A ideia e mostrar o que cada parte faz de um jeito acessivel para quem esta comecando em analise exploratoria de dados e machine learning.",
            "Antes de pensar no modelo, vale lembrar a visao geral: temos um conjunto de musicas com varias medidas numericas extraidas do audio. O objetivo e usar essas medidas para prever o genero musical da musica, como Pop, Jazz, Rock, Blues, Metal ou Classical.",
            "Em machine learning, isso e um problema de classificacao. Classificacao quer dizer que o modelo deve escolher uma categoria entre varias opcoes possiveis.",
        ],
    )

    add_page(
        pdf,
        "Parte 1: Importacoes",
        [
            "As primeiras linhas importam bibliotecas. Biblioteca e um conjunto de ferramentas prontas que evitam que a gente precise programar tudo do zero.",
            "os: usado aqui para configurar uma pasta local do Matplotlib. Isso evita avisos de permissao quando os graficos sao gerados.",
            "matplotlib.pyplot: usado para criar graficos.",
            "pandas: usado para carregar e manipular tabelas de dados. Em analise de dados, ele e uma das bibliotecas mais importantes.",
            "PdfPages: permite salvar varias figuras em um unico arquivo PDF.",
            "train_test_split: separa os dados em uma parte para treino e outra para teste.",
            "KNeighborsClassifier: implementa o algoritmo KNN.",
            "StandardScaler: padroniza as variaveis numericas para que todas fiquem em uma escala comparavel.",
            "classification_report, confusion_matrix e ConfusionMatrixDisplay: ajudam a avaliar o desempenho do modelo.",
        ],
    )

    add_page(
        pdf,
        "Parte 2: Leitura dos Dados",
        [
            "A linha data = pd.read_csv('genresTrain.csv') abre o arquivo CSV e o transforma em um DataFrame. DataFrame e como se fosse uma tabela do Excel dentro do Python.",
            "Cada linha da tabela representa uma musica. Quase todas as colunas guardam caracteristicas numericas extraidas do audio. A coluna GENRE guarda a resposta correta, isto e, o genero musical daquela musica.",
            "Quando voce comeca uma analise exploratoria, o primeiro passo geralmente e exatamente esse: carregar os dados e verificar se a leitura deu certo.",
        ],
    )

    add_page(
        pdf,
        "Parte 3: Inspecao Inicial",
        [
            "print(data.head()) mostra as primeiras linhas da tabela. Isso ajuda voce a confirmar se os dados parecem razoaveis e se os nomes das colunas estao corretos.",
            "print(data.info()) mostra quantas linhas e colunas existem, quais sao os tipos dos dados e se ha valores nulos. Essa etapa e muito importante na analise exploratoria.",
            "print(data['GENRE'].value_counts()) conta quantas musicas existem em cada genero. Isso ajuda a perceber se as classes estao balanceadas ou se alguns generos aparecem muito mais do que outros.",
            "No seu conjunto, Classical e Jazz aparecem bastante, enquanto Metal aparece menos. Isso pode influenciar o desempenho do modelo.",
        ],
    )

    add_page(
        pdf,
        "Parte 4: X e y",
        [
            "Em machine learning, quase sempre separamos os dados em duas partes: X e y.",
            "X representa as features, isto e, as caracteristicas de entrada. No seu codigo, X recebe todas as colunas menos GENRE.",
            "Y representa o target, isto e, a resposta que queremos prever. No seu caso, Y e a coluna GENRE.",
            "A linha X = data.drop('GENRE', axis=1) cria a tabela de entrada removendo a coluna de resposta. A linha Y = data['GENRE'] pega apenas a coluna resposta.",
        ],
    )

    add_page(
        pdf,
        "Parte 5: Separacao em Treino e Teste",
        [
            "A funcao train_test_split divide os dados em dois grupos. Um grupo e usado para ensinar o modelo. O outro grupo e usado para verificar se ele aprendeu de verdade.",
            "X_train e Y_train formam o conjunto de treino. X_test e Y_test formam o conjunto de teste.",
            "test_size=0.2 significa que 20 por cento dos dados vao para teste e 80 por cento ficam para treino.",
            "random_state=42 faz a divisao ser reproduzivel. Isso significa que, ao rodar de novo, a divisao sera a mesma.",
            "stratify=Y tenta manter proporcoes parecidas de generos tanto no treino quanto no teste. Isso e uma boa pratica quando estamos classificando categorias.",
        ],
    )

    add_page(
        pdf,
        "Parte 6: Padronizacao dos Dados",
        [
            "Depois da divisao em treino e teste, o codigo usa StandardScaler para padronizar as variaveis numericas.",
            "Padronizar significa transformar as colunas para que elas tenham media proxima de 0 e desvio padrao proximo de 1.",
            "Isso e especialmente importante no KNN, porque o algoritmo compara distancias entre exemplos. Se uma coluna tiver valores muito maiores que as outras, ela pode dominar o calculo da distancia.",
            "O codigo usa scaler.fit_transform(X_train) no treino. Isso calcula os parametros da padronizacao usando apenas o conjunto de treino e ja transforma esses dados.",
            "Depois usa scaler.transform(X_test) no teste. Assim, o conjunto de teste e transformado com a mesma regra aprendida no treino, evitando vazamento de informacao.",
        ],
    )

    add_page(
        pdf,
        "Parte 7: O Que e KNN",
        [
            "KNN significa K-Nearest Neighbors, ou k-vizinhos mais proximos.",
            "A ideia e simples: para classificar uma musica nova, o algoritmo procura as musicas mais parecidas com ela no conjunto de treino. Depois, ele olha qual genero aparece mais entre essas musicas vizinhas.",
            "No seu codigo, KNeighborsClassifier(n_neighbors=5) diz que o algoritmo vai olhar os 5 vizinhos mais proximos.",
            "Depois, knn.fit(X_train, Y_train) e a etapa de treino. No KNN, o treino e basicamente guardar os exemplos de treino para comparar com eles depois.",
        ],
    )

    add_page(
        pdf,
        "Parte 8: Predicao",
        [
            "A linha y_pred = knn.predict(X_test) pede para o modelo prever o genero das musicas do conjunto de teste.",
            "Y_pred guarda as respostas previstas pelo modelo. Y_test guarda as respostas reais, ou seja, o gabarito.",
            "A comparacao entre Y_pred e Y_test e o que permite avaliar a qualidade do modelo.",
        ],
    )

    add_page(
        pdf,
        "Parte 9: Categorization Accuracy",
        [
            "Depois da predicao, o codigo calcula a categorization accuracy do mesmo jeito que a formula em R que voce mostrou.",
            "pd.crosstab(Y_pred, Y_test) monta uma tabela cruzando valores previstos e valores reais. Essa tabela e parecida com uma matriz de confusao.",
            "A diagonal principal dessa tabela representa os acertos. Quando previsto e real sao iguais, temos uma classificacao correta.",
            "tabela.to_numpy().diagonal().sum() soma todos os acertos. Depois, dividimos pelo numero de exemplos em X_test. O resultado e a proporcao de acertos.",
            "Essa metrica tambem e conhecida simplesmente como accuracy.",
        ],
    )

    add_page(
        pdf,
        "Parte 10: Matriz de Confusao e Relatorio",
        [
            "confusion_matrix(Y_test, Y_pred) gera uma matriz que mostra onde o modelo acertou e onde ele confundiu um genero com outro.",
            "Se houver muitos valores fora da diagonal principal, isso significa que o modelo esta confundindo bastante as classes.",
            "classification_report(Y_test, Y_pred) mostra precision, recall e f1-score para cada genero.",
            "Precision responde: quando o modelo disse que era um genero, quantas vezes ele acertou.",
            "Recall responde: de todas as musicas que realmente eram daquele genero, quantas o modelo conseguiu encontrar.",
            "F1-score tenta equilibrar precision e recall em uma unica medida.",
        ],
    )

    add_page(
        pdf,
        "Parte 11: Graficos em PDF",
        [
            "No final, o codigo usa PdfPages para salvar graficos em um arquivo chamado avaliacao_knn.pdf.",
            "O primeiro grafico mostra a distribuicao das classes, ou seja, quantas musicas existem em cada genero. Esse grafico ajuda na analise exploratoria.",
            "O segundo grafico mostra a matriz de confusao desenhada de forma visual. Isso facilita muito enxergar onde o modelo esta errando mais.",
            "Essa ideia de salvar figuras em PDF e util porque voce pode montar um relatorio da sua analise e guardar os resultados de forma organizada.",
        ],
    )

    add_page(
        pdf,
        "Como Interpretar Seu Resultado Atual",
        [
            "A accuracy mostra a proporcao de musicas classificadas corretamente no conjunto de teste.",
            "Como o codigo ja usa StandardScaler, o resultado atual tende a ser mais justo para o KNN do que uma versao sem padronizacao.",
            "Mesmo assim, e normal que o KNN nao seja perfeito, porque generos musicais podem compartilhar caracteristicas parecidas de audio.",
            "Outro proximo passo interessante seria testar valores diferentes de k, como 3, 7, 9 ou 11, para comparar o desempenho.",
            "Tambem seria possivel comparar o KNN com outros modelos de classificacao, como arvore de decisao, random forest ou regressao logistica.",
        ],
    )

    add_page(
        pdf,
        "Resumo Mental do Fluxo",
        [
            "1. Carrego os dados.",
            "2. Examino os dados para entender estrutura, tipos e distribuicao das classes.",
            "3. Separo entradas X e saida y.",
            "4. Divido em treino e teste.",
            "5. Padronizo as variaveis numericas.",
            "6. Escolho um modelo.",
            "7. Treino o modelo.",
            "8. Faco previsoes.",
            "9. Avalio com accuracy, matriz de confusao e relatorio de classificacao.",
            "10. Salvo os resultados em graficos para estudar depois.",
            "Se voce guardar esse roteiro, ele vai servir para muitos outros problemas de classificacao alem deste projeto.",
        ],
    )
