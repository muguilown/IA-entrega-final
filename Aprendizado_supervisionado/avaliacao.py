import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)


def mostrar_comparacao(
        resultados_df,
        metrica_principal,
        melhor_nome,
        melhor_score
):

    print()
    print("=" * 80)
    print(
        "COMPARAÇÃO ENTRE OS MODELOS"
    )
    print("=" * 80)

    print(
        resultados_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print()
    print("=" * 80)
    print(
        "MELHOR PIPELINE INICIAL"
    )
    print("=" * 80)

    print(
        f"\nMétrica principal: "
        f"{metrica_principal}"
    )

    print(
        f"Melhor modelo: "
        f"{melhor_nome}"
    )

    print(
        f"F1 Macro inicial: "
        f"{melhor_score:.4f}"
    )


def plotar_matriz_confusao(
        y_test,
        y_pred,
        nome_modelo
):

    matriz = confusion_matrix(
        y_test,
        y_pred
    )

    print()
    print("=" * 80)
    print(
        "MATRIZ DE CONFUSÃO "
        "- PIPELINE FINAL"
    )
    print("=" * 80)

    print(
        "\nMatriz de confusão:"
    )

    print(
        matriz
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=[0, 1]
    )

    disp.plot(
        values_format="d"
    )

    plt.title(
        f"Matriz de Confusão - "
        f"{nome_modelo}"
    )

    plt.tight_layout()


def plotar_metricas(
        resultados_df
):

    metricas = (
        resultados_df
        .set_index(
            "Modelo"
        )
        [[
            "Accuracy",
            "Precision classe 0",
            "Recall classe 0",
            "F1 classe 0",
            "F1 Macro"
        ]]
    )

    metricas.plot(
        kind="bar",
        figsize=(12, 7)
    )

    plt.title(
        "Comparação dos modelos"
    )

    plt.ylabel(
        "Valor da métrica"
    )

    plt.xlabel(
        "Modelo"
    )

    plt.ylim(
        0,
        1
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.tight_layout()


def plotar_tempos(
        resultados_df
):

    resultados_df.plot(
        x="Modelo",
        y="Tempo (s)",
        kind="bar",
        figsize=(9, 6),
        legend=False
    )

    plt.title(
        "Tempo de treinamento e predição"
    )

    plt.ylabel(
        "Tempo (segundos)"
    )

    plt.xlabel(
        "Modelo"
    )

    plt.xticks(
        rotation=25,
        ha="right"
    )

    plt.tight_layout()


def salvar_resultados(
        resultados_df
):

    arquivo = (
        "comparacao_5_modelos_credito.csv"
    )

    resultados_df.to_csv(
        arquivo,
        index=False
    )

    print(
        f"\nTabela salva em: "
        f"{arquivo}"
    )
