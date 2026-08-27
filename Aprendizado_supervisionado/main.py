import gc
import matplotlib.pyplot as plt

from dados import carregar_dados
from modelos import criar_modelos, treinar_modelos
from avaliacao import (
    mostrar_comparacao,
    plotar_matriz_confusao,
    plotar_metricas,
    plotar_tempos,
    salvar_resultados,
)
from ajuste_rf import ajustar_random_forest


ARQUIVO = "/home/MOS/Downloads/dataset.csv"
METRICA_PRINCIPAL = "F1 Macro"


def main():

    print("=" * 80)
    print("APRENDIZADO SUPERVISIONADO - CONCESSÃO DE CRÉDITO")
    print("=" * 80)

    # ========================================================
    # 1. DADOS
    # ========================================================

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = carregar_dados(
        ARQUIVO
    )

    # ========================================================
    # 2. MODELOS
    # ========================================================

    modelos = criar_modelos()

    (
        resultados_df,
        melhor_nome,
        melhor_score,
        melhor_predicao
    ) = treinar_modelos(
        modelos,
        X_train,
        X_test,
        y_train,
        y_test,
        METRICA_PRINCIPAL
    )

    # ========================================================
    # 3. COMPARAÇÃO INICIAL
    # ========================================================

    mostrar_comparacao(
        resultados_df,
        METRICA_PRINCIPAL,
        melhor_nome,
        melhor_score
    )

    # ========================================================
    # 4. AJUSTE DO MELHOR MODELO
    # ========================================================

    melhor_modelo_final = melhor_nome
    melhor_score_final = melhor_score
    melhor_predicao_final = melhor_predicao.copy()
    melhores_parametros = None

    if melhor_nome == "Random Forest":

        (
            melhor_score_ajustado,
            melhor_predicao_ajustada,
            melhores_parametros,
            resultados_ajuste
        ) = ajustar_random_forest(
            X_train,
            X_test,
            y_train,
            y_test
        )

        if melhor_score_ajustado >= melhor_score:

            melhor_modelo_final = "Random Forest ajustado"
            melhor_score_final = melhor_score_ajustado
            melhor_predicao_final = melhor_predicao_ajustada.copy()

        resultados_ajuste.to_csv(
            "ajuste_random_forest_credito.csv",
            index=False
        )

        print(
            "\nResultados do ajuste salvos em: "
            "ajuste_random_forest_credito.csv"
        )

    # ========================================================
    # 5. MATRIZ DO PIPELINE FINAL
    # ========================================================

    plotar_matriz_confusao(
        y_test,
        melhor_predicao_final,
        melhor_modelo_final
    )

    # ========================================================
    # 6. GRÁFICOS
    # ========================================================

    plotar_metricas(
        resultados_df
    )

    plotar_tempos(
        resultados_df
    )

    # ========================================================
    # 7. RESUMO FINAL
    # ========================================================

    print()
    print("=" * 80)
    print("RESUMO FINAL")
    print("=" * 80)

    print(
        f"\nMelhor modelo inicial: "
        f"{melhor_nome}"
    )

    print(
        f"F1 Macro inicial: "
        f"{melhor_score:.4f}"
    )

    print(
        f"Pipeline final: "
        f"{melhor_modelo_final}"
    )

    print(
        f"F1 Macro final: "
        f"{melhor_score_final:.4f}"
    )

    if melhores_parametros is not None:

        print(
            "\nHiperparâmetros selecionados:"
        )

        for chave, valor in melhores_parametros.items():
            print(f"{chave}: {valor}")

    # ========================================================
    # 8. SALVAR
    # ========================================================

    salvar_resultados(
        resultados_df
    )

    del X_train
    del X_test
    gc.collect()

    # Abre todas as figuras somente no final.
    plt.show()


if __name__ == "__main__":
    main()
