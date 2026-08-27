import gc
import time

import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from modelos import calcular_metricas


def ajustar_random_forest(
        X_train,
        X_test,
        y_train,
        y_test
):

    print()
    print("=" * 80)
    print(
        "AJUSTE DE HIPERPARÂMETROS "
        "- RANDOM FOREST"
    )
    print("=" * 80)

    configuracoes = [

        {
            "n_estimators": 60,
            "max_depth": 10,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": "balanced"
        },

        {
            "n_estimators": 100,
            "max_depth": 15,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": "balanced"
        },

        {
            "n_estimators": 150,
            "max_depth": 20,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": "balanced"
        },

        {
            "n_estimators": 200,
            "max_depth": None,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": "balanced"
        },

        {
            "n_estimators": 200,
            "max_depth": 20,
            "min_samples_split": 10,
            "min_samples_leaf": 4,
            "max_features": "sqrt",
            "class_weight": "balanced"
        }
    ]

    melhor_f1 = -1
    melhor_predicao = None
    melhores_parametros = None

    resultados = []

    for numero, parametros in enumerate(
        configuracoes,
        start=1
    ):

        print()
        print("-" * 80)
        print(f"TESTE {numero}")
        print("-" * 80)

        for chave, valor in parametros.items():
            print(
                f"{chave}: {valor}"
            )

        modelo = RandomForestClassifier(
            **parametros,
            random_state=42,
            n_jobs=2
        )

        inicio = time.perf_counter()

        modelo.fit(
            X_train,
            y_train
        )

        y_pred = modelo.predict(
            X_test
        )

        tempo = (
            time.perf_counter()
            - inicio
        )

        metricas = calcular_metricas(
            y_test,
            y_pred
        )

        print()

        for chave, valor in metricas.items():
            print(
                f"{chave:<20}: "
                f"{valor:.4f}"
            )

        print(
            f"Tempo              : "
            f"{tempo:.2f} s"
        )

        resultados.append({
            "Teste": numero,
            **parametros,
            **metricas,
            "Tempo (s)": tempo
        })

        if metricas["F1 Macro"] > melhor_f1:

            melhor_f1 = metricas[
                "F1 Macro"
            ]

            melhores_parametros = (
                parametros.copy()
            )

            melhor_predicao = (
                y_pred.copy()
            )

        del modelo
        del y_pred
        gc.collect()

    resultados_df = pd.DataFrame(
        resultados
    )

    resultados_df = (
        resultados_df
        .sort_values(
            by="F1 Macro",
            ascending=False
        )
    )

    print()
    print("=" * 80)
    print(
        "COMPARAÇÃO DOS HIPERPARÂMETROS"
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
        "MELHOR CONFIGURAÇÃO"
    )
    print("=" * 80)

    print(
        f"\nMelhor F1 Macro: "
        f"{melhor_f1:.4f}"
    )

    print(
        "\nHiperparâmetros:"
    )

    for chave, valor in melhores_parametros.items():
        print(
            f"{chave}: {valor}"
        )

    return (
        melhor_f1,
        melhor_predicao,
        melhores_parametros,
        resultados_df
    )
