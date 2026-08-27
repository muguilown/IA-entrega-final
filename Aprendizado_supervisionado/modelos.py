import gc
import time

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


def criar_modelos():

    modelos = {

        "Random Forest":
            RandomForestClassifier(
                n_estimators=60,
                max_depth=10,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42,
                n_jobs=2
            ),

        "Regressão Logística":
            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "modelo",
                    LogisticRegression(
                        solver="saga",
                        max_iter=500,
                        tol=1e-3,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=2
                    )
                )
            ]),

        "SVM":
            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "modelo",
                    LinearSVC(
                        class_weight="balanced",
                        max_iter=3000,
                        tol=1e-3,
                        random_state=42
                    )
                )
            ]),

        "MLP":
            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "modelo",
                    MLPClassifier(
                        hidden_layer_sizes=(50,),
                        max_iter=80,
                        batch_size=256,
                        early_stopping=True,
                        validation_fraction=0.10,
                        random_state=42
                    )
                )
            ]),

        "KNN":
            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "modelo",
                    KNeighborsClassifier(
                        n_neighbors=5,
                        n_jobs=2
                    )
                )
            ])
    }

    return modelos


def calcular_metricas(
        y_test,
        y_pred
):

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision_0 = precision_score(
        y_test,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    recall_0 = recall_score(
        y_test,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    f1_0 = f1_score(
        y_test,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    f1_macro = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    return {
        "Accuracy": accuracy,
        "Precision classe 0": precision_0,
        "Recall classe 0": recall_0,
        "F1 classe 0": f1_0,
        "F1 Macro": f1_macro
    }


def treinar_modelos(
        modelos,
        X_train,
        X_test,
        y_train,
        y_test,
        metrica_principal
):

    resultados = []

    melhor_nome = None
    melhor_score = -1
    melhor_predicao = None

    for nome, modelo in modelos.items():

        print()
        print("=" * 80)
        print(
            f"TREINANDO: {nome}"
        )
        print("=" * 80)

        inicio = time.perf_counter()

        modelo.fit(
            X_train,
            y_train
        )

        print(
            "Treinamento concluído. "
            "Fazendo previsões..."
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

        resultado = {
            "Modelo": nome,
            **metricas,
            "Tempo (s)": tempo
        }

        resultados.append(
            resultado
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

        print(
            "\nRelatório de classificação:"
        )

        print(
            classification_report(
                y_test,
                y_pred,
                digits=4,
                zero_division=0
            )
        )

        score_atual = metricas[
            metrica_principal
        ]

        if score_atual > melhor_score:

            melhor_score = score_atual
            melhor_nome = nome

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
            by=metrica_principal,
            ascending=False
        )
    )

    return (
        resultados_df,
        melhor_nome,
        melhor_score,
        melhor_predicao
    )
