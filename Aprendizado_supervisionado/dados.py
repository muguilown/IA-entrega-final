import gc
import pandas as pd

from sklearn.model_selection import train_test_split


def carregar_dados(arquivo):

    print("\nLendo dataset...")

    df = pd.read_csv(
        arquivo
    )

    print(
        f"\nDimensão do dataset: "
        f"{df.shape}"
    )

    print(
        f"Número de registros: "
        f"{df.shape[0]}"
    )

    print(
        f"Número de colunas: "
        f"{df.shape[1]}"
    )

    # ========================================================
    # ANÁLISE INICIAL
    # ========================================================

    print(
        "\nDistribuição da variável Y:"
    )

    print(
        df["Y"].value_counts()
    )

    print(
        "\nDistribuição percentual:"
    )

    print(
        df["Y"]
        .value_counts(
            normalize=True
        )
        * 100
    )

    print(
        "\nQuantidade total de "
        "valores ausentes:"
    )

    print(
        df.isnull()
        .sum()
        .sum()
    )

    # ========================================================
    # FEATURES E TARGET
    # ========================================================

    X = (
        df
        .drop(
            columns=[
                "ID",
                "Y"
            ]
        )
        .astype(
            "float32"
        )
    )

    y = (
        df["Y"]
        .astype(
            "int8"
        )
    )

    print(
        f"\nNúmero de features utilizadas: "
        f"{X.shape[1]}"
    )

    del df
    gc.collect()

    # ========================================================
    # TREINO / TESTE
    # ========================================================

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    del X
    gc.collect()

    print(
        "\nDivisão dos dados:"
    )

    print(
        f"Treino: "
        f"{X_train.shape[0]} registros"
    )

    print(
        f"Teste : "
        f"{X_test.shape[0]} registros"
    )

    print(
        "\nDistribuição no treino:"
    )

    print(
        y_train.value_counts(
            normalize=True
        )
        * 100
    )

    print(
        "\nDistribuição no teste:"
    )

    print(
        y_test.value_counts(
            normalize=True
        )
        * 100
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )
