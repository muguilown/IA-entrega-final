import random
import time

from tsp_utils import calcular_custo_rota


def gerar_vizinho(rota):

    nova_rota = rota.copy()

    i, j = random.sample(
        range(len(nova_rota)),
        2
    )

    if i > j:
        i, j = j, i

    # Inverte um segmento da rota
    # operação semelhante ao 2-opt
    nova_rota[i:j + 1] = reversed(
        nova_rota[i:j + 1]
    )

    movimento = (
        i,
        j
    )

    return nova_rota, movimento


def busca_tabu(
        distancias,
        numero_iteracoes=100,
        tamanho_lista_tabu=20,
        numero_vizinhos=50
):

    inicio = time.perf_counter()

    n_cidades = len(
        distancias
    )

    # --------------------------------------------------------
    # SOLUÇÃO INICIAL
    # --------------------------------------------------------

    rota_atual = list(
        range(n_cidades)
    )

    random.shuffle(
        rota_atual
    )

    custo_atual = calcular_custo_rota(
        rota_atual,
        distancias
    )

    melhor_rota = rota_atual.copy()

    melhor_custo = custo_atual

    # --------------------------------------------------------
    # LISTA TABU
    # --------------------------------------------------------

    lista_tabu = []

    historico = []

    # --------------------------------------------------------
    # ITERAÇÕES
    # --------------------------------------------------------

    for iteracao in range(
        1,
        numero_iteracoes + 1
    ):

        melhor_vizinho = None

        melhor_custo_vizinho = float(
            "inf"
        )

        melhor_movimento = None

        # ----------------------------------------------------
        # GERA VIZINHANÇA
        # ----------------------------------------------------

        for _ in range(
            numero_vizinhos
        ):

            (
                candidato,
                movimento
            ) = gerar_vizinho(
                rota_atual
            )

            custo_candidato = calcular_custo_rota(
                candidato,
                distancias
            )

            movimento_tabu = (
                movimento in lista_tabu
            )

            # Critério de aspiração:
            # permite movimento tabu se gerar
            # uma solução globalmente melhor.
            aspiracao = (
                custo_candidato
                < melhor_custo
            )

            if (
                not movimento_tabu
                or aspiracao
            ):

                if (
                    custo_candidato
                    < melhor_custo_vizinho
                ):

                    melhor_vizinho = candidato

                    melhor_custo_vizinho = (
                        custo_candidato
                    )

                    melhor_movimento = (
                        movimento
                    )

        # Caso nenhum candidato tenha sido aceito
        if melhor_vizinho is None:
            continue

        # ----------------------------------------------------
        # ATUALIZA SOLUÇÃO ATUAL
        # ----------------------------------------------------

        rota_atual = (
            melhor_vizinho
        )

        custo_atual = (
            melhor_custo_vizinho
        )

        # ----------------------------------------------------
        # ATUALIZA LISTA TABU
        # ----------------------------------------------------

        lista_tabu.append(
            melhor_movimento
        )

        if (
            len(lista_tabu)
            > tamanho_lista_tabu
        ):

            lista_tabu.pop(0)

        # ----------------------------------------------------
        # ATUALIZA MELHOR SOLUÇÃO GLOBAL
        # ----------------------------------------------------

        if (
            custo_atual
            < melhor_custo
        ):

            melhor_custo = (
                custo_atual
            )

            melhor_rota = (
                rota_atual.copy()
            )

        historico.append(
            melhor_custo
        )

        print(
            f"Iteração {iteracao:4d} | "
            f"Melhor custo = "
            f"{melhor_custo:.0f}"
        )

    fim = time.perf_counter()

    tempo = (
        fim - inicio
    )

    return (
        melhor_rota,
        melhor_custo,
        historico,
        tempo
    )
