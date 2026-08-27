import math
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

    # Inverte o trecho entre duas cidades
    nova_rota[i:j + 1] = reversed(
        nova_rota[i:j + 1]
    )

    return nova_rota


def simulated_annealing(
        distancias,
        numero_iteracoes=1000,
        temperatura_inicial=1000.0,
        taxa_resfriamento=0.995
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

    temperatura = (
        temperatura_inicial
    )

    historico = []

    # --------------------------------------------------------
    # ITERAÇÕES
    # --------------------------------------------------------

    for iteracao in range(
        1,
        numero_iteracoes + 1
    ):

        candidato = gerar_vizinho(
            rota_atual
        )

        custo_candidato = calcular_custo_rota(
            candidato,
            distancias
        )

        delta = (
            custo_candidato
            - custo_atual
        )

        # ----------------------------------------------------
        # CRITÉRIO DE ACEITAÇÃO
        # ----------------------------------------------------

        if delta < 0:

            aceitar = True

        else:

            probabilidade = math.exp(
                -delta
                / max(
                    temperatura,
                    1e-12
                )
            )

            aceitar = (
                random.random()
                < probabilidade
            )

        # ----------------------------------------------------
        # ATUALIZA SOLUÇÃO
        # ----------------------------------------------------

        if aceitar:

            rota_atual = candidato

            custo_atual = (
                custo_candidato
            )

        # ----------------------------------------------------
        # MELHOR SOLUÇÃO GLOBAL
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

        # ----------------------------------------------------
        # RESFRIAMENTO
        # ----------------------------------------------------

        temperatura *= (
            taxa_resfriamento
        )

        historico.append(
            melhor_custo
        )

        print(
            f"Iteração {iteracao:4d} | "
            f"Melhor custo = "
            f"{melhor_custo:.0f} | "
            f"T = {temperatura:.4f}"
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
