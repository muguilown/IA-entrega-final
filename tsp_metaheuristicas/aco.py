import random
import time
import numpy as np

from tsp_utils import calcular_custo_rota


def escolher_proxima_cidade(
    cidade_atual,
    nao_visitadas,
    feromonios,
    distancias,
    alpha,
    beta,
):
    atratividades = []
    cidades_validas = []

    for cidade in nao_visitadas:
        distancia = distancias[cidade_atual][cidade]
        if distancia <= 0:
            continue

        tau = feromonios[cidade_atual][cidade] ** alpha
        eta = (1.0 / distancia) ** beta
        atratividades.append(tau * eta)
        cidades_validas.append(cidade)

    if not cidades_validas:
        return random.choice(nao_visitadas)

    atratividades = np.array(atratividades, dtype=float)
    soma = atratividades.sum()

    if soma <= 0 or not np.isfinite(soma):
        return random.choice(cidades_validas)

    probabilidades = atratividades / soma
    indice = np.random.choice(len(cidades_validas), p=probabilidades)
    return cidades_validas[indice]


def construir_rota(
    n_cidades,
    feromonios,
    distancias,
    alpha,
    beta,
):
    cidade_inicial = random.randrange(n_cidades)
    rota = [cidade_inicial]
    nao_visitadas = list(range(n_cidades))
    nao_visitadas.remove(cidade_inicial)

    while nao_visitadas:
        cidade_atual = rota[-1]
        proxima = escolher_proxima_cidade(
            cidade_atual,
            nao_visitadas,
            feromonios,
            distancias,
            alpha,
            beta,
        )
        rota.append(proxima)
        nao_visitadas.remove(proxima)

    return rota


def aco(
    distancias,
    numero_formigas=30,
    numero_iteracoes=100,
    alpha=1.0,
    beta=3.0,
    evaporacao=0.5,
    q=100.0,
):
    n_cidades = len(distancias)
    feromonios = np.ones((n_cidades, n_cidades), dtype=float)

    melhor_rota_global = None
    melhor_custo_global = float("inf")
    historico = []

    inicio = time.perf_counter()

    for iteracao in range(numero_iteracoes):
        rotas = []
        custos = []

        for _ in range(numero_formigas):
            rota = construir_rota(
                n_cidades,
                feromonios,
                distancias,
                alpha,
                beta,
            )
            custo = calcular_custo_rota(rota, distancias)

            rotas.append(rota)
            custos.append(custo)

            if custo < melhor_custo_global:
                melhor_custo_global = custo
                melhor_rota_global = rota.copy()

        feromonios *= (1.0 - evaporacao)
        feromonios = np.maximum(feromonios, 1e-12)

        for rota, custo in zip(rotas, custos):
            if custo <= 0:
                continue

            deposito = q / custo

            for i in range(len(rota) - 1):
                cidade_a = rota[i]
                cidade_b = rota[i + 1]
                feromonios[cidade_a][cidade_b] += deposito
                feromonios[cidade_b][cidade_a] += deposito

            cidade_a = rota[-1]
            cidade_b = rota[0]
            feromonios[cidade_a][cidade_b] += deposito
            feromonios[cidade_b][cidade_a] += deposito

        historico.append(melhor_custo_global)

        print(
            f"Iteração {iteracao + 1:3d} | "
            f"Melhor custo = {melhor_custo_global:.0f}"
        )

    tempo_execucao = time.perf_counter() - inicio

    return (
        melhor_rota_global,
        melhor_custo_global,
        historico,
        tempo_execucao,
    )
