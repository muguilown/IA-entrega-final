import os
import random
import numpy as np
import matplotlib.pyplot as plt

from tsp_utils import (
    ler_tsplib,
    rota_aleatoria,
    calcular_custo_rota,
    plotar_rota,
    plotar_convergencia,
)

from aco import aco
from tabu import busca_tabu
from simulated_annealing import simulated_annealing


# ============================================================
# ARQUIVO TSP
# ============================================================

def obter_arquivo():

    nome_arquivo = input(
        "Digite o nome do arquivo TSP "
        "(com extensão .tsp): "
    ).strip()

    if not nome_arquivo.lower().endswith(".tsp"):
        nome_arquivo += ".tsp"

    pasta_programa = os.path.dirname(
        os.path.abspath(__file__)
    )

    # Procura na pasta principal
    caminho = os.path.join(
        pasta_programa,
        nome_arquivo
    )

    # Se não encontrar, procura em datasets/
    if not os.path.isfile(caminho):

        caminho_datasets = os.path.join(
            pasta_programa,
            "datasets",
            nome_arquivo
        )

        if os.path.isfile(caminho_datasets):
            caminho = caminho_datasets

        else:
            print(
                f"\nArquivo '{nome_arquivo}' "
                "não encontrado."
            )

            print(
                "Coloque o arquivo .tsp "
                "na pasta do programa "
                "ou em datasets/."
            )

            raise SystemExit

    return nome_arquivo, caminho


# ============================================================
# PROCURA AUTOMATICAMENTE A SOLUÇÃO ÓTIMA
# ============================================================

def procurar_opt_tour(caminho_tsp):

    pasta = os.path.dirname(caminho_tsp)

    nome_tsp = os.path.basename(caminho_tsp)

    nome_base = os.path.splitext(
        nome_tsp
    )[0]

    # Possíveis padrões de nome
    candidatos = [
        f"{nome_base}.opt.tour",
        f"{nome_tsp}.opt.tour",
        f"{nome_tsp}.optbc.tour",
        f"{nome_base}.tsp.opt.tour",
        f"{nome_base}.tsp.optbc.tour",
    ]

    for nome in candidatos:

        caminho = os.path.join(
            pasta,
            nome
        )

        if os.path.isfile(caminho):
            return caminho

    # Procura também qualquer arquivo que comece
    # pelo nome da instância e termine com .tour
    for arquivo in os.listdir(pasta):

        arquivo_lower = arquivo.lower()

        if (
            arquivo_lower.startswith(
                nome_base.lower()
            )
            and arquivo_lower.endswith(
                ".tour"
            )
        ):
            return os.path.join(
                pasta,
                arquivo
            )

    return None


# ============================================================
# LEITURA DO .OPT.TOUR
# ============================================================

def ler_opt_tour(caminho, ids):

    rota_ids = []

    lendo_rota = False

    with open(
        caminho,
        "r"
    ) as arquivo:

        for linha in arquivo:

            linha = linha.strip()

            if linha == "TOUR_SECTION":
                lendo_rota = True
                continue

            if not lendo_rota:
                continue

            if linha in (
                "-1",
                "EOF"
            ):
                break

            try:
                cidade = int(linha)

                rota_ids.append(
                    cidade
                )

            except ValueError:
                continue

    if not rota_ids:

        raise ValueError(
            "Nenhuma cidade encontrada "
            "no arquivo .opt.tour."
        )

    # Converte IDs das cidades
    # para índices da matriz
    mapa_ids = {
        cidade_id: indice
        for indice, cidade_id
        in enumerate(ids)
    }

    rota_indices = []

    for cidade in rota_ids:

        if cidade not in mapa_ids:

            raise ValueError(
                f"Cidade {cidade} do arquivo "
                ".opt.tour não encontrada "
                "na instância TSP."
            )

        rota_indices.append(
            mapa_ids[cidade]
        )

    return rota_indices


# ============================================================
# CARREGA E CALCULA O ÓTIMO
# ============================================================

def obter_solucao_otima(
        caminho_tsp,
        ids,
        distancias
):

    caminho_opt = procurar_opt_tour(
        caminho_tsp
    )

    if caminho_opt is None:

        print()
        print("=" * 65)
        print("SOLUÇÃO ÓTIMA")
        print("=" * 65)

        print(
            "Arquivo .opt.tour não encontrado."
        )

        print(
            "O programa continuará sem calcular "
            "o gap para o ótimo."
        )

        return None, None, None

    rota_otima = ler_opt_tour(
        caminho_opt,
        ids
    )

    custo_otimo = calcular_custo_rota(
        rota_otima,
        distancias
    )

    print()
    print("=" * 65)
    print("SOLUÇÃO ÓTIMA")
    print("=" * 65)

    print(
        f"Arquivo encontrado: "
        f"{os.path.basename(caminho_opt)}"
    )

    print(
        f"Custo ótimo calculado: "
        f"{custo_otimo:.0f}"
    )

    return (
        rota_otima,
        custo_otimo,
        caminho_opt
    )


# ============================================================
# RESULTADOS
# ============================================================

def mostrar_resultado(
        algoritmo,
        ids,
        coordenadas,
        info,
        custo_base,
        custo_otimo,
        melhor_rota,
        melhor_custo,
        historico,
        tempo
):

    melhoria = (
        (custo_base - melhor_custo)
        / custo_base
        * 100
    )

    if custo_otimo is not None:

        gap = (
            (melhor_custo - custo_otimo)
            / custo_otimo
            * 100
        )

    else:
        gap = None

    nome_instancia = info.get(
        "NAME",
        "desconhecida"
    )

    melhor_rota_ids = [
        ids[i]
        for i in melhor_rota
    ]

    print()
    print("=" * 65)
    print("RESULTADOS")
    print("=" * 65)

    print(
        f"\nAlgoritmo: "
        f"{algoritmo}"
    )

    print(
        f"Instância: "
        f"{nome_instancia}"
    )

    print(
        f"Número de cidades: "
        f"{len(ids)}"
    )

    print(
        f"Custo da rota aleatória: "
        f"{custo_base:.0f}"
    )

    if custo_otimo is not None:

        print(
            f"Custo ótimo conhecido: "
            f"{custo_otimo:.0f}"
        )

    print(
        f"Melhor custo {algoritmo}: "
        f"{melhor_custo:.0f}"
    )

    print(
        f"Melhoria em relação "
        f"ao baseline: "
        f"{melhoria:.2f}%"
    )

    if gap is not None:

        print(
            f"Gap para o ótimo: "
            f"{gap:.2f}%"
        )

    print(
        f"Tempo de execução: "
        f"{tempo:.4f} segundos"
    )

    print(
        "\nMelhor rota encontrada:"
    )

    print(
        " -> ".join(
            map(
                str,
                melhor_rota_ids
            )
        )
    )

    print(
        f" -> {melhor_rota_ids[0]}"
    )

    plotar_rota(
        coordenadas,
        melhor_rota,
        melhor_custo,
        nome_instancia,
        algoritmo
    )

    plotar_convergencia(
        historico,
        nome_instancia,
        algoritmo
    )

    return {
        "algoritmo": algoritmo,
        "custo": melhor_custo,
        "melhoria": melhoria,
        "gap": gap,
        "tempo": tempo,
        "historico": historico,
    }


# ============================================================
# ACO
# ============================================================

def executar_aco(
        ids,
        distancias,
        coordenadas,
        info,
        custo_base,
        custo_otimo
):

    print()
    print("=" * 65)
    print("CONFIGURAÇÃO DO ACO")
    print("=" * 65)

    numero_formigas = int(
        input(
            "Número de formigas: "
        )
    )

    numero_iteracoes = int(
        input(
            "Número de iterações: "
        )
    )

    alpha = 1.0
    beta = 3.0
    evaporacao = 0.5
    q = 100.0

    print()
    print("=" * 65)
    print("EXECUTANDO ACO")
    print("=" * 65)

    print(
        f"\nNúmero de formigas  : "
        f"{numero_formigas}"
    )

    print(
        f"Número de iterações : "
        f"{numero_iteracoes}"
    )

    print(
        f"Alpha               : "
        f"{alpha}"
    )

    print(
        f"Beta                : "
        f"{beta}"
    )

    print(
        f"Evaporação          : "
        f"{evaporacao}"
    )

    print(
        f"Q                   : "
        f"{q}"
    )

    print()

    (
        melhor_rota,
        melhor_custo,
        historico,
        tempo
    ) = aco(
        distancias,
        numero_formigas=numero_formigas,
        numero_iteracoes=numero_iteracoes,
        alpha=alpha,
        beta=beta,
        evaporacao=evaporacao,
        q=q
    )

    return mostrar_resultado(
        "ACO",
        ids,
        coordenadas,
        info,
        custo_base,
        custo_otimo,
        melhor_rota,
        melhor_custo,
        historico,
        tempo
    )


# ============================================================
# BUSCA TABU
# ============================================================

def executar_tabu(
        ids,
        distancias,
        coordenadas,
        info,
        custo_base,
        custo_otimo
):

    print()
    print("=" * 65)
    print("CONFIGURAÇÃO DA BUSCA TABU")
    print("=" * 65)

    numero_iteracoes = int(
        input(
            "Número de iterações: "
        )
    )

    tamanho_lista_tabu = 20
    numero_vizinhos = 50

    print()
    print("=" * 65)
    print("EXECUTANDO BUSCA TABU")
    print("=" * 65)

    print(
        f"\nNúmero de iterações : "
        f"{numero_iteracoes}"
    )

    print(
        f"Tamanho lista tabu  : "
        f"{tamanho_lista_tabu}"
    )

    print(
        f"Vizinhos por passo  : "
        f"{numero_vizinhos}"
    )

    print()

    (
        melhor_rota,
        melhor_custo,
        historico,
        tempo
    ) = busca_tabu(
        distancias,
        numero_iteracoes=numero_iteracoes,
        tamanho_lista_tabu=tamanho_lista_tabu,
        numero_vizinhos=numero_vizinhos
    )

    return mostrar_resultado(
        "Busca Tabu",
        ids,
        coordenadas,
        info,
        custo_base,
        custo_otimo,
        melhor_rota,
        melhor_custo,
        historico,
        tempo
    )


# ============================================================
# SIMULATED ANNEALING
# ============================================================

def executar_sa(
        ids,
        distancias,
        coordenadas,
        info,
        custo_base,
        custo_otimo
):

    print()
    print("=" * 65)
    print(
        "CONFIGURAÇÃO DO "
        "SIMULATED ANNEALING"
    )
    print("=" * 65)

    numero_iteracoes = int(
        input(
            "Número de iterações: "
        )
    )

    temperatura_inicial = 1000.0
    taxa_resfriamento = 0.995

    print()
    print("=" * 65)
    print(
        "EXECUTANDO "
        "SIMULATED ANNEALING"
    )
    print("=" * 65)

    print(
        f"\nNúmero de iterações  : "
        f"{numero_iteracoes}"
    )

    print(
        f"Temperatura inicial  : "
        f"{temperatura_inicial}"
    )

    print(
        f"Taxa de resfriamento : "
        f"{taxa_resfriamento}"
    )

    print()

    (
        melhor_rota,
        melhor_custo,
        historico,
        tempo
    ) = simulated_annealing(
        distancias,
        numero_iteracoes=numero_iteracoes,
        temperatura_inicial=temperatura_inicial,
        taxa_resfriamento=taxa_resfriamento
    )

    return mostrar_resultado(
        "Simulated Annealing",
        ids,
        coordenadas,
        info,
        custo_base,
        custo_otimo,
        melhor_rota,
        melhor_custo,
        historico,
        tempo
    )


# ============================================================
# GRÁFICO DE COMPARAÇÃO
# ============================================================

def plotar_comparacao(
        resultados,
        nome_instancia
):

    plt.figure(
        figsize=(10, 6)
    )

    for resultado in resultados:

        historico = resultado[
            "historico"
        ]

        plt.plot(
            range(
                1,
                len(historico) + 1
            ),
            historico,
            label=resultado[
                "algoritmo"
            ]
        )

    plt.title(
        f"Comparação de convergência\n"
        f"{nome_instancia}"
    )

    plt.xlabel(
        "Iteração"
    )

    plt.ylabel(
        "Melhor custo encontrado"
    )

    plt.legend()

    plt.grid()

    plt.tight_layout()


# ============================================================
# MAIN
# ============================================================

def main():

    random.seed(42)
    np.random.seed(42)

    print("=" * 65)
    print(
        "TSP - COMPARAÇÃO DE "
        "META-HEURÍSTICAS"
    )
    print("=" * 65)

    nome_arquivo, caminho = obter_arquivo()

    print(
        f"\nArquivo selecionado: "
        f"{nome_arquivo}"
    )

    (
        ids,
        distancias,
        coordenadas,
        info
    ) = ler_tsplib(
        caminho
    )

    # ========================================================
    # BASELINE
    # ========================================================

    _, custo_base = rota_aleatoria(
        len(ids),
        distancias
    )

    print()
    print("=" * 65)
    print("BASELINE")
    print("=" * 65)

    print(
        f"Custo da rota aleatória: "
        f"{custo_base:.0f}"
    )

    # ========================================================
    # SOLUÇÃO ÓTIMA
    # ========================================================

    (
        rota_otima,
        custo_otimo,
        caminho_opt
    ) = obter_solucao_otima(
        caminho,
        ids,
        distancias
    )

    # ========================================================
    # MENU
    # ========================================================

    print()
    print(
        "Escolha o algoritmo:"
    )

    print(
        "1 - ACO"
    )

    print(
        "2 - Busca Tabu"
    )

    print(
        "3 - Simulated Annealing"
    )

    print(
        "4 - Executar todos"
    )

    opcao = input(
        "\nOpção: "
    ).strip()

    if opcao not in (
        "1",
        "2",
        "3",
        "4"
    ):

        print(
            "\nOpção inválida."
        )

        return

    resultados = []

    # ========================================================
    # ACO
    # ========================================================

    if opcao in (
        "1",
        "4"
    ):

        random.seed(42)
        np.random.seed(42)

        resultado_aco = executar_aco(
            ids,
            distancias,
            coordenadas,
            info,
            custo_base,
            custo_otimo
        )

        resultados.append(
            resultado_aco
        )

    # ========================================================
    # BUSCA TABU
    # ========================================================

    if opcao in (
        "2",
        "4"
    ):

        random.seed(42)
        np.random.seed(42)

        resultado_tabu = executar_tabu(
            ids,
            distancias,
            coordenadas,
            info,
            custo_base,
            custo_otimo
        )

        resultados.append(
            resultado_tabu
        )

    # ========================================================
    # SIMULATED ANNEALING
    # ========================================================

    if opcao in (
        "3",
        "4"
    ):

        random.seed(42)
        np.random.seed(42)

        resultado_sa = executar_sa(
            ids,
            distancias,
            coordenadas,
            info,
            custo_base,
            custo_otimo
        )

        resultados.append(
            resultado_sa
        )

    # ========================================================
    # TABELA FINAL
    # ========================================================

    if len(resultados) > 1:

        print()
        print("=" * 90)
        print("COMPARAÇÃO FINAL")
        print("=" * 90)

        if custo_otimo is not None:

            print(
                f"{'Algoritmo':<22}"
                f"{'Custo':>12}"
                f"{'Ótimo':>12}"
                f"{'Gap (%)':>12}"
                f"{'Melhoria':>14}"
                f"{'Tempo (s)':>14}"
            )

            for resultado in resultados:

                print(
                    f"{resultado['algoritmo']:<22}"
                    f"{resultado['custo']:>12.0f}"
                    f"{custo_otimo:>12.0f}"
                    f"{resultado['gap']:>11.2f}%"
                    f"{resultado['melhoria']:>13.2f}%"
                    f"{resultado['tempo']:>14.4f}"
                )

        else:

            print(
                f"{'Algoritmo':<22}"
                f"{'Custo':>15}"
                f"{'Melhoria':>15}"
                f"{'Tempo (s)':>15}"
            )

            for resultado in resultados:

                print(
                    f"{resultado['algoritmo']:<22}"
                    f"{resultado['custo']:>15.0f}"
                    f"{resultado['melhoria']:>14.2f}%"
                    f"{resultado['tempo']:>15.4f}"
                )

        nome_instancia = info.get(
            "NAME",
            "TSP"
        )

        plotar_comparacao(
            resultados,
            nome_instancia
        )

    plt.show()


if __name__ == "__main__":
    main()