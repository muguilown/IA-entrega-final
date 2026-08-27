import math
import random
import numpy as np
import matplotlib.pyplot as plt


def ler_tsplib(caminho):
    """Lê instâncias TSPLIB com EUC_2D, GEO ou EXPLICIT."""
    with open(caminho, "r") as arquivo:
        linhas = [linha.strip() for linha in arquivo if linha.strip()]

    info = {}
    for linha in linhas:
        if linha in ("NODE_COORD_SECTION", "EDGE_WEIGHT_SECTION", "DISPLAY_DATA_SECTION", "EOF"):
            break
        if ":" in linha:
            chave, valor = linha.split(":", 1)
            info[chave.strip()] = valor.strip()

    if "DIMENSION" not in info:
        raise ValueError("DIMENSION não encontrada no arquivo.")

    dimensao = int(info["DIMENSION"])
    edge_type = info.get("EDGE_WEIGHT_TYPE", "").upper()
    edge_format = info.get("EDGE_WEIGHT_FORMAT", "").upper()

    print("\n" + "=" * 65)
    print("LEITURA DA INSTÂNCIA TSPLIB")
    print("=" * 65)
    print(f"Nome               : {info.get('NAME', 'desconhecido')}")
    print(f"Número de cidades  : {dimensao}")
    print(f"EDGE_WEIGHT_TYPE   : {edge_type}")
    if edge_format:
        print(f"EDGE_WEIGHT_FORMAT : {edge_format}")

    if edge_type == "EUC_2D":
        ids, coordenadas = ler_coordenadas(linhas, dimensao)
        distancias = matriz_euclidiana(coordenadas)
    elif edge_type == "GEO":
        ids, coordenadas = ler_coordenadas(linhas, dimensao)
        distancias = matriz_geo(coordenadas)
    elif edge_type == "EXPLICIT":
        ids = list(range(1, dimensao + 1))
        distancias = ler_matriz_explicita(linhas, dimensao, edge_format)
        coordenadas = ler_display_data(linhas, dimensao)
    else:
        raise NotImplementedError(
            f"EDGE_WEIGHT_TYPE '{edge_type}' ainda não foi implementado."
        )

    return ids, distancias, coordenadas, info


def ler_coordenadas(linhas, dimensao):
    ids = []
    coordenadas = []
    lendo = False

    for linha in linhas:
        if linha == "NODE_COORD_SECTION":
            lendo = True
            continue
        if lendo:
            if linha == "EOF" or linha.endswith("_SECTION"):
                break
            partes = linha.split()
            if len(partes) >= 3:
                ids.append(int(partes[0]))
                coordenadas.append([float(partes[1]), float(partes[2])])

    if len(coordenadas) != dimensao:
        raise ValueError(
            f"Esperadas {dimensao} cidades, mas foram encontradas {len(coordenadas)}."
        )

    return ids, np.array(coordenadas, dtype=float)


def matriz_euclidiana(coordenadas):
    n = len(coordenadas)
    distancias = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            dx = coordenadas[i][0] - coordenadas[j][0]
            dy = coordenadas[i][1] - coordenadas[j][1]
            distancia = int(math.sqrt(dx ** 2 + dy ** 2) + 0.5)
            distancias[i][j] = distancia
            distancias[j][i] = distancia

    return distancias


def geo_para_radianos(valor):
    graus = int(valor)
    minutos = valor - graus
    return math.pi * (graus + 5.0 * minutos / 3.0) / 180.0


def matriz_geo(coordenadas):
    n = len(coordenadas)
    distancias = np.zeros((n, n), dtype=float)
    raio_terra = 6378.388

    latitudes = [geo_para_radianos(c[0]) for c in coordenadas]
    longitudes = [geo_para_radianos(c[1]) for c in coordenadas]

    for i in range(n):
        for j in range(i + 1, n):
            q1 = math.cos(longitudes[i] - longitudes[j])
            q2 = math.cos(latitudes[i] - latitudes[j])
            q3 = math.cos(latitudes[i] + latitudes[j])
            valor = 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)
            valor = max(-1.0, min(1.0, valor))
            distancia = int(raio_terra * math.acos(valor) + 1.0)
            distancias[i][j] = distancia
            distancias[j][i] = distancia

    return distancias


def validar_quantidade(numeros, esperado, formato):
    if len(numeros) != esperado:
        raise ValueError(
            f"{formato}: esperado {esperado} valores, mas foram encontrados {len(numeros)}."
        )


def ler_matriz_explicita(linhas, dimensao, edge_format):
    inicio = None
    for i, linha in enumerate(linhas):
        if linha == "EDGE_WEIGHT_SECTION":
            inicio = i + 1
            break

    if inicio is None:
        raise ValueError("EDGE_WEIGHT_SECTION não encontrada.")

    numeros = []
    for linha in linhas[inicio:]:
        if linha == "EOF" or linha.endswith("_SECTION"):
            break
        numeros.extend(float(v) for v in linha.split())

    distancias = np.zeros((dimensao, dimensao), dtype=float)
    k = 0

    if edge_format == "FULL_MATRIX":
        esperado = dimensao * dimensao
        validar_quantidade(numeros, esperado, edge_format)
        distancias = np.array(numeros, dtype=float).reshape(dimensao, dimensao)

    elif edge_format == "UPPER_ROW":
        esperado = dimensao * (dimensao - 1) // 2
        validar_quantidade(numeros, esperado, edge_format)
        for i in range(dimensao):
            for j in range(i + 1, dimensao):
                valor = numeros[k]
                k += 1
                distancias[i][j] = valor
                distancias[j][i] = valor

    elif edge_format == "LOWER_ROW":
        esperado = dimensao * (dimensao - 1) // 2
        validar_quantidade(numeros, esperado, edge_format)
        for i in range(dimensao):
            for j in range(i):
                valor = numeros[k]
                k += 1
                distancias[i][j] = valor
                distancias[j][i] = valor

    elif edge_format == "UPPER_DIAG_ROW":
        esperado = dimensao * (dimensao + 1) // 2
        validar_quantidade(numeros, esperado, edge_format)
        for i in range(dimensao):
            for j in range(i, dimensao):
                valor = numeros[k]
                k += 1
                distancias[i][j] = valor
                distancias[j][i] = valor

    elif edge_format == "LOWER_DIAG_ROW":
        esperado = dimensao * (dimensao + 1) // 2
        validar_quantidade(numeros, esperado, edge_format)
        for i in range(dimensao):
            for j in range(i + 1):
                valor = numeros[k]
                k += 1
                distancias[i][j] = valor
                distancias[j][i] = valor
    else:
        raise NotImplementedError(
            f"EDGE_WEIGHT_FORMAT '{edge_format}' ainda não foi implementado."
        )

    print(f"Valores de distância lidos: {len(numeros)}")
    return distancias


def ler_display_data(linhas, dimensao):
    inicio = None
    for i, linha in enumerate(linhas):
        if linha == "DISPLAY_DATA_SECTION":
            inicio = i + 1
            break

    if inicio is None:
        return None

    coordenadas = []
    for linha in linhas[inicio:]:
        if linha == "EOF" or linha.endswith("_SECTION"):
            break
        partes = linha.split()
        if len(partes) >= 3:
            try:
                coordenadas.append([float(partes[1]), float(partes[2])])
            except ValueError:
                continue

    if len(coordenadas) != dimensao:
        return None

    return np.array(coordenadas, dtype=float)


def calcular_custo_rota(rota, distancias):
    custo = 0.0
    for i in range(len(rota) - 1):
        custo += distancias[rota[i]][rota[i + 1]]
    custo += distancias[rota[-1]][rota[0]]
    return custo


def rota_aleatoria(n_cidades, distancias):
    rota = list(range(n_cidades))
    random.shuffle(rota)
    return rota, calcular_custo_rota(rota, distancias)


def plotar_rota(coordenadas, rota, custo, nome_instancia, algoritmo):
    if coordenadas is None:
        print("\nEsta instância não possui coordenadas disponíveis para plotar a rota.")
        return

    rota_completa = rota + [rota[0]]
    pontos = coordenadas[rota_completa]

    plt.figure(figsize=(9, 7))
    plt.plot(pontos[:, 0], pontos[:, 1], marker="o", markersize=3)
    plt.title(f"{algoritmo} - {nome_instancia}\nCusto = {custo:.0f}")
    plt.xlabel("Coordenada X")
    plt.ylabel("Coordenada Y")
    plt.grid()
    plt.tight_layout()
#    plt.show()


def plotar_convergencia(historico, nome_instancia, algoritmo):
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(historico) + 1), historico)
    plt.title(f"Convergência do {algoritmo} - {nome_instancia}")
    plt.xlabel("Iteração")
    plt.ylabel("Melhor custo encontrado")
    plt.grid()
    plt.tight_layout()
#    plt.show()
