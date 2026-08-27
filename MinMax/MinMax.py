import time

# ---------------------------------------------------------
# CONTADOR DE NÓS
# ---------------------------------------------------------
# Cada vez que o algoritmo MinMax analisa um novo estado
# possível do tabuleiro, incrementamos este contador.
# Isso permite medir quantos estados foram visitados
# para decidir uma jogada.
nos_analisados = 0


def mostrar_tabuleiro(tabuleiro):
    """
    Mostra o estado atual do tabuleiro.

    Exemplo:
     X | O | X
    ---+---+---
     O | X |
    ---+---+---
       |   | O
    """

    print()
    print(f" {tabuleiro[0]} | {tabuleiro[1]} | {tabuleiro[2]}")
    print("---+---+---")
    print(f" {tabuleiro[3]} | {tabuleiro[4]} | {tabuleiro[5]}")
    print("---+---+---")
    print(f" {tabuleiro[6]} | {tabuleiro[7]} | {tabuleiro[8]}")
    print()


def mostrar_posicoes():
    """
    Mostra a numeração das casas do tabuleiro.

    Essa numeração é usada pelo usuário para escolher
    onde deseja jogar.
    """

    print("Posições do tabuleiro:")
    print()
    print(" 1 | 2 | 3")
    print("---+---+---")
    print(" 4 | 5 | 6")
    print("---+---+---")
    print(" 7 | 8 | 9")
    print()


def verificar_vencedor(tabuleiro):
    """
    Verifica se existe algum vencedor.

    Retorna:
        "X" -> se o computador venceu
        "O" -> se o usuário venceu
        None -> se ainda não existe vencedor
    """

    # Todas as combinações possíveis de vitória:
    # 3 linhas, 3 colunas e 2 diagonais.
    combinacoes = [

        # Linhas
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),

        # Colunas
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),

        # Diagonais
        (0, 4, 8),
        (2, 4, 6)
    ]

    # Percorre cada combinação de três posições.
    for a, b, c in combinacoes:

        # Para existir vitória:
        # 1. a posição não pode estar vazia;
        # 2. as três posições precisam ter o mesmo símbolo.
        if (
            tabuleiro[a] != " "
            and tabuleiro[a] == tabuleiro[b]
            and tabuleiro[b] == tabuleiro[c]
        ):
            return tabuleiro[a]

    # Se nenhuma combinação vencedora foi encontrada,
    # não existe vencedor ainda.
    return None


def tabuleiro_cheio(tabuleiro):
    """
    Verifica se não existem mais casas vazias.

    Retorna True se o tabuleiro estiver cheio.
    """

    return " " not in tabuleiro


def minimax(tabuleiro, maximizando):
    """
    Implementa o algoritmo MinMax.

    O computador joga com X e representa MAX.
    O usuário joga com O e representa MIN.

    MAX tenta obter o maior valor possível.
    MIN tenta obter o menor valor possível.

    Valores usados:
        +1 -> vitória de X
         0 -> empate
        -1 -> vitória de O
    """

    global nos_analisados

    # Cada chamada da função representa um estado
    # do jogo analisado pelo MinMax.
    nos_analisados += 1

    # Primeiro verificamos se o estado atual
    # já é um estado terminal.
    vencedor = verificar_vencedor(tabuleiro)

    # ---------------------------------------------------------
    # ESTADOS TERMINAIS
    # ---------------------------------------------------------

    # Se X venceu, o resultado é positivo para MAX.
    if vencedor == "X":
        return 1

    # Se O venceu, o resultado é negativo para MAX.
    if vencedor == "O":
        return -1

    # Se ninguém venceu e o tabuleiro está cheio,
    # o resultado é empate.
    if tabuleiro_cheio(tabuleiro):
        return 0

    # ---------------------------------------------------------
    # TURNO DO JOGADOR MAX - COMPUTADOR
    # ---------------------------------------------------------
    if maximizando:

        # Começamos com o menor valor possível.
        melhor_valor = -float("inf")

        # Testa todas as casas do tabuleiro.
        for i in range(9):

            # Só podemos jogar em uma casa vazia.
            if tabuleiro[i] == " ":

                # Simula uma jogada do computador.
                tabuleiro[i] = "X"

                # Depois da jogada de X,
                # será a vez do jogador MIN (O).
                valor = minimax(tabuleiro, False)

                # Desfazemos a jogada simulada.
                # Isso é necessário para testar outra possibilidade.
                tabuleiro[i] = " "

                # MAX escolhe sempre o maior valor.
                melhor_valor = max(melhor_valor, valor)

        return melhor_valor

    # ---------------------------------------------------------
    # TURNO DO JOGADOR MIN - USUÁRIO
    # ---------------------------------------------------------
    else:

        # Começamos com o maior valor possível.
        melhor_valor = float("inf")

        for i in range(9):

            if tabuleiro[i] == " ":

                # Simula uma jogada do usuário.
                tabuleiro[i] = "O"

                # Depois da jogada de O,
                # volta a ser a vez de MAX.
                valor = minimax(tabuleiro, True)

                # Desfaz a jogada simulada.
                tabuleiro[i] = " "

                # MIN escolhe sempre o menor valor.
                melhor_valor = min(melhor_valor, valor)

        return melhor_valor


def melhor_jogada(tabuleiro):
    """
    Analisa todas as jogadas possíveis do computador
    e escolhe aquela com maior valor MinMax.

    Também mede:
        - número de estados analisados;
        - tempo necessário para tomar a decisão.
    """

    global nos_analisados

    # Como o computador é MAX,
    # começamos com o pior valor possível.
    melhor_valor = -float("inf")

    # Guarda a posição da melhor jogada encontrada.
    melhor_posicao = None

    # Reinicia o contador para medir apenas
    # a decisão atual do computador.
    nos_analisados = 0

    # Marca o instante inicial da busca.
    inicio = time.perf_counter()

    print("Avaliação MinMax:")

    # Testa todas as nove posições do tabuleiro.
    for i in range(9):

        # Só testa casas que estão vazias.
        if tabuleiro[i] == " ":

            # Simula X naquela posição.
            tabuleiro[i] = "X"

            # Depois da jogada do computador,
            # é a vez do usuário.
            valor = minimax(tabuleiro, False)

            # Desfaz a jogada simulada.
            tabuleiro[i] = " "

            # Mostra o valor MinMax associado
            # àquela jogada.
            print(f"Casa {i + 1}: valor = {valor}")

            # Se esta jogada for melhor que a melhor
            # encontrada até agora, atualizamos.
            if valor > melhor_valor:
                melhor_valor = valor
                melhor_posicao = i

    # Marca o final da busca.
    fim = time.perf_counter()

    # Calcula o tempo total necessário.
    tempo = fim - inicio

    print()
    print(f"Melhor jogada: casa {melhor_posicao + 1}")
    print(f"Valor MinMax: {melhor_valor}")
    print(f"Nós analisados: {nos_analisados}")
    print(f"Tempo de decisão: {tempo:.6f} segundos")
    print()

    # Retorna apenas a posição que o computador
    # deve efetivamente jogar.
    return melhor_posicao


def jogada_usuario(tabuleiro):
    """
    Solicita uma jogada ao usuário.

    A função só retorna quando a entrada for válida:
        - número entre 1 e 9;
        - posição ainda vazia.
    """

    while True:

        try:

            # Usuário digita uma casa entre 1 e 9.
            posicao = int(input("Escolha uma casa (1-9): "))

            # Verifica se o número está no intervalo permitido.
            if posicao < 1 or posicao > 9:
                print("Digite um número entre 1 e 9.")
                continue

            # As listas em Python começam no índice 0.
            # Portanto:
            # casa 1 -> índice 0
            # casa 2 -> índice 1
            # ...
            # casa 9 -> índice 8
            indice = posicao - 1

            # Verifica se a casa já está ocupada.
            if tabuleiro[indice] != " ":
                print("Essa casa já está ocupada.")
                continue

            # Jogada válida.
            return indice

        except ValueError:

            # Caso o usuário digite algo que não seja número inteiro.
            print("Digite apenas números inteiros.")


def verificar_fim(tabuleiro):
    """
    Verifica se a partida terminou.

    A partida termina quando:
        - X vence;
        - O vence;
        - ocorre empate.
    """

    vencedor = verificar_vencedor(tabuleiro)

    # Vitória do computador.
    if vencedor == "X":

        mostrar_tabuleiro(tabuleiro)

        print("Computador venceu!")

        return True

    # Vitória do usuário.
    if vencedor == "O":

        mostrar_tabuleiro(tabuleiro)

        print("Você venceu!")

        return True

    # Empate.
    if tabuleiro_cheio(tabuleiro):

        mostrar_tabuleiro(tabuleiro)

        print("Empate!")

        return True

    # Se nenhuma condição foi satisfeita,
    # o jogo continua.
    return False


def jogar():
    """
    Função principal que controla toda a partida.
    """

    # Inicialmente todas as nove casas estão vazias.
    tabuleiro = [" "] * 9

    print("=" * 40)
    print("JOGO DA VELHA COM MINMAX")
    print("=" * 40)

    print()
    print("Você joga com O.")
    print("O computador joga com X.")
    print()

    # Mostra ao usuário como as posições estão numeradas.
    mostrar_posicoes()

    # O jogo continua até existir vitória ou empate.
    while True:

        # =====================================================
        # TURNO DO USUÁRIO
        # =====================================================

        mostrar_tabuleiro(tabuleiro)

        # Solicita uma posição válida.
        posicao = jogada_usuario(tabuleiro)

        # Coloca O na posição escolhida.
        tabuleiro[posicao] = "O"

        # Verifica se a partida terminou após a jogada do usuário.
        if verificar_fim(tabuleiro):
            break

        # =====================================================
        # TURNO DO COMPUTADOR
        # =====================================================

        print()
        print("Computador está analisando as possibilidades...")
        print()

        # MinMax calcula a melhor posição para X.
        posicao_computador = melhor_jogada(tabuleiro)

        # Executa a jogada escolhida.
        tabuleiro[posicao_computador] = "X"

        print(f"Computador escolheu a casa {posicao_computador + 1}.")

        # Verifica se a partida terminou após a jogada do computador.
        if verificar_fim(tabuleiro):
            break


# ---------------------------------------------------------
# INÍCIO DO PROGRAMA
# ---------------------------------------------------------
# Esta condição garante que a função jogar() seja executada
# somente quando este arquivo for executado diretamente.
if __name__ == "__main__":
    jogar()