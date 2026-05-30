from algoritmo_genetico import AlgoritmoGenetico
import matplotlib.pyplot as plt

# Parâmetros
TAMANHO_POP = 50
TAXA_MUTACAO = 0.01
GERACOES = 100
TAMANHO_CROMOSSOMO = 1000
MAX_PASSOS = 1000
FRAME_SKIP = 6

print(" Iniciando treinamento sem visualização...")
ag = AlgoritmoGenetico(TAMANHO_POP, visual=False)

ag.resolver(
    taxa_mutacao=TAXA_MUTACAO,
    geracoes=GERACOES,
    tamanho_cromossomo=TAMANHO_CROMOSSOMO,
    max_passos=MAX_PASSOS,
    frame_skip=FRAME_SKIP
)

plt.plot(ag.lista_solucoes)
plt.title("Evolução do Melhor Fitness por Geração")
plt.xlabel("Geração")
plt.ylabel("Fitness")
plt.grid(True)
plt.show()

ag.fechar()