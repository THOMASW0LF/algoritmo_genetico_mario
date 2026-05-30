import random

class Individuo:
    def __init__(self, tamanho_cromossomo, n_acoes, geracao=0, cromossomo=None):
        self.tamanho_cromossomo = tamanho_cromossomo
        self.n_acoes = n_acoes
        self.geracao = geracao

        if cromossomo is None:
            self.cromossomo = [random.randrange(self.n_acoes) for _ in range(self.tamanho_cromossomo)]
        else:
            self.cromossomo = [int(g) for g in cromossomo]

        self.fitness = 0.0
        self.x_final = 0
        self.flag_get = False

    def crossover(self, outro):
        if self.tamanho_cromossomo < 2:
            filho1 = Individuo(self.tamanho_cromossomo, self.n_acoes, self.geracao + 1, self.cromossomo[:])
            filho2 = Individuo(self.tamanho_cromossomo, self.n_acoes, self.geracao + 1, outro.cromossomo[:])
            return [filho1, filho2]

        corte = random.randint(1, self.tamanho_cromossomo - 1)

        filho1_crom = self.cromossomo[:corte] + outro.cromossomo[corte:]
        filho2_crom = outro.cromossomo[:corte] + self.cromossomo[corte:]

        filho1 = Individuo(self.tamanho_cromossomo, self.n_acoes, self.geracao + 1, filho1_crom)
        filho2 = Individuo(self.tamanho_cromossomo, self.n_acoes, self.geracao + 1, filho2_crom)

        return [filho1, filho2]

    def mutacao(self, taxa_mutacao):
        for i in range(self.tamanho_cromossomo):
            if random.random() < taxa_mutacao:
                self.cromossomo[i] = random.randrange(self.n_acoes)
        return self