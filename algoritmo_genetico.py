import json
import os
import random
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from individuo import Individuo

class AlgoritmoGenetico:
    def __init__(self, tamanho_populacao, visual=False):
        self.tamanho_populacao = tamanho_populacao
        self.populacao = []
        self.geracao = 0
        self.melhor_solucao = None
        self.lista_solucoes = []
        self.visual = visual

        try:
            env = gym_super_mario_bros.make(
                "SuperMarioBros-1-1-v0",
                render_mode="human" if visual else None
            )
        except TypeError:
            env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")

        self.env = JoypadSpace(env, SIMPLE_MOVEMENT)
        self.n_acoes = len(SIMPLE_MOVEMENT)

        self.recorde_absoluto = self._carregar_recorde()

    def _carregar_recorde(self):
        """Carrega o melhor indivíduo salvo em 'melhor.json', se existir."""
        if not os.path.exists("melhor.json"):
            return None

        try:
            with open("melhor.json", "r", encoding="utf-8") as f:
                data = json.load(f)

            cromossomo = data["cromossomo"]
            fitness = data["fitness"]
            geracao = data.get("geracao", 0)

            print(f" Recorde anterior carregado: Fitness {fitness:.2f} (Geração {geracao})")

            ind = Individuo(
                tamanho_cromossomo=len(cromossomo),
                n_acoes=self.n_acoes,
                geracao=geracao,
                cromossomo=cromossomo
            )
            ind.fitness = fitness
            ind.x_final = data.get("x_final", 0)
            ind.flag_get = data.get("flag_get", False)
            return ind

        except Exception as e:
            print(f" Erro ao carregar recorde: {e}. Iniciando sem recorde absoluto.")
            return None

    def inicializa_populacao(self, tamanho_cromossomo):
        self.populacao = [
            Individuo(tamanho_cromossomo, self.n_acoes)
            for _ in range(self.tamanho_populacao)
        ]

    def _salvar_melhor(self):

        if self.melhor_solucao is None:
            return

        if self.recorde_absoluto is not None and self.melhor_solucao.fitness <= self.recorde_absoluto.fitness:
            return

        data = {
            "geracao": self.melhor_solucao.geracao,
            "fitness": self.melhor_solucao.fitness,
            "x_final": self.melhor_solucao.x_final,
            "flag_get": self.melhor_solucao.flag_get,
            "cromossomo": self.melhor_solucao.cromossomo
        }
        with open("melhor.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        print(f" NOVO RECORDE ABSOLUTO! Fitness: {self.melhor_solucao.fitness:.2f} (salvo em 'melhor.json')")
        self.recorde_absoluto = self.melhor_solucao

    def _reset_env(self):
        resultado = self.env.reset()
        if isinstance(resultado, tuple):
            obs, info = resultado
            return obs, info
        return resultado, {}

    def _step_env(self, acao):
        resultado = self.env.step(int(acao))
        if isinstance(resultado, tuple) and len(resultado) == 5:
            obs, reward, terminated, truncated, info = resultado
            return obs, reward, terminated, truncated, info
        else:
            obs, reward, done, info = resultado
            return obs, reward, done, False, info

    def avaliar(self, individuo, max_passos=2000, frame_skip=6):
        self._reset_env()
        melhor_x = 0
        individuo.flag_get = False

        for acao in individuo.cromossomo[:max_passos]:
            for _ in range(frame_skip):
                obs, reward, terminated, truncated, info = self._step_env(acao)

                if self.visual:
                    try:
                        self.env.render()
                    except Exception:
                        pass

                x = int(info.get("x_pos", 0))
                if x > melhor_x:
                    melhor_x = x

                if info.get("flag_get", False):
                    individuo.flag_get = True
                    break

                if terminated or truncated:
                    break

            if individuo.flag_get or terminated or truncated:
                break

        fitness = melhor_x
        if individuo.flag_get:
            fitness += 1000

        individuo.fitness = float(fitness)
        individuo.x_final = int(melhor_x)

    def ordenar(self):
        self.populacao.sort(key=lambda ind: ind.fitness, reverse=True)

    def soma_avaliacoes(self):
        return sum(ind.fitness for ind in self.populacao)

    def selecionar(self):
        soma = self.soma_avaliacoes()
        if soma <= 0:
            return random.randrange(len(self.populacao))
        valor_sorteado = random.random() * soma
        acumulado = 0.0
        for i, ind in enumerate(self.populacao):
            acumulado += ind.fitness
            if acumulado >= valor_sorteado:
                return i
        return len(self.populacao) - 1

    def resolver(self, taxa_mutacao, geracoes, tamanho_cromossomo, max_passos=200, frame_skip=6):
        self.geracao = 0
        self.inicializa_populacao(tamanho_cromossomo)

        for ind in self.populacao:
            self.avaliar(ind, max_passos=max_passos, frame_skip=frame_skip)

        self.ordenar()
        self.melhor_solucao = self.populacao[0]
        self.lista_solucoes.append(self.melhor_solucao.fitness)
        self._salvar_melhor()

        print(f"G:{self.geracao} | Fitness:{self.populacao[0].fitness:.2f} | X:{self.populacao[0].x_final}")

        for _ in range(geracoes):
            nova_populacao = []

            while len(nova_populacao) < self.tamanho_populacao:
                pai1_idx = self.selecionar()
                pai2_idx = self.selecionar()
                pai1 = self.populacao[pai1_idx]
                pai2 = self.populacao[pai2_idx]

                filhos = pai1.crossover(pai2)
                nova_populacao.append(filhos[0].mutacao(taxa_mutacao))
                if len(nova_populacao) < self.tamanho_populacao:
                    nova_populacao.append(filhos[1].mutacao(taxa_mutacao))

            self.populacao = nova_populacao

            for ind in self.populacao:
                self.avaliar(ind, max_passos=max_passos, frame_skip=frame_skip)

            self.ordenar()
            self.geracao += 1

            melhor_da_geracao = self.populacao[0]
            self.lista_solucoes.append(melhor_da_geracao.fitness)

            if melhor_da_geracao.fitness > self.melhor_solucao.fitness:
                self.melhor_solucao = melhor_da_geracao
                self._salvar_melhor()

            print(f"G:{self.geracao} | Fitness:{melhor_da_geracao.fitness:.2f} | X:{melhor_da_geracao.x_final}")

        print("\n=== TREINAMENTO CONCLUÍDO ===")
        print(f"Melhor deste treino -> G:{self.melhor_solucao.geracao} "
              f"Fitness:{self.melhor_solucao.fitness:.2f} "
              f"X:{self.melhor_solucao.x_final}")
        if self.recorde_absoluto:
            print(f"Recorde absoluto -> Fitness: {self.recorde_absoluto.fitness:.2f}")
        return self.melhor_solucao

    def fechar(self):
        try:
            self.env.close()
        except Exception:
            pass