import json
import time
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

def assistir_melhor(arquivo="melhor.json"):
    try:
        with open(arquivo, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f" Arquivo '{arquivo}' não encontrado. Execute o treinamento primeiro.")
        return

    cromossomo = data["cromossomo"]
    fitness = data["fitness"]
    geracao = data["geracao"]
    x_final = data["x_final"]
    flag_get = data.get("flag_get", False)

    print(f"   Melhor indivíduo salvo:")
    print(f"   Geração: {geracao}")
    print(f"   Fitness: {fitness:.2f}")
    print(f"   X final: {x_final}")
    print(f"   Completou a fase: {'Sim' if flag_get else 'Não'}")
    print("  Executando...")


    try:
        env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0", render_mode="human")
    except TypeError:
        env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")

    env = JoypadSpace(env, SIMPLE_MOVEMENT)

    resultado_reset = env.reset()
    if isinstance(resultado_reset, tuple):
        obs, info = resultado_reset
    else:
        obs = resultado_reset
        info = {}

    done = False
    frame_skip = 6
    max_passos = len(cromossomo)

    for acao in cromossomo[:max_passos]:
        if done:
            break
        for _ in range(frame_skip):
            resultado_step = env.step(int(acao))
            if isinstance(resultado_step, tuple) and len(resultado_step) == 5:
                obs, reward, terminated, truncated, info = resultado_step
            else:
                obs, reward, done_flag, info = resultado_step
                terminated = done_flag
                truncated = False

            env.render()
            time.sleep(0.01)

            if terminated or truncated:
                done = True
                break

    print(f" Execução finalizada. X final: {info.get('x_pos', 0)}")
    env.close()

if __name__ == "__main__":
    assistir_melhor()