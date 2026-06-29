import random
from deap import base, creator, tools, algorithms
import numpy 

###############################
from UfoPri_Datamodule import UfoPriDataModule
from UfoPri_LightningModule_x0_skip_test import UfoPriLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch

device_num = 2
parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="base.yaml")
parser.add_argument('--device', default=f'cuda:{device_num}', help='Device for Attack')
parser.add_argument(
    "--targetstrategy", type=str, default="hybrid", choices=["hybrid", "random", "historical"]
)
parser.add_argument("--nsample", type=int, default=100)


args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = args.targetstrategy
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = 42



checkpoint_path = "/home/duanlei/data/AccPriSTI/UfoPriSave/UfoPri-X0-skip50-KLfactor3-epoch=03-valid_loss=0.32.ckpt"
ufopri = UfoPriLightningModule.load_from_checkpoint(checkpoint_path,config=config,device=args.device,target_dim=36,seq_len=36)

ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/aqi36/model.pth"))
dm = UfoPriDataModule()
trainer = pl.Trainer(
    #accelerator="auto",
    devices = [device_num],
)


# 定义问题的参数
NUM_POINTS = 97  # 可选点的数量，不包括必选的点99和0
TOTAL_SELECTED = 6  # 除了点99外，还需要选择n个点
mid_num = 3
final_num = TOTAL_SELECTED - mid_num

# 创建适应度类和个体类
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # 最小化问题
creator.create("Individual", list, fitness=creator.FitnessMin)

def individual2list(individual):
    final_list = [99]
    for i in range(len(individual)):
        if individual[i]==1:
            final_list.append(98-i)
    return final_list
# 定义个体如何生成
def create_individual():
    individual = [0] * (NUM_POINTS+1)
    chosen_indices_mid = random.sample(range(13,74), mid_num)
    chosen_indices_final = random.sample(range(74,NUM_POINTS+1),final_num)
    for index in chosen_indices_mid:
        individual[index] = 1
    for index in chosen_indices_final:
        individual[index] = 1
    return creator.Individual(individual)

# 评估函数
def evaluate(individual):
    seed_everything(35)
    ufopri.list1 = individual2list(individual)
    print(ufopri.list1)
    trainer.test(model=ufopri,dataloaders=dm.val_dataloader())
    MAE = ufopri.MAE
    return (MAE,)

# 繁殖相关的操作：交叉和变异
def crossover(ind1, ind2):
    # 保证交叉后仍有3个点被选择
    tools.cxUniform(ind1, ind2, 0.5)
    fix_individual(ind1)
    fix_individual(ind2)
    return ind1, ind2


def mutate(individual):
    index_to_flip = random.randrange(NUM_POINTS)
    individual[index_to_flip] = 1 - individual[index_to_flip]
    fix_individual(individual)
    return individual,  # 注意这里需要返回一个元组

def fix_individual(individual):
    #selected_indices = [idx for idx, value in enumerate(individual) if value == 1]
    selected_indices_mid = [idx for idx, value in enumerate(individual) if value == 1 and 13 <= idx < 74]
    selected_indices_final = [idx for idx, value in enumerate(individual) if value == 1 and 74 <= idx <= NUM_POINTS]
    while len(selected_indices_mid) > mid_num:
        individual[random.choice(selected_indices_mid)] = 0
        selected_indices_mid = [idx for idx, value in enumerate(individual) if value == 1 and 13 <= idx < 74]
    while len(selected_indices_mid) < mid_num:
        idx = random.randint(13,73)
        if individual[idx] == 0:
            individual[idx] = 1
            selected_indices_mid.append(idx)
    while len(selected_indices_final) > final_num:
        individual[random.choice(selected_indices_final)] = 0
        selected_indices_final = [idx for idx, value in enumerate(individual) if value == 1 and 74 <= idx <= NUM_POINTS]
    while len(selected_indices_final) < final_num:
        idx = random.randint(74,97)
        if individual[idx] == 0:
            individual[idx] = 1
            selected_indices_final.append(idx)
    for idx in range(0,12):
        individual[idx]==0

# 工具箱设置
toolbox = base.Toolbox()
toolbox.register("individual", create_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", evaluate)
toolbox.register("mate", crossover)
toolbox.register("mutate", mutate)
toolbox.register("select", tools.selTournament, tournsize=3)

# 运行算法
def main():
    pop = toolbox.population(n=10)
    # 存储5个最优个体
    hof = tools.HallOfFame(5)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", numpy.mean)
    stats.register("min", numpy.min)
    stats.register("max", numpy.max)

    # 打开文件以保存每一代的最优个体信息
    with open("best_5_individuals_per_generation.txt", "w") as f:
        # 写入文件头
        f.write("Generation\tIndividual\tFitness\n")

        # 执行遗传算法
        pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.2, ngen=3, 
                                       stats=stats, halloffame=hof, verbose=True)

        # # 保存每一代的5个最优个体信息
        # for gen, population in enumerate(pop):
        #     best_5_individuals = tools.selBest(population, k=5)  # 选出前5个最优个体
        #     for i, individual in enumerate(best_5_individuals):
        #         best_individual_list = individual2list(individual)
        #         best_fitness = individual.fitness.values[0]
        #         # 写入文件
        #         f.write(f"{gen}\t{i+1}\t{best_individual_list}\t{best_fitness:.6f}\n")

    return pop, log, hof

if __name__ == "__main__":
    pop, log, hof = main()
    # 保存 log 到文本文件
    with open("logbook.txt", "w") as f:
        # 写入文件头
        f.write("Generation\tEvaluations\tAvg Fitness\tMin Fitness\tMax Fitness\n")
        
        # 写入每一代的日志信息
        for entry in log:
            f.write(f"{entry['gen']}\t{entry['nevals']}\t{entry['avg']:.6f}\t{entry['min']:.6f}\t{entry['max']:.6f}\n")

    # 打印最终保存的全局最优5个个体
    print("Best individuals are:")
    with open("best_overall_5_individuals.txt", "w") as f:
        for individual in hof:
            individual_list = individual2list(individual)
            fitness = individual.fitness.values[0]
            print(f"  Individual: {individual_list} with fitness: {fitness}")
            f.write(f"Individual: {individual_list} with fitness: {fitness:.6f}\n")

 





