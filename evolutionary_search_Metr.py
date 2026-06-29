
import random
from deap import base, creator, tools, algorithms
import numpy 

###############################
from UfoPri_Datamodule_Metrla import UfoPriDataModule
from UfoPri_LightningModule_Metrla import UfoPriLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch


parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="traffic.yaml")
parser.add_argument('--device', default='cuda:0', help='Device for Attack')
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
config["diffusion"]["adj_file"] = 'metr-la'
config["seed"] = 42



ufopri = UfoPriLightningModule(config,device=args.device,target_dim=207,seq_len=24)
ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/metr_la/model.pth"))
dm = UfoPriDataModule()
trainer = pl.Trainer(
    #accelerator="auto",
    devices = [0],
)


# 定义问题的参数
NUM_POINTS = 47  # 可选点的数量，不包括必选的点49和0
TOTAL_SELECTED = 3 # 除了点49外，还需要选择n个点
mid_num = 1
final_num = TOTAL_SELECTED - mid_num

# 创建适应度类和个体类
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # 最小化问题
creator.create("Individual", list, fitness=creator.FitnessMin)

def individual2list(individual):
    final_list = [49]
    for i in range(len(individual)):
        if individual[i]==1:
            final_list.append(48-i)
    return final_list
# 定义个体如何生成
def create_individual():
    individual = [0] * (NUM_POINTS+1)
    chosen_indices_mid = random.sample(range(6,21), mid_num)
    chosen_indices_final = random.sample(range(21,NUM_POINTS+1),final_num)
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
    selected_indices_mid = [idx for idx, value in enumerate(individual) if value == 1 and 6 <= idx < 21]
    selected_indices_final = [idx for idx, value in enumerate(individual) if value == 1 and 21 <= idx <= NUM_POINTS]
    while len(selected_indices_mid) > mid_num:
        individual[random.choice(selected_indices_mid)] = 0
        selected_indices_mid = [idx for idx, value in enumerate(individual) if value == 1 and 6 <= idx < 21]
    while len(selected_indices_mid) < mid_num:
        idx = random.randint(6,21)
        if individual[idx] == 0:
            individual[idx] = 1
            selected_indices_mid.append(idx)
    while len(selected_indices_final) > final_num:
        individual[random.choice(selected_indices_final)] = 0
        selected_indices_final = [idx for idx, value in enumerate(individual) if value == 1 and 21 <= idx <= NUM_POINTS]
    while len(selected_indices_final) < final_num:
        idx = random.randint(21,NUM_POINTS)
        if individual[idx] == 0:
            individual[idx] = 1
            selected_indices_final.append(idx)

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
    pop = toolbox.population(n=50)
    # 修改此处，存储5个最优个体
    hof = tools.HallOfFame(5)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", numpy.mean)
    stats.register("min", numpy.min)
    stats.register("max", numpy.max)

    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.2, ngen=10, 
                                   stats=stats, halloffame=hof, verbose=True)

    # 打印每一代的统计信息
    for gen in log:
        print("Generation:", gen['gen'])
        print("  Avg Fitness:", gen['avg'])
        print("  Min Fitness:", gen['min'])
        print("  Max Fitness:", gen['max'])
        print("---")

    return pop, log, hof

if __name__ == "__main__":
    pop, log, hof = main()
    # 修改此处，打印所有最优个体
    print("Best individuals are:")
    for individual in hof:
        print("  Individual:", individual2list(individual), " with fitness:", individual.fitness)

 





