import random
from deap import base, creator, tools, algorithms
import numpy 

###############################
from UfoPri_Datamodule_Pems08 import UfoPriDataModule
from UfoPri_LightningModule_Pems08 import UfoPriLightningModule
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping   
import torch.nn.functional as F
import torch

device_num = 2
parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="traffic.yaml")
parser.add_argument('--device', default=f'cuda:{device_num}', help='Device for Attack')
parser.add_argument(
    "--targetstrategy", type=str, default="block", choices=["hybrid", "random", "historical"]
)
parser.add_argument("--nsample", type=int, default=100)


args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = args.targetstrategy
config["diffusion"]["adj_file"] = 'pems-08'
config["seed"] = 42



checkpoint_path = "/home/duanlei/data/AccPriSTI/UfoPriSave/UfoPri-X0-skip50-KLfactor3-epoch=03-valid_loss=0.32.ckpt"
ufopri = UfoPriLightningModule(config,device=args.device,target_dim=170,seq_len=24)
ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/PEMS08_block_20241110_202703/model.pth"))
dm = UfoPriDataModule()
trainer = pl.Trainer(
    #accelerator="auto",
    devices = [device_num],
)



# 定义问题的参数
NUM_POINTS = 47  # 可选点的数量，不包括必选的点49和0
TOTAL_SELECTED = 3 # 除了点49外，还需要选择n个点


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
    individual = [0] * NUM_POINTS
    chosen_indices = random.sample(range(1,NUM_POINTS), TOTAL_SELECTED)
    for index in chosen_indices:
        individual[index] = 1
    return creator.Individual(individual)

# 评估函数
def evaluate(individual):
    seed_everything(0)
    ufopri.list1 = individual2list(individual)
    print(ufopri.list1)
    trainer.test(model=ufopri,dataloaders=dm.val_dataloader())
    #trainer.test(model=ufopri,dataloaders=dm.val_dataloader())
    MAE = ufopri.MAE
    return (MAE,)

# 繁殖相关的操作：交叉和变异
def crossover(ind1, ind2):
    tools.cxUniform(ind1, ind2, 0.5)
    fix_individual(ind1)
    fix_individual(ind2)
    return ind1, ind2


def mutate(individual):
    index_to_flip = random.randrange(NUM_POINTS)
    individual[index_to_flip] = 1 - individual[index_to_flip]
    fix_individual(individual)
    return individual,  

def fix_individual(individual):
    selected_indices = [idx for idx, value in enumerate(individual) if value == 1]
    while len(selected_indices) > TOTAL_SELECTED:
        individual[random.choice(selected_indices)] = 0
        selected_indices = [idx for idx, value in enumerate(individual) if value == 1]
    while len(selected_indices) < TOTAL_SELECTED:
        idx = random.randint(0, NUM_POINTS - 1)
        if individual[idx] == 0:
            individual[idx] = 1
            selected_indices.append(idx)

# 工具箱设置
toolbox = base.Toolbox()
toolbox.register("individual", create_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", evaluate)
toolbox.register("mate", crossover)
toolbox.register("mutate", mutate)
toolbox.register("select", tools.selTournament, tournsize=3)

def main():
    # 初始化种群
    pop = toolbox.population(n=50)
    # 存储5个最优个体
    hof = tools.HallOfFame(5)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", numpy.mean)
    stats.register("min", numpy.min)
    stats.register("max", numpy.max)

    # 打开日志文件并写入头部
    with open("logbook_plain_pems08.txt", "w") as log_file:
        log_file.write("Generation\tEvaluations\tAvg Fitness\tMin Fitness\tMax Fitness\n")

    # 执行遗传算法，运行10代
    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.2, ngen=10, 
                                   stats=stats, halloffame=hof, verbose=True)

    # 保存每一代的日志信息
    with open("logbook_plain_pems08.txt", "a") as log_file:  # 以追加模式写入
        for entry in log:
            log_file.write(f"{entry['gen']}\t{entry['nevals']}\t{entry['avg']:.6f}\t{entry['min']:.6f}\t{entry['max']:.6f}\n")

    return pop, log, hof


if __name__ == "__main__":
    # 运行主函数
    pop, log, hof = main()

    # 打印并保存全局最优5个个体
    print("Best individuals are:")
    with open("best_overall_5_individuals_plain_pems08.txt", "w") as f:
        for individual in hof:
            individual_list = individual2list(individual)
            fitness = individual.fitness.values[0]
            print(f"  Individual: {individual_list} with fitness: {fitness}")
            f.write(f"Individual: {individual_list} with fitness: {fitness:.6f}\n")
 


