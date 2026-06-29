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
mid_num = 1
final_num = TOTAL_SELECTED - mid_num
pivot_interval = 3


# 创建适应度类和个体类
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # 最小化问题
#creator.create("Individual", list, fitness=creator.FitnessMin)
# 修改个体定义，添加额外的二进制属性
creator.create("Individual", list, fitness=creator.FitnessMin, extra_binary=[0] * (TOTAL_SELECTED + 1))

def individual2list(individual):
    final_list = [49]
    for i in range(len(individual)):
        if individual[i]==1:
            final_list.append(48-i)
    return final_list
# 定义个体如何生成
# 创建个体
def create_individual():
    # 原始二进制编码
    individual = [0] * (NUM_POINTS + 1)
    chosen_indices_mid = random.sample(range(6, 21, pivot_interval), mid_num)
    chosen_indices_final = random.sample(range(21, NUM_POINTS + 1, pivot_interval), final_num)

    for index in chosen_indices_mid:
        individual[index] = 1
    for index in chosen_indices_final:
        individual[index] = 1

    # 创建个体对象
    ind = creator.Individual(individual)

    # 生成额外的二进制列表
    ind.extra_binary = [random.randint(0, 1) for _ in range(TOTAL_SELECTED + 1)]
    return ind



# 评估函数
def evaluate(individual):
    seed_everything(35)
    ufopri.list1 = individual2list(individual)
    ufopri.randomness_list = individual.extra_binary
    print(ufopri.list1)
    print(ufopri.randomness_list)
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
    # 合并中间段和末尾段的合法候选点
    candidate_indices_mid = list(range(6, 21, pivot_interval))
    candidate_indices_final = list(range(21, NUM_POINTS + 1, pivot_interval))
    candidate_indices = candidate_indices_mid + candidate_indices_final  # 合并两个段的候选点

    # 随机从合并后的候选点中选择一个点进行翻转
    index_to_flip = random.choice(candidate_indices)
    individual[index_to_flip] = 1 - individual[index_to_flip]  # 翻转选中的点

    # 调用 fix_individual 修复合法性
    fix_individual(individual)
    return individual,  # 返回元组



def fix_individual(individual):
    # 定义合法候选点范围
    candidate_indices_mid = list(range(6, 21, pivot_interval))
    candidate_indices_final = list(range(21, NUM_POINTS + 1, pivot_interval))
    
    # 获取当前选中的中间段和末尾段点
    selected_indices_mid = [idx for idx, value in enumerate(individual) if value == 1 and idx in candidate_indices_mid]
    selected_indices_final = [idx for idx, value in enumerate(individual) if value == 1 and idx in candidate_indices_final]

    # 修复中间段点数限制
    while len(selected_indices_mid) > mid_num:  # 如果中间段点数超过限制
        to_remove = random.choice(selected_indices_mid)
        individual[to_remove] = 0
        selected_indices_mid.remove(to_remove)
    
    while len(selected_indices_mid) < mid_num:  # 如果中间段点数少于限制
        to_add = random.choice(candidate_indices_mid)
        if to_add not in selected_indices_mid:  # 确保点未被选中
            individual[to_add] = 1
            selected_indices_mid.append(to_add)

    # 修复末尾段点数限制
    while len(selected_indices_final) > final_num:  # 如果末尾段点数超过限制
        to_remove = random.choice(selected_indices_final)
        individual[to_remove] = 0
        selected_indices_final.remove(to_remove)

    while len(selected_indices_final) < final_num:  # 如果末尾段点数少于限制
        to_add = random.choice(candidate_indices_final)
        if to_add not in selected_indices_final:  # 确保点未被选中
            individual[to_add] = 1
            selected_indices_final.append(to_add)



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
    with open("logbook_pems08.txt", "w") as log_file:
        log_file.write("Generation\tEvaluations\tAvg Fitness\tMin Fitness\tMax Fitness\n")

    # 执行遗传算法，运行10代
    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=10, 
                                   stats=stats, halloffame=hof, verbose=True)

    # 保存每一代的日志信息
    with open("logbook_pems08.txt", "a") as log_file:  # 以追加模式写入
        for entry in log:
            log_file.write(f"{entry['gen']}\t{entry['nevals']}\t{entry['avg']:.6f}\t{entry['min']:.6f}\t{entry['max']:.6f}\n")

    return pop, log, hof


if __name__ == "__main__":
    # 运行主函数
    pop, log, hof = main()

    # 打印并保存全局最优5个个体
    print("Best individuals are:")
    with open("best_overall_5_individuals_pems08.txt", "w") as f:
        for individual in hof:
            individual_list = individual2list(individual)
            fitness = individual.fitness.values[0]
            print(f"  Individual: {individual_list} with fitness: {fitness}")
            f.write(f"Individual: {individual_list} with fitness: {fitness:.6f}\n")

    





