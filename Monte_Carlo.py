import random
import math
from collections import defaultdict
from typing import List, Optional
import numpy as np
import argparse
import yaml
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from UfoPri_Datamodule import UfoPriDataModule
from UfoPri_LightningModule_x0_skip_test import UfoPriLightningModule
import torch

# 解析命令行参数
parser = argparse.ArgumentParser(description="CSDI with MCTS")
parser.add_argument("--config", type=str, default="base.yaml", help="Path to configuration file")
parser.add_argument('--device', default='cuda:1', help='Device for Attack')
parser.add_argument(
    "--targetstrategy", type=str, default="hybrid", choices=["hybrid", "random", "historical"],
    help="Target strategy for the model"
)
parser.add_argument("--nsample", type=int, default=100, help="Number of samples")
parser.add_argument("--iterations", type=int, default=1000, help="Number of MCTS iterations")
parser.add_argument("--C", type=float, default=1.414, help="Exploration constant for UCT")
args = parser.parse_args()
print(args)

# 加载配置文件
path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = False
config["model"]["target_strategy"] = args.targetstrategy
config["diffusion"]["adj_file"] = 'AQI36'
config["seed"] = 42

# 设置随机种子
seed_everything(35)

# 加载模型和数据模块
checkpoint_path = "/home/duanlei/data/AccPriSTI/UfoPriSave/UfoPri-X0-skip50-KLfactor3-epoch=03-valid_loss=0.32.ckpt"
ufopri = UfoPriLightningModule.load_from_checkpoint(
    checkpoint_path,
    config=config,
    device=args.device,
    target_dim=36,
    seq_len=36
)
ufopri.generator.load_state_dict(torch.load("/home/duanlei/data/AccPriSTI/save/aqi36/model.pth"))
dm = UfoPriDataModule()
trainer = pl.Trainer(
    #accelerator="auto",
    devices=[1],
)

# 定义问题的参数
NUM_POINTS = 97  # 可选点的数量，不包括必选的点99和0
TOTAL_SELECTED = 6  # 除了点99外，还需要选择6个点

# 评估函数
def evaluate(individual: List[int]) -> float:
    seed_everything(0)
    # 构建完整路径：固定起点99，选择的点，固定终点0
    selected_points = [98 - idx for idx, val in enumerate(individual) if val == 1]
    ufopri.list1 = [99] + sorted(selected_points, reverse=True) + [0]
    print("Evaluating path:", ufopri.list1)
    trainer.test(model=ufopri, dataloaders=dm.test_dataloader())
    MAE = ufopri.MAE
    return MAE

# 定义MCTS节点
class MCTSNode:
    def __init__(self, state: List[int], parent: Optional['MCTSNode'] = None):
        self.state = state  # 当前选择的点的列表（0或1）
        self.parent = parent  # 父节点
        self.children = {}  # 动作到子节点的映射
        self.visit_count = 0  # 被访问的次数
        self.total_reward = 0.0  # 累积奖励
        self.untried_actions = self.get_possible_actions()  # 尚未尝试的动作

    def get_possible_actions(self) -> List[int]:
        # 可以选择的点为0到NUM_POINTS-1中未被选择的点
        selected = [idx for idx, val in enumerate(self.state) if val == 1]
        available = [i for i in range(NUM_POINTS) if self.state[i] == 0]
        return available

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    def is_terminal(self) -> bool:
        return sum(self.state) >= TOTAL_SELECTED

    def expand(self) -> 'MCTSNode':
        action = random.choice(self.untried_actions)
        self.untried_actions.remove(action)
        next_state = self.state.copy()
        next_state[action] = 1
        child_node = MCTSNode(next_state, parent=self)
        self.children[action] = child_node
        return child_node

    def best_child(self, C: float) -> 'MCTSNode':
        best_score = -float('inf')
        best_node = None
        for action, child in self.children.items():
            if child.visit_count == 0:
                uct = float('inf')
            else:
                exploitation = child.total_reward / child.visit_count
                exploration = C * math.sqrt(math.log(self.visit_count) / child.visit_count)
                uct = exploitation + exploration
            if uct > best_score:
                best_score = uct
                best_node = child
        return best_node

    def tree_policy(self, C: float) -> 'MCTSNode':
        current_node = self
        while not current_node.is_terminal():
            if not current_node.is_fully_expanded():
                return current_node.expand()
            else:
                current_node = current_node.best_child(C)
        return current_node

    def default_policy(self) -> float:
        current_state = self.state.copy()
        # 随机选择剩余需要选择的点
        remaining = TOTAL_SELECTED - sum(current_state)
        available = [i for i in range(NUM_POINTS) if current_state[i] == 0]
        if remaining > 0:
            selected = random.sample(available, remaining)
            for idx in selected:
                current_state[idx] = 1
        # 评估这个完整的个体
        reward = evaluate(current_state)
        # 因为我们是最小化问题，所以返回负MAE作为奖励
        return -reward

    def backpropagate(self, reward: float):
        current_node = self
        while current_node is not None:
            current_node.visit_count += 1
            current_node.total_reward += reward
            current_node = current_node.parent

# 定义MCTS算法
def MCTS(root: MCTSNode, iterations: int, C: float):
    for _ in range(iterations):
        node = root.tree_policy(C)
        reward = node.default_policy()
        node.backpropagate(reward)

# 遍历树以获取最佳路径
def traverse_tree(node: MCTSNode) -> List[int]:
    path = []
    while node.children:
        best_child = max(node.children.values(), key=lambda c: c.visit_count)
        # 找到与最佳子节点对应的动作
        for action, child in node.children.items():
            if child == best_child:
                path.append(action)
                break
        node = best_child
    return path

# 主函数
def main():
    # 初始化根节点，初始状态全0（未选择任何点）
    root_state = [0] * NUM_POINTS
    root = MCTSNode(root_state)

    # 执行MCTS
    print("Starting MCTS...")
    MCTS(root, iterations=args.iterations, C=args.C)
    print("MCTS completed.")

    # 遍历树以获取最佳路径的点索引
    best_selected_indices = traverse_tree(root)
    print(f"Selected indices: {best_selected_indices}")

    # 将选中的索引转换为实际点
    selected_points = [98 - idx for idx in best_selected_indices]
    print(f"Selected points: {selected_points}")

    # 构建完整路径，包括固定的点99和0
    optimal_path = [99] + sorted(selected_points, reverse=True) + [0]
    print("Optimal path found by MCTS:", optimal_path)

    # 创建个体列表用于评估
    individual = [0] * NUM_POINTS
    for idx in best_selected_indices:
        individual[idx] = 1

    # 评估并保存最优路径的性能
    final_mae = evaluate(individual)
    print(f"Final MAE for the optimal path: {final_mae}")

    with open("best_mcts_path.txt", "w") as f:
        f.write(f"Optimal Path: {optimal_path}\n")
        f.write(f"MAE: {final_mae}\n")

if __name__ == "__main__":
    main()
