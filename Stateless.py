import numpy as np
import math
import matplotlib.pyplot as plt  # 确保导入画图库
import csv

b_1_list = [1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,2.6,2.7,2.8,2.9,3.0]
b_2_list = 1.2
b_2_list = [b_2_list] * len(b_1_list)

alpha = 0.1
epsilon = 0.1

T=6000000   # “稳态取均值”的步数
runs = 1000  #整体独立跑几次
max_step = 1000000000   #每次跑10的9次方step

def initialize():
    #Q_table[curr_玩家动作C/D]

    environment=np.random.choice(['S1', 'S2'], p=[0.5, 0.5])

    # 玩家1：Q_table_1 玩家2：Q_table_2
    Q_table_1={'C':0,'D':0}
    Q_table_2={'C':0,'D':0}

    return environment,Q_table_1,Q_table_2

def choose_action(Q_table):
    if epsilon > np.random.rand():
        player_action = np.random.choice(['C','D'],p=[0.5,0.5])
    else:
        if Q_table['C']>Q_table['D']:
            player_action = 'C'
        elif Q_table['D']>Q_table['C']:
            player_action = 'D'
        elif Q_table['C']==Q_table['D']:
            player_action = np.random.choice(['C', 'D'], p=[0.5, 0.5])

    return player_action

def calculate_reward(b, player_action_1, player_action_2):
    if player_action_1 == 'C':
        if player_action_2 == 'C':
            reward_1 = b-1
            reward_2 = b-1
        elif player_action_2 == 'D':
            reward_1 = -1
            reward_2 = b
    elif player_action_1 == 'D':
        if player_action_2 == 'C':
            reward_1 = b
            reward_2 = -1
        elif player_action_2 == 'D':
            reward_1 = 0
            reward_2 = 0
    return reward_1, reward_2

# 更新玩家的Q值
def Q_table_update(reward,player_action,Q_table):
    #不用找下一个状态的最大值了，对吧？ 因为没有状态 PS:2019-王震老师无记忆机制那篇

    old_Q_Value=Q_table[player_action]
    #计算当前采取动作的期望回报
    new_Q_value=old_Q_Value*(1-alpha)+alpha*reward

    # 更新Q值
    Q_table[player_action]=new_Q_value

    return Q_table

# 确定性环境的转变判断
def Environment_transfom(environment,N_c):
# 在经历动作选择以后，进行"判断"和"选择"环境状态的转变
    if environment=='S1':
        if N_c==2:
            next_environment = 'S1'
        else:
            next_environment = 'S2'

    elif environment=='S2':
        if N_c==2:
            next_environment = 'S1'
        else:
            next_environment = 'S2'

    return next_environment


# 整体流程
def run_simulation():

    P_c_number_list = []

    for b_1, b_2 in zip(b_1_list, b_2_list):
        P_c_number = 0
        # 初始化设置
        environment,Q_table_1,Q_table_2 = initialize()

        for step in range(max_step):
            # 玩家动作选择
            player_action_1 = choose_action(Q_table_1)
            player_action_2 = choose_action(Q_table_2)

            # 奖励值的计算
            if environment == 'S1':
                reward_1, reward_2 = calculate_reward(b_1,player_action_1,player_action_2)
            elif environment == 'S2':
                reward_1, reward_2 = calculate_reward(b_2,player_action_1,player_action_2)

            #更新Q表 - Q_table[当前玩家动作C/D]
            Q_table_1 = Q_table_update(reward_1,player_action_1,Q_table_1)
            Q_table_2 = Q_table_update(reward_2,player_action_2,Q_table_2)

            # 本轮合作人数的计算
            N_c = 0
            if player_action_1 == 'C' and player_action_2 == 'C':
                N_c = 2
            elif player_action_1 == 'C' or player_action_2 == 'C':
                N_c = 1
            elif player_action_1 == 'D' and player_action_2 == 'D':
                N_c = 0

            #环境转变
            environment = Environment_transfom(environment,N_c)

            if step >= max_step - T:
                P_c_number += N_c
        # 把不同的b值的Pc加入
        P_c_number_list.append(P_c_number / (2 * T))

    return P_c_number_list

def run_ensemble():
    """
    只跑一次 runs 次仿真，返回：
    - P_c_list: shape = (runs, len(b_1_list))
    - avg_P_c:  shape = (len(b_1_list),)
    """
    P_c_list = []
    for r in range(runs):
        print(f'{r+1}/{runs}')
        P_c_list.append(run_simulation())

    P_c_list = np.array(P_c_list, dtype=float)
    avg_P_c = np.mean(P_c_list, axis=0)
    return P_c_list, avg_P_c


def save_runs_pc_to_csv_from_list(P_c_list, filename="Stateless_Pc_b_value.csv"):
    if not filename.lower().endswith(".csv"):
        filename += ".csv"

    header = ["run"] + [f"Pc@b1={b1:.2f}_b2={b2:.2f}" for b1, b2 in zip(b_1_list, b_2_list)]
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx, row in enumerate(P_c_list, start=1):
            writer.writerow([idx] + list(row))

    print(f"已保存 CSV：{filename}")
    return filename


def plot_avg_pc_vs_b1_from_avg(avg_P_c, b_1_list, b_2_list, show=True, save_path=None):
    b1 = np.array(b_1_list, dtype=float)
    b2 = np.array(b_2_list, dtype=float)
    y  = np.array(avg_P_c, dtype=float)

    db = b1 - b2
    db_min, db_max = float(db.min()), float(db.max())

    plt.figure(figsize=(8, 5))
    label = rf'$\Delta b=b_1-b_2,\ \Delta b\in[{db_min:.2f},{db_max:.2f}]$'
    plt.plot(b1, y, marker='o', linewidth=1.8, label=label)

    plt.xlabel(r'$b_1$')
    plt.ylabel(r'$\langle f_c \rangle$')
    plt.title(f'不同b值下的平均合作水平(Memoryless)：\n alpha={alpha},epsilon={epsilon}，T={T}')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300)

    if show:
        plt.show()
    else:
        plt.close()

# ====== 主函数入口 ======
def main():
    P_c_list, avg_P_c = run_ensemble()
    save_runs_pc_to_csv_from_list(P_c_list, "Stateless_Pc_b_value.csv")
    plot_avg_pc_vs_b1_from_avg(avg_P_c, b_1_list, b_2_list)

if __name__ == "__main__":
    main()





