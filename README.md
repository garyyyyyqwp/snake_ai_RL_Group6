# snake_ai_RL_Group6
澳门科技大学强化学习课程作业
# 完整项目整合

## 1. 完整的Python文件 (snake_ai.py)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import time
from collections import deque
import matplotlib
import os
import sys
import json

# 设置matplotlib后端
try:
    matplotlib.use('TkAgg')
except:
    try:
        matplotlib.use('Qt5Agg')
    except:
        matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==========================================
# CUDA配置
# ==========================================
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f">>> CUDA加速已启用 - 设备: {torch.cuda.get_device_name()} <<<")
else:
    DEVICE = torch.device("cpu")
    print(">>> 使用CPU模式 <<<")

# ==========================================
# 游戏逻辑
# ==========================================
player_moves = {
    'L': np.array([-1, 0]), 'R': np.array([1, 0]),
    'U': np.array([0, -1]), 'D': np.array([0, 1])
}
initial_playersize = 4

class Snake:
    def __init__(self, gridsize):
        self.gridsize = gridsize
        self.reset()
    
    def reset(self):
        head_x, head_y = self.gridsize // 2, self.gridsize // 2
        self.pos = np.array([head_x, head_y]).astype('int')
        self.dir = np.array([1, 0])
        self.len = initial_playersize
        self.prevpos = []
        for i in range(self.len - 1, -1, -1):
            self.prevpos.append(np.array([head_x - i, head_y]).astype('int'))
    
    def move(self):
        self.pos += self.dir
        self.prevpos.append(self.pos.copy())
        self.prevpos = self.prevpos[-self.len - 1:]
    
    def checkdead(self, pos):
        if pos[0] < 0 or pos[0] >= self.gridsize or pos[1] < 0 or pos[1] >= self.gridsize:
            return True
        if len(self.prevpos) > 1:
            body = np.array(self.prevpos[:-1])
            if (body == pos).all(axis=1).any():
                return True
        return False
    
    def __len__(self):
        return self.len + 1

class Apple:
    def __init__(self, gridsize):
        self.gridsize = gridsize
        self.pos = np.zeros(2, dtype='int')
    
    def eaten(self, snake):
        all_grids = set((x, y) for x in range(self.gridsize) for y in range(self.gridsize))
        snake_body = set((p[0], p[1]) for p in snake.prevpos)
        available_grids = list(all_grids - snake_body)
        if not available_grids: return False
        idx = np.random.choice(len(available_grids))
        self.pos = np.array(available_grids[idx])
        return True

class GameEnvironment:
    def __init__(self, gridsize, nothing, dead, apple):
        self.snake = Snake(gridsize)
        self.apple = Apple(gridsize)
        self.game_over = False
        self.gridsize = gridsize
        self.reward_nothing = nothing
        self.reward_dead = dead
        self.reward_apple = apple
        self.time_since_apple = 0
        self.apples_eaten = 0
    
    def resetgame(self):
        self.snake.reset()
        self.apple.eaten(self.snake)
        self.game_over = False
        self.time_since_apple = 0
        self.apples_eaten = 0
    
    def update_boardstate(self, move):
        reward = self.reward_nothing
        Done = False
        prev_dist = np.linalg.norm(self.snake.pos - self.apple.pos)
        
        invalid_move = False
        if move == 0 and (self.snake.dir == player_moves['R']).all(): invalid_move = True
        elif move == 1 and (self.snake.dir == player_moves['L']).all(): invalid_move = True
        elif move == 2 and (self.snake.dir == player_moves['D']).all(): invalid_move = True
        elif move == 3 and (self.snake.dir == player_moves['U']).all(): invalid_move = True
        
        if move == 0: self.snake.dir = player_moves['L']
        elif move == 1: self.snake.dir = player_moves['R']
        elif move == 2: self.snake.dir = player_moves['U']
        elif move == 3: self.snake.dir = player_moves['D']
        
        self.snake.move()
        
        if self.snake.checkdead(self.snake.pos):
            self.game_over = True
            return self.reward_dead, True, self.apples_eaten
        
        if (self.snake.pos == self.apple.pos).all():
            if not self.apple.eaten(self.snake):
                return self.reward_apple * 2, True, self.apples_eaten
            self.snake.len += 1
            self.time_since_apple = 0
            self.apples_eaten += 1
            return self.reward_apple, False, self.apples_eaten
        
        self.time_since_apple += 1
        if self.time_since_apple >= 500:
            self.game_over = True
            return self.reward_dead, True, self.apples_eaten
        
        curr_dist = np.linalg.norm(self.snake.pos - self.apple.pos)
        if invalid_move: reward -= 0.1
        elif curr_dist < prev_dist: reward += 0.05
        else: reward -= 0.05
        
        return reward, Done, self.apples_eaten

# ==========================================
# CNN模型
# ==========================================
class CNN_QNet(nn.Module):
    def __init__(self, grid_w, grid_h, output_size):
        super(CNN_QNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.fc_input_dims = 64 * grid_w * grid_h
        self.fc1 = nn.Linear(self.fc_input_dims, 512)
        self.fc2 = nn.Linear(512, output_size)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(-1, self.fc_input_dims)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

def get_board_state_image(env):
    state = np.zeros((3, env.gridsize, env.gridsize), dtype=np.float32)
    
    if len(env.snake.prevpos) > 1:
        pts = np.array(env.snake.prevpos[:-1])
        valid_mask = (pts[:, 0] >= 0) & (pts[:, 0] < env.gridsize) & (pts[:, 1] >= 0) & (pts[:, 1] < env.gridsize)
        valid_pts = pts[valid_mask]
        if len(valid_pts) > 0:
            state[1, valid_pts[:, 1], valid_pts[:, 0]] = 1.0
    
    head = env.snake.pos
    if 0 <= head[0] < env.gridsize and 0 <= head[1] < env.gridsize:
        state[0, head[1], head[0]] = 1.0
    
    apple = env.apple.pos
    if 0 <= apple[0] < env.gridsize and 0 <= apple[1] < env.gridsize:
        state[2, apple[1], apple[0]] = 1.0
    
    return state

# ==========================================
# 经验回放
# ==========================================
class ReplayMemory:
    def __init__(self, max_size):
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        sample_size = min(len(self.buffer), batch_size)
        batch = random.sample(self.buffer, sample_size)
        state, action, reward, next_state, done = zip(*batch)
        return np.array(state), np.array(action), np.array(reward), np.array(next_state), np.array(done)
    
    def __len__(self):
        return len(self.buffer)

# ==========================================
# 训练参数
# ==========================================
GRIDSIZE = 15
NUM_EPISODES = 20000
GAMES_IN_EPISODE = 20
BATCH_SIZE = 256
LR = 1e-4
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.9995
TARGET_UPDATE = 10
PRINT_EVERY = 10
NUM_UPDATES = 50

# ==========================================
# 训练函数
# ==========================================
def train_model():
    # 初始化网络
    policy_net = CNN_QNet(grid_w=GRIDSIZE, grid_h=GRIDSIZE, output_size=4).to(DEVICE)
    target_net = CNN_QNet(grid_w=GRIDSIZE, grid_h=GRIDSIZE, output_size=4).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()
    
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    
    # 初始化环境和组件
    board = GameEnvironment(GRIDSIZE, nothing=0, dead=-1, apple=1)
    memory = ReplayMemory(100000)
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    epsilon = EPSILON_START
    scores_deque = deque(maxlen=100)
    scores_array, rewards_array, avg_scores_array = [], [], []
    avg_len_array, avg_max_len_array, loss_array = [], [], []
    model_performance = {}
    
    time_start = time.time()
    
    if not os.path.exists('./models'):
        os.makedirs('./models')
    
    print(f"开始训练... 目标: {NUM_EPISODES} 轮")
    
    # 初始化图表
    plt.ion()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    plt.subplots_adjust(wspace=0.3, hspace=0.3)
    
    for i_episode in range(NUM_EPISODES + 1):
        if i_episode % 100 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 运行一个episode
        avg_reward, avg_apples, avg_len, max_len = run_episode(board, policy_net, memory, epsilon, GAMES_IN_EPISODE)
        
        # 记录数据
        scores_deque.append(avg_apples)
        scores_array.append(avg_apples)
        rewards_array.append(avg_reward)
        avg_len_array.append(avg_len)
        avg_max_len_array.append(max_len)
        avg_score = np.mean(scores_deque)
        avg_scores_array.append(avg_score)
        
        # 学习更新
        avg_loss = learn_step(policy_net, target_net, memory, optimizer, criterion, NUM_UPDATES, BATCH_SIZE)
        loss_array.append(avg_loss)
        
        # 更新epsilon
        if epsilon > EPSILON_MIN:
            epsilon *= EPSILON_DECAY
        
        # 更新目标网络
        if i_episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())
        
        # 保存模型和性能记录
        if i_episode % 250 == 0 and i_episode > 0:
            torch.save(policy_net.state_dict(), f'./models/snake_model_{i_episode}.pth')
            model_performance[i_episode] = {
                'avg_apples': avg_apples, 'avg_reward': avg_reward,
                'avg_len': avg_len, 'max_len': max_len, 'avg_score': avg_score
            }
            with open('./models/model_performance.json', 'w') as f:
                json.dump(model_performance, f)
        
        # 打印进度
        if i_episode % PRINT_EVERY == 0 and i_episode > 0:
            dt = int(time.time() - time_start)
            print(f'Episode: {i_episode:6}, Loss: {avg_loss:.4f}, Apples: {avg_apples:.2f}, '
                  f'Reward: {avg_reward:.2f}, Epsilon: {epsilon:.3f}, '
                  f'Time: {dt//3600:02}:{dt%3600//60:02}:{dt%60:02}')
    
    # 训练结束处理
    plt.ioff()
    
    # 保存最终模型
    torch.save(policy_net.state_dict(), './models/snake_model_final.pth')
    
    # 保存训练数据
    np.savez('./training_data.npz',
             scores=scores_array, avg_scores=avg_scores_array, rewards=rewards_array,
             lengths=avg_len_array, max_lengths=avg_max_len_array, losses=loss_array)
    
    # 生成训练图表
    plot_training_results(scores_array, avg_scores_array, rewards_array, 
                         avg_len_array, avg_max_len_array, loss_array)
    
    print("训练完成!")
    return scores_array, avg_scores_array

def run_episode(board, policy_net, memory, epsilon, num_games):
    games_played, total_reward, total_apples = 0, 0, 0
    len_array = []
    current_state = get_board_state_image(board)
    
    for _ in range(num_games):
        board.resetgame()
        current_state = get_board_state_image(board)
        
        while not board.game_over:
            # 选择动作
            if random.random() > epsilon:
                state_tensor = torch.tensor(current_state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    action = policy_net(state_tensor).argmax().item()
            else:
                action = random.randint(0, 3)
            
            # 执行动作
            reward, done, apples = board.update_boardstate(action)
            next_state = get_board_state_image(board)
            
            # 存储经验
            memory.push(current_state, action, reward, next_state, done)
            
            total_reward += reward
            current_state = next_state
        
        games_played += 1
        len_array.append(board.snake.len)
        total_apples += apples
    
    avg_len = np.mean(len_array)
    max_len = np.max(len_array)
    avg_reward = total_reward / num_games
    avg_apples = total_apples / num_games
    
    return avg_reward, avg_apples, avg_len, max_len

def learn_step(policy_net, target_net, memory, optimizer, criterion, num_updates, batch_size):
    if len(memory) < batch_size:
        return 0.0
    
    total_loss = 0.0
    for _ in range(num_updates):
        states, actions, rewards, next_states, dones = memory.sample(batch_size)
        
        states = torch.tensor(states, dtype=torch.float32).to(DEVICE)
        actions = torch.tensor(actions, dtype=torch.long).to(DEVICE)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(DEVICE)
        next_states = torch.tensor(next_states, dtype=torch.float32).to(DEVICE)
        dones = torch.tensor(dones, dtype=torch.float32).to(DEVICE)
        
        # 计算当前Q值
        current_q = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 计算目标Q值
        with torch.no_grad():
            next_q = target_net(next_states).max(1)[0]
            target_q = rewards + GAMMA * next_q * (1 - dones)
        
        # 计算损失并反向传播
        loss = criterion(current_q, target_q)
        optimizer.zero_grad()
        loss.backward()
        
        if torch.cuda.is_available():
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / num_updates

def plot_training_results(scores, avg_scores, rewards, lengths, max_lengths, losses):
    episodes = np.arange(1, len(scores) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0, 0].plot(episodes, scores, 'b-', alpha=0.3, label='每轮苹果数')
    axes[0, 0].plot(episodes, avg_scores, 'r-', label='移动平均')
    axes[0, 0].set_title('苹果消耗进度')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(episodes, rewards, 'g-', alpha=0.7)
    axes[0, 1].set_title('奖励趋势')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(episodes, lengths, 'orange', label='平均长度')
    axes[1, 0].plot(episodes, max_lengths, 'red', label='最大长度')
    axes[1, 0].set_title('蛇长度进展')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(episodes, losses, 'purple')
    axes[1, 1].set_yscale('log')
    axes[1, 1].set_title('训练损失')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./training_results.png', dpi=300, bbox_inches='tight')
    plt.show()

# ==========================================
# 游戏播放函数
# ==========================================
def play_game():
    import pygame
    
    # 查找最佳模型
    model_dir = './models'
    if not os.path.exists(model_dir):
        print("错误: 未找到模型目录")
        return
    
    # 尝试加载最终模型
    model_path = './models/snake_model_final.pth'
    if not os.path.exists(model_path):
        # 查找最新模型
        model_files = [f for f in os.listdir(model_dir) if f.startswith('snake_model_') and f.endswith('.pth')]
        if not model_files:
            print("错误: 未找到模型文件")
            return
        model_files.sort()
        model_path = os.path.join(model_dir, model_files[-1])
    
    print(f"加载模型: {model_path}")
    
    # 加载模型
    device = torch.device("cpu")  # 播放时使用CPU
    model = CNN_QNet(grid_w=GRIDSIZE, grid_h=GRIDSIZE, output_size=4)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # 初始化pygame
    pygame.init()
    BLOCK_SIZE = 30
    WINDOW_SIZE = GRIDSIZE * BLOCK_SIZE
    
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption('Snake AI')
    clock = pygame.time.Clock()
    font = pygame.font.SysFont('Arial', 20)
    
    # 初始化游戏环境
    env = GameEnvironment(GRIDSIZE, nothing=0, dead=-1, apple=1)
    env.resetgame()
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        
        if not env.game_over:
            # AI决策
            state = get_board_state_image(env)
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                action = model(state_tensor).argmax().item()
            
            # 执行动作
            _, _, apples = env.update_boardstate(action)
        
        # 渲染游戏
        screen.fill((0, 0, 0))
        
        # 绘制蛇
        for i, pos in enumerate(env.snake.prevpos):
            color = (0, 255, 0) if i == len(env.snake.prevpos) - 1 else (0, 200, 0)
            pygame.draw.rect(screen, color, 
                           (pos[0] * BLOCK_SIZE, pos[1] * BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE))
        
        # 绘制苹果
        pygame.draw.rect(screen, (255, 0, 0),
                        (env.apple.pos[0] * BLOCK_SIZE, env.apple.pos[1] * BLOCK_SIZE, 
                         BLOCK_SIZE, BLOCK_SIZE))
        
        # 显示分数
        score_text = font.render(f'Apples: {apples}', True, (255, 255, 255))
        screen.blit(score_text, (5, 5))
        
        # 游戏结束处理
        if env.game_over:
            game_over_text = font.render('GAME OVER', True, (255, 0, 0))
            text_rect = game_over_text.get_rect(center=(WINDOW_SIZE/2, WINDOW_SIZE/2))
            screen.blit(game_over_text, text_rect)
            pygame.display.flip()
            pygame.time.wait(2000)
            env.resetgame()
        
        pygame.display.flip()
        clock.tick(10)  # 控制游戏速度
    
    pygame.quit()

# ==========================================
# 主程序
# ==========================================
if __name__ == '__main__':
    print("Snake AI - 深度强化学习贪吃蛇")
    print("=" * 40)
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'train':
            print("启动训练模式...")
            train_model()
        elif sys.argv[1] == 'play':
            print("启动游戏模式...")
            play_game()
        else:
            print("未知参数。使用: python snake_ai.py [train|play]")
    else:
        # 交互式选择模式
        print("请选择模式:")
        print("1. 训练模型")
        print("2. 玩游戏")
        
        choice = input("请输入选择 (1 或 2): ").strip()
        
        if choice == '1':
            print("启动训练模式...")
            train_model()
        elif choice == '2':
            print("启动游戏模式...")
            play_game()
        else:
            print("无效选择")
```

## 2. requirements.txt

```txt
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.21.0
matplotlib>=3.4.0
pygame>=2.0.0
```

## 3. README.md

```markdown
# Snake AI - 深度强化学习贪吃蛇

基于深度Q网络(DQN)的智能贪吃蛇游戏AI，使用PyTorch实现。

## 功能特点

- 🐍 使用CNN处理游戏状态图像
- 🧠 深度Q学习算法
- 🎮 自动游戏演示
- 📊 实时训练监控
- 💾 模型自动保存和加载

## 系统要求

- Python 3.8+
- 支持CUDA的GPU（可选，推荐）

## 安装步骤

### 1. 创建虚拟环境

```bash
# 创建虚拟环境
python -m venv snake_env

# 激活虚拟环境
# Windows:
snake_env\Scripts\activate
# macOS/Linux:
source snake_env/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 运行项目

```bash
# 训练模型（需要较长时间）
python snake_ai.py train

# 玩游戏（需要先训练模型）
python snake_ai.py play

# 或者直接运行进行交互式选择
python snake_ai.py
```

## 项目结构

```
snake_ai/
├── snake_ai.py          # 主程序文件
├── requirements.txt      # 依赖包列表
├── README.md           # 项目说明
├── models/             # 模型保存目录（自动创建）
│   ├── snake_model_*.pth      # 训练过程中的模型
│   ├── snake_model_final.pth  # 最终模型
│   └── model_performance.json # 模型性能记录
├── training_data.npz         # 训练数据
└── training_results.png      # 训练结果图表
```

## 训练参数配置

在 `snake_ai.py` 中可以调整以下参数：

```python
GRIDSIZE = 15           # 游戏网格大小
NUM_EPISODES = 20000    # 训练轮数
BATCH_SIZE = 256        # 批处理大小
LR = 1e-4               # 学习率
GAMMA = 0.99            # 折扣因子
```

## 游戏控制

- 游戏自动运行，AI自动控制蛇的移动
- 按关闭按钮或Ctrl+C退出游戏
- 游戏结束后自动重新开始

## 性能监控

训练过程中会显示：
- 实时训练图表（苹果数、奖励、蛇长度、损失）
- 控制台进度输出
- 自动保存最佳模型

## 故障排除

### 常见问题

1. **内存不足**: 减少 `BATCH_SIZE` 或 `GRIDSIZE`
2. **训练缓慢**: 启用CUDA或减少 `NUM_EPISODES`
3. **显示问题**: 确保已安装pygame和matplotlib

### 获取帮助

如遇问题，请检查：
- 虚拟环境是否正确激活
- 所有依赖包是否已安装
- 是否有足够的磁盘空间保存模型

## 许可证

本项目仅供学习和研究使用。
```

## 使用说明

### 快速开始

1. **创建虚拟环境**:
   ```bash
   python -m venv snake_env
   snake_env\Scripts\activate  # Windows
   # 或 source snake_env/bin/activate  # macOS/Linux
   ```

2. **安装依赖**:
   ```bash
   pip install -r requirements.txt
   ```

3. **运行程序**:
   ```bash
   # 训练模型（需要2-6小时，取决于硬件）
   python snake_ai.py train
   
   # 玩游戏
   python snake_ai.py play
   ```

### 虚拟环境管理

**激活虚拟环境**:
- Windows: `snake_env\Scripts\activate`
- macOS/Linux: `source snake_env/bin/activate`

**退出虚拟环境**: `deactivate`

**删除虚拟环境**: 直接删除 `snake_env` 文件夹

这个整合版本将所有功能放在一个.py文件中，使用标准的依赖管理，并提供了完整的使用说明。
