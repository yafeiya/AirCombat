

## 📋 环境要求

### Python环境
- Python 3.7+
- Conda环境管理 (推荐)

### 依赖包安装
```bash
# 激活conda环境
conda activate leo

# 安装依赖
pip install -r requirements.txt
```

### 主要依赖
- `gymnasium==0.29.1` - 强化学习环境接口
- `numpy>=1.20.1` - 数值计算
- `pyglet==1.5.27` - 2D图形渲染

## 🎮 快速运行

### 1. 基础运行
```bash
# 使用默认配置运行
python main_config.py

# 查看可用配置
python main_config.py --list-configs
```

### 2. 选择配置运行
```bash
# 近距离攻击演示（推荐观察攻击效果）
python main_config.py --config conf/close_combat_demo.conf

# 大规模群体对抗
python main_config.py --config conf/large_swarm_battle.conf

# 默认编队对抗
python main_config.py --config conf/default_battle.conf
```

### 3. 自定义参数
```bash
# 加快渲染速度
python main_config.py --render-delay 0.05

# 延长仿真时间
python main_config.py --max-episode-len 2000

# 关闭渲染（纯数据模式）
python main_config.py --no-render
```

## 📊 仿真输出解读

### 控制台输出示例
```
🚁 基于配置文件的UAV仿真系统
====================================
📂 加载配置文件: conf/close_combat_demo.conf
📊 配置信息:
  - 名称: 近距离攻击演示
  - 红方: 红方激进队 (4架)
  - 蓝方: 蓝方反击队 (4架)

🎨 攻击效果说明:
  - 红色线: 长程导弹攻击
  - 橙色线: 短程导弹攻击
  - 鲜艳颜色: 导弹命中, 暗色: 导弹未命中

🎮 开始仿真 (最大500步)...
💥 步骤1: 4次攻击, 3次命中
💥 步骤2: 2次攻击, 1次命中

📈 最终结果:
  仿真步数: 85
  红方存活: 2/4
  蓝方存活: 1/4
  命中率: 75.0%
  🏆 红方获胜!
```

### 关键指标说明
- **存活率**: 剩余UAV数量 / 初始UAV数量
- **命中率**: 成功命中次数 / 总攻击次数  
- **导弹消耗**: L(长程)/S(短程)导弹使用数量
- **奖励分数**: 基于击杀、命中、存活的综合评分

## 🎨 可视化界面说明

### UAV表示
- **红色三角形**: 红方UAV
- **蓝色三角形**: 蓝方UAV
- **三角形指向**: UAV当前航向
- **消失效果**: 阵亡UAV自动隐藏

### 攻击线效果
| 颜色 | 武器类型 | 粗细 | 含义 |
|------|----------|------|------|
| 🔴鲜红 | 长程导弹命中 | 粗线=红方, 细线=蓝方 | 成功击中目标 |
| 🟠橙色 | 短程导弹命中 | 粗线=红方, 细线=蓝方 | 成功击中目标 |
| 🟤暗红 | 长程导弹未命中 | 粗线=红方, 细线=蓝方 | 攻击未命中 |
| 🟫暗橙 | 短程导弹未命中 | 粗线=红方, 细线=蓝方 | 攻击未命中 |

### 攻击线持续时间
- 默认显示5-8步后自动消失
- 可通过配置文件 `attack_line_duration` 调整

## ⚙️ 配置文件自定义

### 1. 创建新配置
```bash
# 创建名为"my_battle"的配置文件
python main_config.py --create-config my_battle

# 编辑生成的配置文件
# 文件位置: conf/my_battle.conf
```

### 2. 关键配置项修改

#### UAV数量调整
```json
{
  "red_team": {
    "uav_count": 5,  // 红方UAV数量
    "uav_configs": [...]  // 需要对应5个UAV配置
  },
  "blue_team": {
    "uav_count": 3,  // 蓝方UAV数量  
    "uav_configs": [...]  // 需要对应3个UAV配置
  }
}
```

#### 武器配置调整
```json
{
  "l_missile_num": 6,      // 长程导弹数量
  "s_missile_num": 12,     // 短程导弹数量
  "l_missile_range": 1.2,  // 长程导弹射程
  "s_missile_range": 0.6   // 短程导弹射程
}
```

#### 智能体行为调整
```json
{
  "agent_type": "TacticalAgent",        // 智能体类型
  "agent_behavior": "aggressive",       // 行为模式: aggressive/defensive/balanced
  "formation_role": "individual"        // 编队角色: leader/wingman/individual
}
```

#### 初始位置设置
```json
{
  "initial_pos": [0.5, 0.2],  // [x, y] 坐标 (-1到1之间)
  "initial_yaw": 3.14159,     // 初始航向 (弧度)
  "initial_speed": 0.04       // 初始速度
}
```

## 🏗️ 场景示例

### 场景1: 近距离格斗
**配置**: `conf/close_combat_demo.conf`
**特点**: 
- 初始距离近，快速进入战斗
- 导弹射程大，命中率高
- 适合观察攻击线效果

### 场景2: 大规模群体
**配置**: `conf/large_swarm_battle.conf`  
**特点**:
- 10v10大规模对抗
- 多种智能体类型混合
- 长时间持续战斗

### 场景3: 编队对个体
**配置**: `conf/default_battle.conf`
**特点**:
- 红方编队战术 vs 蓝方个体战术
- 展示协调作战效果
- 平衡的攻击配置

## 🔧 常见问题

### Q: 渲染窗口无法显示？
**A**: 检查OpenGL环境，尝试关闭渲染运行：
```bash
python main_config.py --no-render
```

### Q: 攻击线看不到？  
**A**: 
1. 确保UAV距离足够近进入攻击范围
2. 检查配置文件中的 `attack_line_duration` 设置
3. 使用近距离攻击配置测试

### Q: UAV不攻击？
**A**: 
1. 检查导弹数量配置 (`l_missile_num`, `s_missile_num`)
2. 确认射程设置 (`l_missile_range`, `s_missile_range`)  
3. 查看智能体行为模式，防御型智能体攻击较少

### Q: 如何加速仿真？
**A**: 
```bash
# 关闭渲染
python main_config.py --no-render

# 减少渲染延迟
python main_config.py --render-delay 0.01

# 缩短仿真时间
python main_config.py --max-episode-len 200
```

### Q: 如何保存仿真数据？
**A**: 目前支持控制台输出，可通过重定向保存：
```bash
python main_config.py > simulation_log.txt
```

## 📚 进阶使用

### 1. 添加自定义智能体
参考 `agents/tactical_agent.py` 实现新的智能体类

### 2. 修改攻击效果
编辑 `core/battle.py` 中的 `_render_attack_lines()` 方法

### 3. 扩展配置系统
修改 `core/config.py` 中的数据类定义

### 4. 集成强化学习
使用 `core/battle.py` 作为Gym环境进行RL训练

## 🆘 获取帮助

### 命令行帮助
```bash
python main_config.py --help
```

### 查看项目结构
```bash
cat docs/PROJECT_STRUCTURE.md
```

### 问题反馈
请提供以下信息：
- 操作系统版本
- Python版本  
- 错误日志
- 使用的配置文件
- 复现步骤