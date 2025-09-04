# Multi-UAV 项目结构

## 📁 项目目录结构

```
multi-UAV/
├── 📂 agents/                    # 智能体模块
│   ├── 📄 __init__.py           # 智能体包初始化
│   ├── 📄 base_agent.py         # 基础智能体抽象类
│   ├── 📄 tactical_agent.py     # 战术智能体（激进、防御、平衡）
│   └── 📄 formation_agent.py    # 编队智能体（队长、僚机）
│
├── 📂 conf/                     # 配置文件目录
│   ├── 📄 default_battle.conf   # 默认对抗配置
│   ├── 📄 close_combat_demo.conf # 近距离攻击演示配置
│   └── 📄 large_swarm_battle.conf # 大规模群体对抗配置
│
├── 📂 core/                     # 核心模块
│   ├── 📄 __init__.py           # 核心包初始化
│   ├── 📄 battle.py             # 战斗环境（主要仿真逻辑）
│   ├── 📄 simulation_env.py     # 仿真推演环境（状态提取）
│   ├── 📄 agent_manager.py      # 智能体管理器
│   ├── 📄 config.py             # 配置系统
│   └── 📄 rendering.py          # 渲染模块
│
├── 📂 docs/                     # 文档目录
│   └── 📄 PROJECT_STRUCTURE.md  # 项目结构说明
│
├── 📂 examples/                 # 示例程序
│   └── 📄 main.py               # 原始主程序示例
│
├── 📂 scripts/                  # 工具脚本
│   └── (预留给后续工具脚本)
│
├── 📂 MaCA/                     # MaCA参考项目（可选）
│   └── ...                      # MaCA项目文件
│
├── 📄 main_config.py            # 🚀 主程序（基于配置文件）
├── 📄 requirements.txt          # Python依赖包
└── 📄 README.md                 # 项目说明文档
```

## 🚀 主要入口程序

### main_config.py
基于配置文件的主程序，支持多种运行模式：

```bash
# 列出可用配置
python main_config.py --list-configs

# 使用默认配置运行
python main_config.py

# 使用指定配置运行
python main_config.py --config conf/close_combat_demo.conf

# 创建新配置文件
python main_config.py --create-config my_custom_battle

# 关闭渲染运行
python main_config.py --no-render

# 覆盖配置参数
python main_config.py --render-delay 0.2 --max-episode-len 500
```

## 📦 核心模块说明

### core/battle.py
- **功能**: 核心战斗环境，实现Gym接口
- **特性**: 
  - 离散动作空间（16航向 × 3攻击选项）
  - 攻击线可视化效果
  - 精确射程和角度检查
  - 阵亡UAV隐藏效果

### core/simulation_env.py  
- **功能**: 仿真推演环境包装器
- **特性**:
  - 完整状态提取（位置、速度、弹药等）
  - 战斗事件记录
  - JSON数据导出
  - 统计信息计算

### core/agent_manager.py
- **功能**: 智能体管理和协调
- **特性**:
  - 多种战术场景配置
  - 智能体生命周期管理
  - 动作获取和分发

### core/config.py
- **功能**: 配置文件系统
- **特性**:
  - JSON格式配置文件
  - 数据类验证
  - 默认配置生成
  - 命令行参数转换

## 🤖 智能体系统

### agents/base_agent.py
- 抽象基类，定义智能体接口
- 提供观测处理、动作空间管理等基础功能

### agents/tactical_agent.py
- 基于规则的战术智能体
- 支持三种行为模式：激进、防御、平衡
- 距离感知的武器选择策略

### agents/formation_agent.py
- 编队战术智能体
- 支持队长-僚机协调
- 编队保持和目标分配

## ⚙️ 配置系统

### 配置文件结构
```json
{
  "config_name": "配置名称",
  "description": "配置描述", 
  "environment": {
    "max_episode_len": 1200,
    "render_enabled": true,
    "attack_line_duration": 5
  },
  "red_team": {
    "team_name": "红方",
    "uav_count": 3,
    "uav_configs": [...]
  },
  "blue_team": {
    "team_name": "蓝方", 
    "uav_count": 3,
    "uav_configs": [...]
  },
  "mission": {
    "mission_type": "elimination"
  }
}
```

### UAV配置选项
- **基础属性**: 速度、初始位置、航向
- **武器配置**: 导弹数量、射程
- **智能体**: 类型、行为模式、编队角色
- **传感器**: 探测范围、攻击角度

## 🎨 可视化效果

### 攻击线效果
- **红色线**: 长程导弹攻击
- **橙色线**: 短程导弹攻击  
- **鲜艳颜色**: 命中目标
- **暗色**: 未命中
- **线条粗细**: 区分攻击方（红方粗，蓝方细）

### UAV状态显示
- **存活UAV**: 正常显示和移动
- **阵亡UAV**: 自动隐藏
- **实时位置**: 根据速度和航向更新

## 📊 数据导出

### 状态信息
- UAV详细状态（位置、速度、弹药、存活状态）
- 战斗事件记录（攻击、命中、阵亡）
- 统计数据（命中率、弹药消耗、存活率）

### 支持格式
- JSON结构化数据
- 控制台实时输出
- 文件保存功能

## 🔧 开发说明

### 添加新智能体
1. 继承 `agents/base_agent.py` 的 `BaseAgent` 类
2. 实现 `get_action()` 方法
3. 在 `agent_manager.py` 中注册新智能体类型

### 添加新配置
1. 复制现有 `.conf` 文件
2. 修改UAV数量、位置、武器配置
3. 调整智能体类型和行为模式
4. 保存到 `conf/` 目录

### 自定义渲染效果
1. 修改 `core/rendering.py` 
2. 在 `core/battle.py` 的 `_render_attack_lines()` 中调整攻击线样式
3. 更新颜色、线宽、持续时间等参数

## 📈 性能优化

### 大规模仿真
- 使用 `--no-render` 关闭可视化
- 减少 `attack_line_duration` 降低内存使用
- 调整 `render_delay` 控制仿真速度

### 内存管理
- 攻击线自动清理过期记录
- UAV状态增量更新
- 配置文件按需加载
