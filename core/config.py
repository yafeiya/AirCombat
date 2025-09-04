#!/usr/bin/env python3
"""
配置文件加载器
支持从.conf文件加载UAV和环境配置
"""
import json
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional

@dataclass
class UAVConfig:
    """单个UAV配置"""
    # 基础属性
    speed_max: float = 0.05
    speed_min: float = 0.01
    initial_yaw: float = 0.0  # 弧度
    initial_speed: float = 0.03
    initial_pos: Optional[List[float]] = None  # [x, y]
    
    # 武器配置
    l_missile_num: int = 4
    s_missile_num: int = 8
    l_missile_range: float = 0.8
    s_missile_range: float = 0.3
    
    # 探测和攻击
    detect_range: float = 0.5
    attack_range: float = 0.15
    attack_angle: float = 0.3927  # pi/8
    
    # 智能体配置
    agent_type: str = "TacticalAgent"
    agent_behavior: str = "balanced"  # aggressive, defensive, balanced
    formation_role: str = "individual"  # leader, wingman, individual

@dataclass
class TeamConfig:
    """团队配置"""
    team_name: str
    team_color: List[float]  # RGB颜色
    uav_count: int
    uav_configs: List[UAVConfig]
    default_formation: str = "line"  # line, wedge, diamond, circle
    coordination_level: float = 0.5  # 0-1, 协调程度

@dataclass
class EnvironmentConfig:
    """环境配置"""
    # 仿真参数
    max_episode_len: int = 1200
    dt: float = 1.0  # 时间步长
    
    # 地图边界
    map_size: float = 2.0  # 地图大小 [-1, 1] * map_size/2
    boundary_type: str = "clamp"  # clamp, wrap, bounce
    
    # 渲染设置
    render_enabled: bool = True
    render_delay: float = 0.1
    attack_line_duration: int = 5
    
    # 物理参数
    collision_distance: float = 0.05
    gravity_enabled: bool = False
    wind_enabled: bool = False
    wind_speed: Optional[List[float]] = None  # [vx, vy]

@dataclass
class MissionConfig:
    """任务配置"""
    mission_type: str = "elimination"  # elimination, escort, patrol, defend
    friendly_fire: bool = False
    ammunition_limited: bool = True
    repair_enabled: bool = False
    victory_conditions: Optional[Dict[str, Any]] = None
    time_limit: Optional[int] = None

@dataclass
class BattleConfig:
    """完整战斗配置"""
    config_name: str
    description: str
    environment: EnvironmentConfig
    red_team: TeamConfig
    blue_team: TeamConfig
    mission: MissionConfig
    version: str = "1.0"

class ConfigLoader:
    """配置文件加载器"""
    
    @staticmethod
    def load_from_file(config_path: str) -> BattleConfig:
        """从文件加载配置"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            return ConfigLoader._dict_to_config(data)
        except Exception as e:
            print(f"❌ 加载配置文件失败: {e}")
            return ConfigLoader.create_default_config()
    
    @staticmethod
    def save_to_file(config: BattleConfig, config_path: str):
        """保存配置到文件"""
        try:
            data = asdict(config)
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"✅ 配置已保存到: {config_path}")
        except Exception as e:
            print(f"❌ 保存配置文件失败: {e}")
    
    @staticmethod
    def _dict_to_config(data: Dict) -> BattleConfig:
        """将字典转换为配置对象"""
        # 解析环境配置
        env_data = data.get('environment', {})
        render_data = data.get('render_settings', {})
        environment = EnvironmentConfig(
            max_episode_len=env_data.get('max_episode_len', 1200),
            dt=env_data.get('dt', 1.0),
            map_size=env_data.get('map_size', 2.0),
            boundary_type=env_data.get('boundary_type', 'clamp'),
            render_enabled=env_data.get('render_enabled', True),
            render_delay=env_data.get('render_delay', 0.1),
            attack_line_duration=render_data.get('attack_line_duration', 5),
            collision_distance=env_data.get('collision_distance', 0.05),
            gravity_enabled=env_data.get('gravity_enabled', False),
            wind_enabled=env_data.get('wind_enabled', False),
            wind_speed=env_data.get('wind_speed')
        )
        
        # 解析红方配置
        red_data = data.get('red_team', {})
        red_team = ConfigLoader._parse_team_config(red_data, "red")
        
        # 解析蓝方配置
        blue_data = data.get('blue_team', {})
        blue_team = ConfigLoader._parse_team_config(blue_data, "blue")
        
        # 解析任务配置
        mission_data = data.get('mission', {})
        mission = MissionConfig(
            mission_type=mission_data.get('mission_type', 'elimination'),
            victory_conditions=mission_data.get('victory_conditions'),
            time_limit=mission_data.get('time_limit'),
            friendly_fire=mission_data.get('friendly_fire', False),
            ammunition_limited=mission_data.get('ammunition_limited', True),
            repair_enabled=mission_data.get('repair_enabled', False)
        )
        
        return BattleConfig(
            config_name=data.get('config_name', 'Default'),
            description=data.get('description', 'Default configuration'),
            version=data.get('version', '1.0'),
            environment=environment,
            red_team=red_team,
            blue_team=blue_team,
            mission=mission
        )
    
    @staticmethod
    def _parse_team_config(team_data: Dict, team_name: str) -> TeamConfig:
        """解析团队配置"""
        uav_configs = []
        uavs_data = team_data.get('uav_configs', [])
        
        for uav_data in uavs_data:
            uav_config = UAVConfig(
                speed_max=uav_data.get('speed_max', 0.05),
                speed_min=uav_data.get('speed_min', 0.01),
                initial_pos=uav_data.get('initial_pos'),
                initial_yaw=uav_data.get('initial_yaw', 0.0),
                initial_speed=uav_data.get('initial_speed', 0.03),
                l_missile_num=uav_data.get('l_missile_num', 4),
                s_missile_num=uav_data.get('s_missile_num', 8),
                l_missile_range=uav_data.get('l_missile_range', 0.8),
                s_missile_range=uav_data.get('s_missile_range', 0.3),
                detect_range=uav_data.get('detect_range', 0.5),
                attack_range=uav_data.get('attack_range', 0.15),
                attack_angle=uav_data.get('attack_angle', 0.3927),
                agent_type=uav_data.get('agent_type', 'TacticalAgent'),
                agent_behavior=uav_data.get('agent_behavior', 'balanced'),
                formation_role=uav_data.get('formation_role', 'individual')
            )
            uav_configs.append(uav_config)
        
        return TeamConfig(
            team_name=team_data.get('team_name', team_name),
            team_color=team_data.get('team_color', [1.0, 0.0, 0.0] if team_name == 'red' else [0.0, 0.0, 1.0]),
            uav_count=team_data.get('uav_count', len(uav_configs)),
            uav_configs=uav_configs,
            default_formation=team_data.get('default_formation', 'line'),
            coordination_level=team_data.get('coordination_level', 0.5)
        )
    
    @staticmethod
    def create_default_config() -> BattleConfig:
        """创建默认配置"""
        # 默认环境配置
        environment = EnvironmentConfig()
        
        # 默认红方配置
        red_uavs = []
        for i in range(3):
            red_uavs.append(UAVConfig(
                initial_pos=[0.8, 0.3 * (i - 1)],
                initial_yaw=3.14159,  # 朝向左侧
                agent_type="FormationAgent",
                agent_behavior="aggressive",
                formation_role="leader" if i == 0 else "wingman"
            ))
        
        red_team = TeamConfig(
            team_name="红方",
            team_color=[1.0, 0.0, 0.0],
            uav_count=3,
            uav_configs=red_uavs,
            default_formation="wedge",
            coordination_level=0.8
        )
        
        # 默认蓝方配置
        blue_uavs = []
        for i in range(3):
            blue_uavs.append(UAVConfig(
                initial_pos=[-0.8, 0.3 * (i - 1)],
                initial_yaw=0.0,  # 朝向右侧
                agent_type="TacticalAgent",
                agent_behavior="defensive",
                formation_role="individual"
            ))
        
        blue_team = TeamConfig(
            team_name="蓝方",
            team_color=[0.0, 0.0, 1.0],
            uav_count=3,
            uav_configs=blue_uavs,
            default_formation="line",
            coordination_level=0.5
        )
        
        # 默认任务配置
        mission = MissionConfig(
            mission_type="elimination",
            victory_conditions={
                "eliminate_all": True,
                "time_limit": 1200,
                "casualties_limit": None
            }
        )
        
        return BattleConfig(
            config_name="默认配置",
            description="标准红蓝对抗场景，红方使用编队战术，蓝方使用个体战术",
            environment=environment,
            red_team=red_team,
            blue_team=blue_team,
            mission=mission
        )

def config_to_args(config: BattleConfig) -> argparse.Namespace:
    """将配置转换为命令行参数格式"""
    args = argparse.Namespace()
    
    # 环境参数
    args.max_episode_len = config.environment.max_episode_len
    args.dt = config.environment.dt
    args.render = config.environment.render_enabled
    args.render_delay = config.environment.render_delay
    args.attack_line_duration = config.environment.attack_line_duration
    
    # 团队数量
    args.num_RUAVs = config.red_team.uav_count
    args.num_BUAVs = config.blue_team.uav_count
    
    # 使用第一个UAV的配置作为默认值
    if config.red_team.uav_configs:
        red_uav = config.red_team.uav_configs[0]
        args.speed_max = red_uav.speed_max
        args.speed_min = red_uav.speed_min
        args.detect_range = red_uav.detect_range
        args.attack_range = red_uav.attack_range
        args.attack_angle = red_uav.attack_angle
        args.l_missile_num = red_uav.l_missile_num
        args.s_missile_num = red_uav.s_missile_num
        args.l_missile_range = red_uav.l_missile_range
        args.s_missile_range = red_uav.s_missile_range
        # 添加agent_type传递 - 将智能体类名映射到UAV类型
        args.agent_type = map_agent_to_uav_type(red_uav.agent_type)
    
    # 其他参数
    args.roll_max = 1.047  # pi/3
    args.roll_min = -1.047
    
    return args

def map_agent_to_uav_type(agent_type: str) -> str:
    """将智能体类名映射到UAV类型"""
    mapping = {
        "FormationAgent": "red_leader",
        "TacticalAgent": "red_scout",
        "AggressorAgent": "red_aggressor", 
        "SupportAgent": "red_support",
        "InterceptorAgent": "blue_interceptor",
        "GuardAgent": "blue_guard",
        "DefenderAgent": "blue_defender"
    }
    return mapping.get(agent_type, "default")

if __name__ == "__main__":
    # 创建并保存默认配置文件
    import os
    if not os.path.exists("conf"):
        os.makedirs("conf")
    
    default_config = ConfigLoader.create_default_config()
    ConfigLoader.save_to_file(default_config, "conf/default_battle.conf")
    
    print("✅ 默认配置文件已创建: conf/default_battle.conf")
