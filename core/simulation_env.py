#!/usr/bin/env python3
"""
仿真推演环境 - 提供完整的战场状态信息和控制接口
"""
import numpy as np
from math import pi, cos, sin, sqrt, atan2
from .battle import Battle
from .agent_manager import AgentManager
import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple

@dataclass
class UAVState:
    """UAV状态数据类"""
    id: int
    team: str  # "red" or "blue"
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    yaw: float  # 航向角(弧度)
    speed: float
    l_missiles_left: int  # 长程导弹剩余
    s_missiles_left: int  # 短程导弹剩余
    l_missile_range: float  # 长程导弹射程
    s_missile_range: float  # 短程导弹射程
    attack_range: float  # 基础攻击范围
    attack_angle: float  # 攻击角度
    is_alive: bool
    next_action: int  # 下一步动作编码
    current_attack_action: int  # 当前攻击动作
    agent_type: str  # 智能体类型

@dataclass
class BattleEvent:
    """战斗事件数据类"""
    step: int
    event_type: str  # "attack", "hit", "miss", "death"
    attacker_id: int
    attacker_team: str
    target_id: Optional[int] = None
    target_team: Optional[str] = None
    weapon_type: Optional[str] = None  # "long_missile", "short_missile"
    damage: Optional[float] = None
    description: str = ""

@dataclass
class SimulationState:
    """仿真状态数据类"""
    step: int
    red_uavs: List[UAVState]
    blue_uavs: List[UAVState]
    battle_events: List[BattleEvent]
    red_total_reward: float
    blue_total_reward: float
    is_terminated: bool
    winner: Optional[str] = None

class SimulationEnvironment:
    """仿真推演环境"""
    
    def __init__(self, args, red_agent_configs, blue_agent_configs):
        """
        初始化仿真环境
        
        Args:
            args: 环境参数
            red_agent_configs: 红方智能体配置
            blue_agent_configs: 蓝方智能体配置
        """
        self.args = args
        self.battle_env = Battle(args)
        self.agent_manager = AgentManager(red_agent_configs, blue_agent_configs)
        
        # 仿真状态
        self.current_step = 0
        self.total_red_reward = 0.0
        self.total_blue_reward = 0.0
        self.battle_events = []
        self.is_terminated = False
        
        # 攻击可视化
        self.active_attacks = []  # 存储当前步的攻击信息
        
        # 动作空间常量
        self.COURSE_NUM = 16
        self.ATTACK_NUM = 3
        self.ATTACK_NONE = 0
        self.ATTACK_LONG = 1
        self.ATTACK_SHORT = 2
        
        self.reset()
        
        # 为每个UAV设置正确的类型
        self._assign_uav_types()
    
    def _assign_uav_types(self):
        """为每个UAV分配正确的类型，基于智能体管理器中的智能体类型"""
        # 为红方UAV分配类型
        for i, uav in enumerate(self.battle_env.RUAVs):
            if i < len(self.agent_manager.red_agents):
                agent_class_name = self.agent_manager.red_agents[i].__class__.__name__
                uav.uav_type = self._map_agent_class_to_uav_type(agent_class_name, 'red')
            else:
                uav.uav_type = 'red_default'
        
        # 为蓝方UAV分配类型  
        for i, uav in enumerate(self.battle_env.BUAVs):
            if i < len(self.agent_manager.blue_agents):
                agent_class_name = self.agent_manager.blue_agents[i].__class__.__name__
                uav.uav_type = self._map_agent_class_to_uav_type(agent_class_name, 'blue')
            else:
                uav.uav_type = 'blue_default'
    
    def _map_agent_class_to_uav_type(self, agent_class_name: str, team: str) -> str:
        """将智能体类名映射到UAV类型"""
        # 首先检查是否已经是UAV类型（直接从配置文件中的agent_type字段）
        if agent_class_name.startswith(('red_', 'blue_')):
            return agent_class_name
        
        # 否则按照智能体类名进行映射
        if team == 'red':
            mapping = {
                "FormationAgent": "red_leader",
                "TacticalAgent": "red_scout",  # TacticalAgent通常用作侦察机
                "AggressorAgent": "red_aggressor",
                "SupportAgent": "red_support",
                "RedLeaderAgent": "red_leader",
                "RedScoutAgent": "red_scout", 
                "RedAggressorAgent": "red_aggressor",
                "RedSupportAgent": "red_support"
            }
        else:  # blue
            mapping = {
                "InterceptorAgent": "blue_interceptor",
                "GuardAgent": "blue_guard",
                "DefenderAgent": "blue_defender",
                "TacticalAgent": "blue_scout",  # 蓝方的TacticalAgent也可能是侦察机
                "BlueInterceptorAgent": "blue_interceptor",
                "BlueGuardAgent": "blue_guard",
                "BlueDefenderAgent": "blue_defender"
            }
        
        return mapping.get(agent_class_name, f"{team}_default")
    
    def reset(self):
        """重置环境"""
        self.battle_env.reset()
        self.current_step = 0
        self.total_red_reward = 0.0
        self.total_blue_reward = 0.0
        self.battle_events = []
        self.is_terminated = False
        self.active_attacks = []
    
    def step(self) -> SimulationState:
        """执行一步仿真"""
        self.current_step += 1
        
        # 清空上一步的攻击记录
        self.active_attacks = []
        
        # 获取智能体动作
        red_actions, blue_actions = self.agent_manager.get_actions(
            self.battle_env, self.current_step
        )
        
        # 记录UAV的下一步动作
        for i, uav in enumerate(self.battle_env.RUAVs):
            if i < len(red_actions):
                uav.next_action = red_actions[i]
        
        for i, uav in enumerate(self.battle_env.BUAVs):
            if i < len(blue_actions):
                uav.next_action = blue_actions[i]
        
        # 执行动作并获取奖励
        red_rewards, blue_rewards, red_dones, blue_dones, terminated = self.battle_env.step(
            red_actions, blue_actions
        )
        
        # 更新累计奖励
        self.total_red_reward += np.sum(red_rewards)
        self.total_blue_reward += np.sum(blue_rewards)
        
        # 检查是否结束
        self.is_terminated = terminated
        
        # 提取当前状态
        current_state = self.get_current_state()
        
        return current_state
    
    def get_current_state(self) -> SimulationState:
        """获取当前仿真状态"""
        red_uavs = []
        blue_uavs = []
        
        # 提取红方UAV状态
        for i, uav in enumerate(self.battle_env.RUAVs):
            agent_type = self.agent_manager.red_agents[i].__class__.__name__ if i < len(self.agent_manager.red_agents) else "Unknown"
            
            uav_state = UAVState(
                id=i,
                team="red",
                position=(float(uav.pos[0]), float(uav.pos[1])),
                velocity=(float(uav.vel[0]), float(uav.vel[1])) if uav.vel is not None else (0.0, 0.0),
                yaw=float(uav.yaw),
                speed=float(uav.speed),
                l_missiles_left=int(uav.l_missile_left),
                s_missiles_left=int(uav.s_missile_left),
                l_missile_range=float(uav.l_missile_range),
                s_missile_range=float(uav.s_missile_range),
                attack_range=float(uav.attack_range),
                attack_angle=float(uav.attack_angle),
                is_alive=not uav.death,
                next_action=int(getattr(uav, 'next_action', 0)),
                current_attack_action=int(getattr(uav, 'current_attack_action', 0)),
                agent_type=agent_type
            )
            red_uavs.append(uav_state)
        
        # 提取蓝方UAV状态
        for i, uav in enumerate(self.battle_env.BUAVs):
            agent_type = self.agent_manager.blue_agents[i].__class__.__name__ if i < len(self.agent_manager.blue_agents) else "Unknown"
            
            uav_state = UAVState(
                id=i,
                team="blue",
                position=(float(uav.pos[0]), float(uav.pos[1])),
                velocity=(float(uav.vel[0]), float(uav.vel[1])) if uav.vel is not None else (0.0, 0.0),
                yaw=float(uav.yaw),
                speed=float(uav.speed),
                l_missiles_left=int(uav.l_missile_left),
                s_missiles_left=int(uav.s_missile_left),
                l_missile_range=float(uav.l_missile_range),
                s_missile_range=float(uav.s_missile_range),
                attack_range=float(uav.attack_range),
                attack_angle=float(uav.attack_angle),
                is_alive=not uav.death,
                next_action=int(getattr(uav, 'next_action', 0)),
                current_attack_action=int(getattr(uav, 'current_attack_action', 0)),
                agent_type=agent_type
            )
            blue_uavs.append(uav_state)
        
        # 确定胜负
        winner = None
        if self.is_terminated:
            red_alive = sum(1 for uav in red_uavs if uav.is_alive)
            blue_alive = sum(1 for uav in blue_uavs if uav.is_alive)
            
            if red_alive > blue_alive:
                winner = "red"
            elif blue_alive > red_alive:
                winner = "blue"
            elif self.total_red_reward > self.total_blue_reward:
                winner = "red"
            elif self.total_blue_reward > self.total_red_reward:
                winner = "blue"
            else:
                winner = "draw"
        
        return SimulationState(
            step=self.current_step,
            red_uavs=red_uavs,
            blue_uavs=blue_uavs,
            battle_events=self.battle_events.copy(),
            red_total_reward=self.total_red_reward,
            blue_total_reward=self.total_blue_reward,
            is_terminated=self.is_terminated,
            winner=winner
        )
    
    def decode_action(self, action: int) -> Tuple[float, str]:
        """解码动作"""
        course_idx = action // self.ATTACK_NUM
        attack_idx = action % self.ATTACK_NUM
        
        angle_deg = course_idx * 360 / self.COURSE_NUM
        attack_names = ["不攻击", "长程导弹", "短程导弹"]
        
        return angle_deg, attack_names[attack_idx]
    
    def get_state_json(self) -> str:
        """获取JSON格式的状态信息"""
        state = self.get_current_state()
        return json.dumps(asdict(state), indent=2, ensure_ascii=False)
    
    def print_state_summary(self):
        """打印状态摘要"""
        state = self.get_current_state()
        
        print(f"\n=== 步骤 {state.step} 战场状态 ===")
        
        # 红方状态
        print("🔴 红方:")
        for uav in state.red_uavs:
            status = "存活" if uav.is_alive else "❌阵亡"
            angle, attack = self.decode_action(uav.next_action)
            print(f"  UAV{uav.id}({uav.agent_type}): {status}, "
                  f"位置({uav.position[0]:5.2f},{uav.position[1]:5.2f}), "
                  f"航向{uav.yaw*180/pi:5.1f}°, 下一步:{angle:5.1f}°+{attack}, "
                  f"导弹(L:{uav.l_missiles_left}/S:{uav.s_missiles_left})")
        
        # 蓝方状态
        print("🔵 蓝方:")
        for uav in state.blue_uavs:
            status = "存活" if uav.is_alive else "❌阵亡"
            angle, attack = self.decode_action(uav.next_action)
            print(f"  UAV{uav.id}({uav.agent_type}): {status}, "
                  f"位置({uav.position[0]:5.2f},{uav.position[1]:5.2f}), "
                  f"航向{uav.yaw*180/pi:5.1f}°, 下一步:{angle:5.1f}°+{attack}, "
                  f"导弹(L:{uav.l_missiles_left}/S:{uav.s_missiles_left})")
        
        # 统计信息
        red_alive = sum(1 for uav in state.red_uavs if uav.is_alive)
        blue_alive = sum(1 for uav in state.blue_uavs if uav.is_alive)
        
        print(f"\n📊 统计: 红方{red_alive}存活, 蓝方{blue_alive}存活, "
              f"累计奖励 红:{state.red_total_reward:.2f} 蓝:{state.blue_total_reward:.2f}")
        
        if state.is_terminated:
            winner_text = {"red": "🏆红方获胜", "blue": "🏆蓝方获胜", "draw": "🤝平局"}
            print(f"🏁 战斗结束: {winner_text.get(state.winner, '未知结果')}")
    
    def render(self):
        """渲染环境，仿真结束时暂停等待用户关闭"""
        try:
            self.battle_env.render()
            
            # 如果仿真已结束，调用暂停等待功能
            if self.is_terminated and hasattr(self.battle_env, '_wait_for_user_close'):
                self.battle_env._wait_for_user_close()
                
        except Exception as e:
            print(f"渲染出错: {e}")
    
    def get_battle_statistics(self) -> Dict:
        """获取战斗统计信息"""
        state = self.get_current_state()
        
        # 存活统计
        red_alive = sum(1 for uav in state.red_uavs if uav.is_alive)
        blue_alive = sum(1 for uav in state.blue_uavs if uav.is_alive)
        
        # 弹药消耗统计
        red_l_used = sum(self.args.l_missile_num - uav.l_missiles_left for uav in state.red_uavs)
        red_s_used = sum(self.args.s_missile_num - uav.s_missiles_left for uav in state.red_uavs)
        blue_l_used = sum(self.args.l_missile_num - uav.l_missiles_left for uav in state.blue_uavs)
        blue_s_used = sum(self.args.s_missile_num - uav.s_missiles_left for uav in state.blue_uavs)
        
        # 智能体类型统计
        red_agent_types = {}
        blue_agent_types = {}
        
        for uav in state.red_uavs:
            red_agent_types[uav.agent_type] = red_agent_types.get(uav.agent_type, 0) + 1
        
        for uav in state.blue_uavs:
            blue_agent_types[uav.agent_type] = blue_agent_types.get(uav.agent_type, 0) + 1
        
        return {
            "step": state.step,
            "red_alive": red_alive,
            "blue_alive": blue_alive,
            "red_total": len(state.red_uavs),
            "blue_total": len(state.blue_uavs),
            "red_reward": state.red_total_reward,
            "blue_reward": state.blue_total_reward,
            "red_missiles_used": {"long": red_l_used, "short": red_s_used},
            "blue_missiles_used": {"long": blue_l_used, "short": blue_s_used},
            "red_agent_types": red_agent_types,
            "blue_agent_types": blue_agent_types,
            "battle_events_count": len(state.battle_events),
            "is_terminated": state.is_terminated,
            "winner": state.winner
        }
