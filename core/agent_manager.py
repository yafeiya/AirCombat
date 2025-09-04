#!/usr/bin/env python3
"""
智能体管理器 - 管理和协调所有UAV智能体
"""
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from agents.base_agent import BaseAgent
from agents.tactical_agent import TacticalAgent, SimpleRuleAgent
from agents.formation_agent import FormationAgent
from agents.red_aggressor_agent import RedAggressorAgent, RedFormationLeader, RedScout, RedSupport
from agents.blue_defender_agent import BlueDefenderAgent, BlueInterceptor, BlueGuard

class AgentManager:
    """智能体管理器"""
    
    def __init__(self, red_agent_configs, blue_agent_configs):
        """
        初始化智能体管理器
        
        Args:
            red_agent_configs: 红方智能体配置列表
            blue_agent_configs: 蓝方智能体配置列表
        """
        self.red_agents = []
        self.blue_agents = []
        
        # 创建红方智能体
        for i, config in enumerate(red_agent_configs):
            agent = self._create_agent(i, 0, config)  # team_id=0 for red
            self.red_agents.append(agent)
        
        # 创建蓝方智能体
        for i, config in enumerate(blue_agent_configs):
            agent = self._create_agent(i, 1, config)  # team_id=1 for blue
            self.blue_agents.append(agent)
    
    def _create_agent(self, agent_id, team_id, config):
        """根据配置创建智能体"""
        agent_type = config.get('type', 'simple')
        
        # 红方智能体（team_id=0）
        if team_id == 0:
            if agent_type == 'red_aggressor':
                role = config.get('role', 'assault')
                return RedAggressorAgent(agent_id, team_id, role)
            elif agent_type == 'red_leader':
                return RedFormationLeader(agent_id, team_id)
            elif agent_type == 'red_scout':
                return RedScout(agent_id, team_id)
            elif agent_type == 'red_support':
                return RedSupport(agent_id, team_id)
            elif agent_type == 'tactical':
                tactics = config.get('tactics', 'aggressive')  # 红方默认激进
                return TacticalAgent(agent_id, team_id, tactics)
            elif agent_type == 'formation':
                role = config.get('role', 'wingman')
                formation_id = config.get('formation_id', 0)
                return FormationAgent(agent_id, team_id, role, formation_id)
            else:  # simple
                return SimpleRuleAgent(agent_id, team_id)
        
        # 蓝方智能体（team_id=1）
        else:
            if agent_type == 'blue_defender':
                stance = config.get('stance', 'balanced')
                return BlueDefenderAgent(agent_id, team_id, stance)
            elif agent_type == 'blue_interceptor':
                return BlueInterceptor(agent_id, team_id)
            elif agent_type == 'blue_guard':
                return BlueGuard(agent_id, team_id)
            elif agent_type == 'tactical':
                tactics = config.get('tactics', 'balanced')  # 蓝方默认平衡
                return TacticalAgent(agent_id, team_id, tactics)
            elif agent_type == 'formation':
                role = config.get('role', 'wingman')
                formation_id = config.get('formation_id', 1)
                return FormationAgent(agent_id, team_id, role, formation_id)
            else:  # simple
                return SimpleRuleAgent(agent_id, team_id)
    
    def get_actions(self, env, step_count):
        """
        获取所有智能体的动作
        
        Args:
            env: 环境对象
            step_count: 当前步数
            
        Returns:
            tuple: (red_actions, blue_actions)
        """
        red_actions = []
        blue_actions = []
        
        # 获取环境状态
        red_obs_list = self._extract_observations(env.RUAVs, env.BUAVs, env.RUAVs)
        blue_obs_list = self._extract_observations(env.BUAVs, env.RUAVs, env.BUAVs)
        
        # 红方智能体决策
        for i, agent in enumerate(self.red_agents):
            if i < len(red_obs_list):
                obs = red_obs_list[i]
                allies = [red_obs_list[j] for j in range(len(red_obs_list)) if j != i]
                enemies = blue_obs_list
                action = agent.get_action(obs, allies, enemies, step_count)
                red_actions.append(action)
            else:
                red_actions.append(0)  # 默认动作
        
        # 蓝方智能体决策
        for i, agent in enumerate(self.blue_agents):
            if i < len(blue_obs_list):
                obs = blue_obs_list[i]
                allies = [blue_obs_list[j] for j in range(len(blue_obs_list)) if j != i]
                enemies = red_obs_list
                action = agent.get_action(obs, allies, enemies, step_count)
                blue_actions.append(action)
            else:
                blue_actions.append(0)  # 默认动作
        
        return red_actions, blue_actions
    
    def _extract_observations(self, own_uavs, enemy_uavs, all_own_uavs):
        """从环境中提取观测信息"""
        observations = []
        
        for uav in own_uavs:
            obs = {
                'alive': not uav.death,
                'pos': uav.pos.copy(),
                'vel': uav.vel.copy() if uav.vel is not None else np.zeros(2),
                'yaw': uav.yaw,
                'speed': uav.speed,
                'l_missile_left': uav.l_missile_left,
                's_missile_left': uav.s_missile_left,
                'l_missile_range': uav.l_missile_range,
                's_missile_range': uav.s_missile_range,
                'step': getattr(uav, 'step_count', 0)
            }
            observations.append(obs)
        
        return observations
    
    def get_agent_info(self):
        """获取所有智能体信息"""
        info = {
            'red_agents': [agent.get_agent_info() for agent in self.red_agents],
            'blue_agents': [agent.get_agent_info() for agent in self.blue_agents]
        }
        return info
    
    def print_agent_status(self, step_count):
        """打印智能体状态"""
        print(f"\n--- 智能体状态 (步骤 {step_count}) ---")
        
        print("红方智能体:")
        for i, agent in enumerate(self.red_agents):
            print(f"  UAV{i}: {agent.name} ({agent.tactics if hasattr(agent, 'tactics') else 'N/A'})")
        
        print("蓝方智能体:")
        for i, agent in enumerate(self.blue_agents):
            print(f"  UAV{i}: {agent.name} ({agent.tactics if hasattr(agent, 'tactics') else 'N/A'})")


def create_default_agent_configs(num_red, num_blue):
    """创建默认的智能体配置"""
    red_configs = []
    blue_configs = []
    
    # 红方配置 - 混合战术
    for i in range(num_red):
        if i == 0:
            # 第一架作为编队长机
            config = {'type': 'formation', 'role': 'leader', 'formation_id': 0}
        elif i == 1 and num_red > 1:
            # 第二架作为僚机
            config = {'type': 'formation', 'role': 'wingman', 'formation_id': 0}
        else:
            # 其他使用战术智能体
            tactics = ['aggressive', 'balanced', 'defensive'][i % 3]
            config = {'type': 'tactical', 'tactics': tactics}
        red_configs.append(config)
    
    # 蓝方配置 - 平衡战术
    for i in range(num_blue):
        if i == 0:
            config = {'type': 'formation', 'role': 'leader', 'formation_id': 1}
        elif i == 1 and num_blue > 1:
            config = {'type': 'formation', 'role': 'wingman', 'formation_id': 1}
        else:
            config = {'type': 'tactical', 'tactics': 'balanced'}
        blue_configs.append(config)
    
    return red_configs, blue_configs


def create_aggressive_vs_defensive_configs(num_red, num_blue):
    """创建激进 vs 防御的配置"""
    red_configs = [{'type': 'tactical', 'tactics': 'aggressive'} for _ in range(num_red)]
    blue_configs = [{'type': 'tactical', 'tactics': 'defensive'} for _ in range(num_blue)]
    
    return red_configs, blue_configs


def create_formation_vs_individual_configs(num_red, num_blue):
    """创建编队 vs 个体的配置"""
    red_configs = []
    blue_configs = []
    
    # 红方使用编队
    for i in range(num_red):
        if i == 0:
            config = {'type': 'formation', 'role': 'leader', 'formation_id': 0}
        else:
            config = {'type': 'formation', 'role': 'wingman', 'formation_id': 0}
        red_configs.append(config)
    
    # 蓝方使用个体战术
    for i in range(num_blue):
        config = {'type': 'tactical', 'tactics': 'aggressive'}
        blue_configs.append(config)
    
    return red_configs, blue_configs


def create_red_aggressor_vs_blue_defender_configs(num_red, num_blue):
    """创建红方假想敌 vs 蓝方防御者的配置"""
    red_configs = []
    blue_configs = []
    
    # 红方假想敌配置
    for i in range(num_red):
        if i == 0:
            config = {'type': 'red_leader'}  # 编队长机
        elif i == 1 and num_red > 1:
            config = {'type': 'red_scout'}   # 侦察机
        elif i == 2 and num_red > 2:
            config = {'type': 'red_support'} # 支援机
        else:
            config = {'type': 'red_aggressor', 'role': 'assault'}  # 突击机
        red_configs.append(config)
    
    # 蓝方防御者配置
    for i in range(num_blue):
        if i == 0:
            config = {'type': 'blue_interceptor'}  # 拦截机
        elif i == 1 and num_blue > 1:
            config = {'type': 'blue_guard'}        # 警卫机
        else:
            stance = ['balanced', 'defensive', 'counter_attack'][i % 3]
            config = {'type': 'blue_defender', 'stance': stance}
        blue_configs.append(config)
    
    return red_configs, blue_configs


def create_mixed_tactical_configs(num_red, num_blue):
    """创建混合战术配置 - 红方激进型，蓝方防御型"""
    red_configs = []
    blue_configs = []
    
    # 红方：混合激进配置
    for i in range(num_red):
        if i % 4 == 0:
            config = {'type': 'red_leader'}
        elif i % 4 == 1:
            config = {'type': 'red_scout'}
        elif i % 4 == 2:
            config = {'type': 'red_aggressor', 'role': 'assault'}
        else:
            config = {'type': 'tactical', 'tactics': 'aggressive'}
        red_configs.append(config)
    
    # 蓝方：混合防御配置
    for i in range(num_blue):
        if i % 4 == 0:
            config = {'type': 'blue_interceptor'}
        elif i % 4 == 1:
            config = {'type': 'blue_guard'}
        elif i % 4 == 2:
            config = {'type': 'blue_defender', 'stance': 'balanced'}
        else:
            config = {'type': 'tactical', 'tactics': 'defensive'}
        blue_configs.append(config)
    
    return red_configs, blue_configs


def create_all_red_aggressor_configs(num_red, num_blue):
    """创建全红方假想敌配置 - 测试最激进的红方"""
    red_configs = []
    blue_configs = []
    
    # 红方：全假想敌
    for i in range(num_red):
        config = {'type': 'red_aggressor', 'role': 'assault'}
        red_configs.append(config)
    
    # 蓝方：简单规则
    for i in range(num_blue):
        config = {'type': 'simple'}
        blue_configs.append(config)
    
    return red_configs, blue_configs
