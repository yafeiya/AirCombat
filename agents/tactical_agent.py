#!/usr/bin/env python3
"""
战术智能体 - 基于规则的战术行为
包含攻击、防御、编队等战术
"""
import numpy as np
from math import pi, atan2, sqrt, cos, sin
from .base_agent import BaseAgent

class TacticalAgent(BaseAgent):
    """战术智能体 - 实现复杂的空战战术"""
    
    def __init__(self, agent_id, team_id, tactics="aggressive"):
        super().__init__(agent_id, team_id)
        self.tactics = tactics  # "aggressive", "defensive", "balanced"
        self.target_enemy = None
        self.formation_leader = False
        self.formation_position = None
        
        # 战术参数
        self.min_engagement_range = 0.2
        self.max_engagement_range = 0.6
        self.safe_distance = 0.3
        self.formation_spacing = 0.15
        
    def get_action(self, obs, allies, enemies, step_count):
        """
        基于战术规则选择动作
        
        Args:
            obs: 自身观测信息
            allies: 友军列表
            enemies: 敌军列表  
            step_count: 当前步数
        """
        if obs['alive']:
            # 评估战场态势
            threat_assessment = self._assess_threats(obs, allies, enemies)
            
            # 根据战术类型选择行为
            if self.tactics == "aggressive":
                return self._aggressive_behavior(obs, allies, enemies, threat_assessment)
            elif self.tactics == "defensive":
                return self._defensive_behavior(obs, allies, enemies, threat_assessment)
            else:  # balanced
                return self._balanced_behavior(obs, allies, enemies, threat_assessment)
        else:
            return 0  # 阵亡时默认动作
    
    def _assess_threats(self, obs, allies, enemies):
        """评估威胁程度"""
        threats = []
        
        for enemy in enemies:
            if enemy['alive']:
                distance = sqrt((enemy['pos'][0] - obs['pos'][0])**2 + 
                              (enemy['pos'][1] - obs['pos'][1])**2)
                
                # 计算相对角度
                dx = enemy['pos'][0] - obs['pos'][0]
                dy = enemy['pos'][1] - obs['pos'][1]
                angle_to_enemy = atan2(dy, dx)
                
                # 威胁评估
                threat_level = 1.0 / (distance + 0.1)  # 距离越近威胁越大
                
                if distance < self.min_engagement_range:
                    threat_level *= 2.0  # 近距离威胁加倍
                
                threats.append({
                    'enemy': enemy,
                    'distance': distance,
                    'angle': angle_to_enemy,
                    'threat_level': threat_level
                })
        
        # 按威胁程度排序
        threats.sort(key=lambda x: x['threat_level'], reverse=True)
        return threats
    
    def _aggressive_behavior(self, obs, allies, enemies, threats):
        """激进战术 - 主动攻击"""
        if not threats:
            return self._patrol_behavior(obs)
        
        primary_threat = threats[0]
        distance = primary_threat['distance']
        angle_to_enemy = primary_threat['angle']
        
        # 选择攻击武器
        attack_action = self.ATTACK_NONE
        
        if distance <= obs.get('s_missile_range', 0.3) and obs.get('s_missile_left', 0) > 0:
            # 使用短程导弹
            attack_action = self.ATTACK_SHORT
        elif distance <= obs.get('l_missile_range', 0.8) and obs.get('l_missile_left', 0) > 0:
            # 使用长程导弹  
            attack_action = self.ATTACK_LONG
        
        # 选择机动方向
        if distance > self.max_engagement_range:
            # 太远，接近敌人
            course_idx = self.angle_to_course(angle_to_enemy)
        elif distance < self.min_engagement_range:
            # 太近，保持距离并攻击
            escape_angle = angle_to_enemy + pi  # 相反方向
            course_idx = self.angle_to_course(escape_angle)
        else:
            # 理想攻击距离，保持攻击态势
            # 选择能保持攻击角度的航向
            attack_angle = angle_to_enemy + pi/4  # 侧攻
            course_idx = self.angle_to_course(attack_angle)
        
        return self.encode_action(course_idx, attack_action)
    
    def _defensive_behavior(self, obs, allies, enemies, threats):
        """防御战术 - 保守应对"""
        if not threats:
            return self._formation_behavior(obs, allies)
        
        primary_threat = threats[0]
        distance = primary_threat['distance']
        angle_to_enemy = primary_threat['angle']
        
        # 防御优先 - 只在安全距离内反击
        attack_action = self.ATTACK_NONE
        
        if (distance <= self.safe_distance and 
            distance <= obs.get('s_missile_range', 0.3) and 
            obs.get('s_missile_left', 0) > 0):
            attack_action = self.ATTACK_SHORT
        
        # 机动策略：保持安全距离
        if distance < self.safe_distance:
            # 撤离到安全距离
            escape_angle = angle_to_enemy + pi
            course_idx = self.angle_to_course(escape_angle)
        else:
            # 维持当前位置或编队
            course_idx = self._get_formation_course(obs, allies)
        
        return self.encode_action(course_idx, attack_action)
    
    def _balanced_behavior(self, obs, allies, enemies, threats):
        """平衡战术 - 攻守兼备"""
        if not threats:
            return self._patrol_behavior(obs)
        
        primary_threat = threats[0]
        distance = primary_threat['distance']
        angle_to_enemy = primary_threat['angle']
        
        # 根据战场状况调整策略
        ally_count = sum(1 for ally in allies if ally['alive'])
        enemy_count = len([t for t in threats if t['enemy']['alive']])
        
        # 数量优势时更激进
        if ally_count >= enemy_count:
            return self._aggressive_behavior(obs, allies, enemies, threats)
        else:
            return self._defensive_behavior(obs, allies, enemies, threats)
    
    def _patrol_behavior(self, obs):
        """巡逻行为 - 没有敌人时的默认行为"""
        # 边界巡逻
        x, y = obs['pos']
        
        if abs(x) > 0.8 or abs(y) > 0.8:
            # 接近边界，转向中心
            center_angle = atan2(-y, -x)
            course_idx = self.angle_to_course(center_angle)
        else:
            # 随机巡逻
            course_idx = (obs.get('step', 0) + self.agent_id * 4) % self.COURSE_NUM
        
        return self.encode_action(course_idx, self.ATTACK_NONE)
    
    def _formation_behavior(self, obs, allies):
        """编队行为"""
        if self.formation_leader:
            # 编队长机行为
            course_idx = self._get_formation_leader_course(obs, allies)
        else:
            # 编队僚机行为
            course_idx = self._get_formation_wingman_course(obs, allies)
        
        return self.encode_action(course_idx, self.ATTACK_NONE)
    
    def _get_formation_course(self, obs, allies):
        """获取编队航向"""
        if len(allies) == 0:
            return 0
        
        # 计算编队中心
        alive_allies = [ally for ally in allies if ally['alive']]
        if not alive_allies:
            return 0
        
        center_x = sum(ally['pos'][0] for ally in alive_allies) / len(alive_allies)
        center_y = sum(ally['pos'][1] for ally in alive_allies) / len(alive_allies)
        
        # 朝向编队中心
        dx = center_x - obs['pos'][0]
        dy = center_y - obs['pos'][1]
        angle_to_center = atan2(dy, dx)
        
        return self.angle_to_course(angle_to_center)
    
    def _get_formation_leader_course(self, obs, allies):
        """编队长机航向选择"""
        # 领导编队向前推进
        return 0  # 默认向前
    
    def _get_formation_wingman_course(self, obs, allies):
        """编队僚机航向选择"""
        # 跟随长机
        return self._get_formation_course(obs, allies)


class SimpleRuleAgent(BaseAgent):
    """简单规则智能体 - 基础的追击和攻击行为"""
    
    def __init__(self, agent_id, team_id):
        super().__init__(agent_id, team_id)
        
    def get_action(self, obs, allies, enemies, step_count):
        """简单的追击攻击策略"""
        if not obs['alive']:
            return 0
        
        # 找到最近的敌人
        closest_enemy = None
        min_distance = float('inf')
        
        for enemy in enemies:
            if enemy['alive']:
                distance = sqrt((enemy['pos'][0] - obs['pos'][0])**2 + 
                              (enemy['pos'][1] - obs['pos'][1])**2)
                if distance < min_distance:
                    min_distance = distance
                    closest_enemy = enemy
        
        if closest_enemy is None:
            # 没有敌人，随机移动
            course_idx = step_count % self.COURSE_NUM
            return self.encode_action(course_idx, self.ATTACK_NONE)
        
        # 计算朝向敌人的角度
        dx = closest_enemy['pos'][0] - obs['pos'][0]
        dy = closest_enemy['pos'][1] - obs['pos'][1]
        angle_to_enemy = atan2(dy, dx)
        course_idx = self.angle_to_course(angle_to_enemy)
        
        # 选择武器
        attack_action = self.ATTACK_NONE
        
        if min_distance <= obs.get('s_missile_range', 0.3) and obs.get('s_missile_left', 0) > 0:
            attack_action = self.ATTACK_SHORT
        elif min_distance <= obs.get('l_missile_range', 0.8) and obs.get('l_missile_left', 0) > 0:
            attack_action = self.ATTACK_LONG
        
        return self.encode_action(course_idx, attack_action)
