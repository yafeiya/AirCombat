#!/usr/bin/env python3
"""
编队智能体 - 专门处理编队飞行和协同作战
"""
import numpy as np
from math import pi, atan2, sqrt, cos, sin
from .base_agent import BaseAgent

class FormationAgent(BaseAgent):
    """编队智能体 - 实现编队飞行和协同攻击"""
    
    def __init__(self, agent_id, team_id, formation_role="wingman", formation_id=0):
        super().__init__(agent_id, team_id)
        self.formation_role = formation_role  # "leader", "wingman", "scout"
        self.formation_id = formation_id
        self.formation_spacing = 0.12  # 编队间距
        self.target_formation_angle = 0.0  # 编队目标角度
        
        # 编队位置偏移（相对于长机）
        self.formation_offsets = {
            "leader": (0.0, 0.0),
            "wingman_left": (-self.formation_spacing, self.formation_spacing),
            "wingman_right": (-self.formation_spacing, -self.formation_spacing),
            "scout": (self.formation_spacing * 2, 0.0)
        }
        
    def get_action(self, obs, allies, enemies, step_count):
        """编队智能体行为决策"""
        if not obs['alive']:
            return 0
        
        if self.formation_role == "leader":
            return self._leader_behavior(obs, allies, enemies, step_count)
        elif self.formation_role == "scout":
            return self._scout_behavior(obs, allies, enemies, step_count)
        else:  # wingman
            return self._wingman_behavior(obs, allies, enemies, step_count)
    
    def _leader_behavior(self, obs, allies, enemies, step_count):
        """长机行为 - 指挥编队作战"""
        # 评估整体战场态势
        threats = self._assess_formation_threats(obs, allies, enemies)
        
        if threats:
            # 有威胁时，指挥编队进攻或撤退
            primary_threat = threats[0]
            
            # 判断是否应该进攻
            should_attack = self._should_formation_attack(obs, allies, enemies, threats)
            
            if should_attack:
                return self._formation_attack_command(obs, primary_threat)
            else:
                return self._formation_retreat_command(obs, primary_threat)
        else:
            # 无威胁时，执行巡逻或搜索
            return self._formation_patrol_command(obs, step_count)
    
    def _wingman_behavior(self, obs, allies, enemies, step_count):
        """僚机行为 - 跟随长机并提供支援"""
        leader = self._find_formation_leader(allies)
        
        if leader is None:
            # 没有长机，变为临时长机
            return self._leader_behavior(obs, allies, enemies, step_count)
        
        # 维持编队位置
        formation_course = self._maintain_formation_position(obs, leader)
        
        # 选择攻击目标（支援长机或独立攻击）
        attack_action = self._wingman_attack_decision(obs, allies, enemies, leader)
        
        return self.encode_action(formation_course, attack_action)
    
    def _scout_behavior(self, obs, allies, enemies, step_count):
        """侦察机行为 - 前出侦察并报告"""
        # 前出侦察
        formation_center = self._get_formation_center(allies)
        
        # 朝向敌人方向侦察
        if enemies:
            closest_enemy = min(enemies, key=lambda e: self._distance_to(obs, e))
            scout_direction = atan2(
                closest_enemy['pos'][1] - formation_center[1],
                closest_enemy['pos'][0] - formation_center[0]
            )
        else:
            # 默认向前侦察
            scout_direction = 0.0
        
        course_idx = self.angle_to_course(scout_direction)
        
        # 侦察机优先使用长程武器
        attack_action = self.ATTACK_NONE
        if enemies:
            closest_distance = self._distance_to(obs, closest_enemy)
            if (closest_distance <= obs.get('l_missile_range', 0.8) and 
                obs.get('l_missile_left', 0) > 0):
                attack_action = self.ATTACK_LONG
        
        return self.encode_action(course_idx, attack_action)
    
    def _assess_formation_threats(self, obs, allies, enemies):
        """评估编队级别的威胁"""
        formation_center = self._get_formation_center(allies)
        threats = []
        
        for enemy in enemies:
            if enemy['alive']:
                distance_to_formation = sqrt(
                    (enemy['pos'][0] - formation_center[0])**2 + 
                    (enemy['pos'][1] - formation_center[1])**2
                )
                
                # 威胁评估考虑整个编队
                threat_level = 1.0 / (distance_to_formation + 0.1)
                
                threats.append({
                    'enemy': enemy,
                    'distance_to_formation': distance_to_formation,
                    'threat_level': threat_level
                })
        
        threats.sort(key=lambda x: x['threat_level'], reverse=True)
        return threats
    
    def _should_formation_attack(self, obs, allies, enemies, threats):
        """判断编队是否应该进攻"""
        if not threats:
            return False
        
        # 数量对比
        alive_allies = sum(1 for ally in allies if ally['alive'])
        alive_enemies = sum(1 for enemy in enemies if enemy['alive'])
        
        # 武器库存
        total_missiles = sum(
            ally.get('l_missile_left', 0) + ally.get('s_missile_left', 0)
            for ally in allies if ally['alive']
        )
        
        # 距离考虑
        closest_threat_distance = threats[0]['distance_to_formation']
        
        # 进攻条件：数量优势或武器充足且距离适中
        return (alive_allies >= alive_enemies or 
                (total_missiles > 3 and closest_threat_distance < 0.6))
    
    def _formation_attack_command(self, obs, primary_threat):
        """编队进攻指令"""
        enemy = primary_threat['enemy']
        
        # 计算攻击航向
        dx = enemy['pos'][0] - obs['pos'][0]
        dy = enemy['pos'][1] - obs['pos'][1]
        attack_angle = atan2(dy, dx)
        course_idx = self.angle_to_course(attack_angle)
        
        # 选择武器
        distance = sqrt(dx**2 + dy**2)
        attack_action = self.ATTACK_NONE
        
        if distance <= obs.get('s_missile_range', 0.3) and obs.get('s_missile_left', 0) > 0:
            attack_action = self.ATTACK_SHORT
        elif distance <= obs.get('l_missile_range', 0.8) and obs.get('l_missile_left', 0) > 0:
            attack_action = self.ATTACK_LONG
        
        return self.encode_action(course_idx, attack_action)
    
    def _formation_retreat_command(self, obs, primary_threat):
        """编队撤退指令"""
        enemy = primary_threat['enemy']
        
        # 计算撤退方向（远离敌人）
        dx = obs['pos'][0] - enemy['pos'][0]
        dy = obs['pos'][1] - enemy['pos'][1]
        retreat_angle = atan2(dy, dx)
        course_idx = self.angle_to_course(retreat_angle)
        
        return self.encode_action(course_idx, self.ATTACK_NONE)
    
    def _formation_patrol_command(self, obs, step_count):
        """编队巡逻指令"""
        # 边界巡逻
        x, y = obs['pos']
        
        if abs(x) > 0.7 or abs(y) > 0.7:
            # 接近边界，转向中心
            center_angle = atan2(-y, -x)
            course_idx = self.angle_to_course(center_angle)
        else:
            # 缓慢转弯巡逻
            turn_rate = step_count // 20  # 每20步调整一次方向
            course_idx = (turn_rate + self.formation_id) % self.COURSE_NUM
        
        return self.encode_action(course_idx, self.ATTACK_NONE)
    
    def _maintain_formation_position(self, obs, leader):
        """维持编队位置"""
        # 计算目标位置
        target_offset = self.formation_offsets.get(
            f"wingman_{self.agent_id % 2 and 'left' or 'right'}", 
            (-self.formation_spacing, 0)
        )
        
        target_x = leader['pos'][0] + target_offset[0]
        target_y = leader['pos'][1] + target_offset[1]
        
        # 计算朝向目标位置的航向
        dx = target_x - obs['pos'][0]
        dy = target_y - obs['pos'][1]
        
        if sqrt(dx**2 + dy**2) > self.formation_spacing * 0.5:
            # 距离编队位置太远，快速回归
            target_angle = atan2(dy, dx)
            return self.angle_to_course(target_angle)
        else:
            # 跟随长机航向
            return self.angle_to_course(leader.get('yaw', 0))
    
    def _wingman_attack_decision(self, obs, allies, enemies, leader):
        """僚机攻击决策"""
        if not enemies:
            return self.ATTACK_NONE
        
        # 寻找合适的攻击目标
        for enemy in enemies:
            if not enemy['alive']:
                continue
                
            distance = self._distance_to(obs, enemy)
            
            # 短程武器优先
            if (distance <= obs.get('s_missile_range', 0.3) and 
                obs.get('s_missile_left', 0) > 0):
                return self.ATTACK_SHORT
            elif (distance <= obs.get('l_missile_range', 0.8) and 
                  obs.get('l_missile_left', 0) > 0):
                return self.ATTACK_LONG
        
        return self.ATTACK_NONE
    
    def _find_formation_leader(self, allies):
        """寻找编队长机"""
        for ally in allies:
            if (ally['alive'] and 
                hasattr(ally, 'formation_role') and 
                ally.get('formation_role') == 'leader'):
                return ally
        
        # 如果没有指定长机，选择第一个活着的友军
        for ally in allies:
            if ally['alive']:
                return ally
        
        return None
    
    def _get_formation_center(self, allies):
        """计算编队中心"""
        alive_allies = [ally for ally in allies if ally['alive']]
        if not alive_allies:
            return (0.0, 0.0)
        
        center_x = sum(ally['pos'][0] for ally in alive_allies) / len(alive_allies)
        center_y = sum(ally['pos'][1] for ally in alive_allies) / len(alive_allies)
        return (center_x, center_y)
    
    def _distance_to(self, obs, target):
        """计算到目标的距离"""
        return sqrt((target['pos'][0] - obs['pos'][0])**2 + 
                   (target['pos'][1] - obs['pos'][1])**2)
