#!/usr/bin/env python3
"""
蓝方防御智能体 - 平衡的防御和反击策略
实现边界检测、威胁评估和协同防御
"""
import numpy as np
from math import pi, atan2, sqrt, cos, sin
from .base_agent import BaseAgent

class BlueDefenderAgent(BaseAgent):
    """蓝方防御智能体 - 防御反击型"""
    
    def __init__(self, agent_id, team_id, stance="balanced"):
        super().__init__(agent_id, team_id)
        self.stance = stance  # "defensive", "balanced", "counter_attack"
        
        # 防御参数
        self.threat_detection_range = 0.8  # 威胁检测距离
        self.safe_engagement_range = 0.5   # 安全交战距离
        self.min_safe_distance = 0.25      # 最小安全距离
        self.retreat_threshold = 0.2       # 撤退阈值距离
        
        # 边界检测参数
        self.boundary_margin = 0.15        # 距离边界的安全距离
        self.world_size = 1.0              # 假设世界大小为 [-1, 1]
        
        # 编队参数
        self.formation_spacing = 0.18      # 编队间距
        self.coordination_range = 0.4      # 协同作战距离
        
        # 战术状态
        self.defensive_posture = False     # 是否处于防御态势
        self.last_enemy_contact_step = 0   # 最后一次敌人接触步数
        
    def get_action(self, obs, allies, enemies, step_count):
        """蓝方防御智能体主要决策逻辑"""
        if not obs['alive']:
            return 0
        
        # 边界检测优先
        if self._is_near_boundary(obs):
            return self._boundary_avoidance_action(obs)
        
        # 威胁评估
        threats = self._assess_threats(obs, enemies)
        
        # 更新战术状态
        self._update_defensive_posture(threats, step_count)
        
        # 根据立场选择行为策略
        if self.stance == "defensive":
            return self._pure_defensive_behavior(obs, allies, enemies, threats, step_count)
        elif self.stance == "counter_attack":
            return self._counter_attack_behavior(obs, allies, enemies, threats, step_count)
        else:  # balanced
            return self._balanced_defensive_behavior(obs, allies, enemies, threats, step_count)
    
    def _is_near_boundary(self, obs):
        """检查是否接近边界"""
        x, y = obs['pos']
        return (abs(x) > self.world_size - self.boundary_margin or 
                abs(y) > self.world_size - self.boundary_margin)
    
    def _boundary_avoidance_action(self, obs):
        """边界规避动作"""
        x, y = obs['pos']
        
        # 计算朝向中心的方向
        center_angle = atan2(-y, -x)
        
        # 添加一些随机性避免聚集
        angle_offset = (self.agent_id * pi/3) % (2*pi) - pi  # -π到π的偏移
        escape_angle = center_angle + angle_offset * 0.2
        
        course_idx = self.angle_to_course(escape_angle)
        
        print(f"🔵 蓝方UAV{self.agent_id} 边界规避: 位置({x:.2f},{y:.2f}) -> 航向{course_idx}")
        return self.encode_action(course_idx, self.ATTACK_NONE)
    
    def _assess_threats(self, obs, enemies):
        """威胁评估"""
        threats = []
        
        for enemy in enemies:
            if not enemy['alive']:
                continue
                
            distance = self._distance_to_target(obs, enemy)
            
            if distance > self.threat_detection_range:
                continue  # 距离太远，不构成威胁
            
            # 计算威胁等级
            threat_level = self._calculate_threat_level(obs, enemy, distance)
            
            # 计算相对角度
            dx = enemy['pos'][0] - obs['pos'][0]
            dy = enemy['pos'][1] - obs['pos'][1]
            angle_to_enemy = atan2(dy, dx)
            
            threats.append({
                'enemy': enemy,
                'distance': distance,
                'angle': angle_to_enemy,
                'threat_level': threat_level,
                'is_immediate': distance < self.retreat_threshold
            })
        
        # 按威胁等级排序
        threats.sort(key=lambda x: x['threat_level'], reverse=True)
        return threats
    
    def _calculate_threat_level(self, obs, enemy, distance):
        """计算威胁等级"""
        # 基础威胁（距离越近威胁越大）
        base_threat = 1.0 / (distance + 0.1)
        
        # 敌人武器威胁
        weapon_threat = 0.0
        enemy_l_missiles = enemy.get('l_missile_left', 0)
        enemy_s_missiles = enemy.get('s_missile_left', 0)
        
        if distance <= enemy.get('s_missile_range', 0.3) and enemy_s_missiles > 0:
            weapon_threat += 2.0  # 短程导弹威胁
        elif distance <= enemy.get('l_missile_range', 0.8) and enemy_l_missiles > 0:
            weapon_threat += 1.0  # 长程导弹威胁
        
        # 角度威胁（敌人正面朝向自己威胁更大）
        angle_threat = 0.0
        if 'yaw' in enemy:
            enemy_facing = enemy['yaw']
            angle_to_me = atan2(obs['pos'][1] - enemy['pos'][1], 
                               obs['pos'][0] - enemy['pos'][0])
            facing_diff = abs(enemy_facing - angle_to_me)
            if facing_diff > pi:
                facing_diff = 2*pi - facing_diff
            
            if facing_diff < pi/4:  # 敌人正面朝向自己
                angle_threat = 1.0
        
        return base_threat + weapon_threat + angle_threat
    
    def _update_defensive_posture(self, threats, step_count):
        """更新防御态势"""
        if threats:
            self.last_enemy_contact_step = step_count
            
            # 检查是否有立即威胁
            immediate_threats = [t for t in threats if t['is_immediate']]
            self.defensive_posture = len(immediate_threats) > 0
        else:
            # 如果长时间没有敌人接触，解除防御态势
            if step_count - self.last_enemy_contact_step > 20:
                self.defensive_posture = False
    
    def _pure_defensive_behavior(self, obs, allies, enemies, threats, step_count):
        """纯防御行为 - 优先生存"""
        if not threats:
            return self._formation_patrol(obs, allies, step_count)
        
        primary_threat = threats[0]
        
        if primary_threat['is_immediate']:
            # 立即威胁 - 紧急撤退
            return self._emergency_evasion(obs, primary_threat)
        else:
            # 保持安全距离并伺机反击
            return self._cautious_engagement(obs, primary_threat, allies)
    
    def _counter_attack_behavior(self, obs, allies, enemies, threats, step_count):
        """反击行为 - 积极反击"""
        if not threats:
            return self._aggressive_patrol(obs, allies, enemies, step_count)
        
        primary_threat = threats[0]
        
        if primary_threat['distance'] < self.min_safe_distance:
            # 距离过近，先规避再反击
            return self._tactical_withdrawal(obs, primary_threat)
        else:
            # 主动接敌反击
            return self._aggressive_counter_attack(obs, primary_threat, allies)
    
    def _balanced_defensive_behavior(self, obs, allies, enemies, threats, step_count):
        """平衡防御行为 - 防守反击并举"""
        if not threats:
            return self._formation_patrol(obs, allies, step_count)
        
        primary_threat = threats[0]
        
        # 评估战力对比
        force_ratio = self._evaluate_force_ratio(obs, allies, enemies)
        
        if force_ratio < 0.7:  # 劣势明显
            return self._pure_defensive_behavior(obs, allies, enemies, threats, step_count)
        elif force_ratio > 1.3:  # 优势明显
            return self._counter_attack_behavior(obs, allies, enemies, threats, step_count)
        else:  # 势均力敌
            if primary_threat['distance'] > self.safe_engagement_range:
                return self._cautious_approach(obs, primary_threat, allies)
            else:
                return self._cautious_engagement(obs, primary_threat, allies)
    
    def _formation_patrol(self, obs, allies, step_count):
        """编队巡逻"""
        # 计算编队中心
        if allies:
            alive_allies = [ally for ally in allies if ally['alive']]
            if alive_allies:
                center_x = sum(ally['pos'][0] for ally in alive_allies) / len(alive_allies)
                center_y = sum(ally['pos'][1] for ally in alive_allies) / len(alive_allies)
                
                # 计算到编队中心的距离
                distance_to_center = sqrt(
                    (center_x - obs['pos'][0])**2 + (center_y - obs['pos'][1])**2
                )
                
                if distance_to_center > self.formation_spacing:
                    # 回归编队
                    formation_angle = atan2(
                        center_y - obs['pos'][1],
                        center_x - obs['pos'][0]
                    )
                    course_idx = self.angle_to_course(formation_angle)
                else:
                    # 编队巡逻
                    patrol_angle = (step_count * 0.05 + self.agent_id * pi/2) % (2*pi)
                    course_idx = self.angle_to_course(patrol_angle)
            else:
                # 没有活着的友军，独立巡逻
                patrol_angle = (step_count * 0.1) % (2*pi)
                course_idx = self.angle_to_course(patrol_angle)
        else:
            # 默认巡逻
            patrol_angle = (step_count * 0.1) % (2*pi)
            course_idx = self.angle_to_course(patrol_angle)
        
        return self.encode_action(course_idx, self.ATTACK_NONE)
    
    def _aggressive_patrol(self, obs, allies, enemies, step_count):
        """主动巡逻 - 搜索敌人"""
        # 朝向最后已知敌人位置搜索
        if hasattr(self, 'last_enemy_pos') and self.last_enemy_pos:
            search_angle = atan2(
                self.last_enemy_pos[1] - obs['pos'][1],
                self.last_enemy_pos[0] - obs['pos'][0]
            )
        else:
            # 螺旋搜索
            search_angle = (step_count * 0.2 + self.agent_id) % (2*pi)
        
        course_idx = self.angle_to_course(search_angle)
        return self.encode_action(course_idx, self.ATTACK_NONE)
    
    def _emergency_evasion(self, obs, threat):
        """紧急规避"""
        # 计算远离威胁的方向
        escape_angle = threat['angle'] + pi  # 相反方向
        
        # 添加不规则机动
        evasion_offset = sin(obs.get('step', 0) * 0.5 + self.agent_id) * pi/3
        escape_angle += evasion_offset
        
        course_idx = self.angle_to_course(escape_angle)
        
        # 仅在有把握时反击
        attack_action = self.ATTACK_NONE
        if (threat['distance'] <= obs.get('s_missile_range', 0.3) and 
            obs.get('s_missile_left', 0) > 0 and
            threat['distance'] > self.min_safe_distance * 0.8):
            attack_action = self.ATTACK_SHORT
        
        return self.encode_action(course_idx, attack_action)
    
    def _cautious_engagement(self, obs, threat, allies):
        """谨慎交战"""
        distance = threat['distance']
        target_angle = threat['angle']
        
        # 保持安全距离
        if distance < self.safe_engagement_range:
            # 距离过近，后撤
            course_angle = target_angle + pi
        elif distance > self.safe_engagement_range * 1.5:
            # 距离过远，谨慎接近
            course_angle = target_angle
        else:
            # 理想距离，侧向机动
            maneuver_offset = pi/2 if self.agent_id % 2 == 0 else -pi/2
            course_angle = target_angle + maneuver_offset
        
        course_idx = self.angle_to_course(course_angle)
        
        # 谨慎攻击决策
        attack_action = self._cautious_attack_decision(obs, threat, allies)
        
        return self.encode_action(course_idx, attack_action)
    
    def _aggressive_counter_attack(self, obs, threat, allies):
        """积极反击"""
        distance = threat['distance']
        target_angle = threat['angle']
        
        # 主动接敌
        if distance > self.safe_engagement_range:
            course_angle = target_angle
        else:
            # 在有效射程内保持攻击态势
            circle_angle = target_angle + pi/3 * cos(obs.get('step', 0) * 0.3)
            course_angle = circle_angle
        
        course_idx = self.angle_to_course(course_angle)
        
        # 积极攻击
        attack_action = self._aggressive_attack_decision(obs, threat)
        
        return self.encode_action(course_idx, attack_action)
    
    def _tactical_withdrawal(self, obs, threat):
        """战术撤退"""
        # 向安全距离撤退
        retreat_angle = threat['angle'] + pi
        
        # 增加战术机动
        tactical_offset = sin(obs.get('step', 0) * 0.4) * pi/4
        retreat_angle += tactical_offset
        
        course_idx = self.angle_to_course(retreat_angle)
        
        # 撤退时的反击
        attack_action = self.ATTACK_NONE
        if obs.get('s_missile_left', 0) > 0:
            attack_action = self.ATTACK_SHORT
        
        return self.encode_action(course_idx, attack_action)
    
    def _cautious_approach(self, obs, threat, allies):
        """谨慎接近"""
        target_angle = threat['angle']
        
        # 检查是否有友军支援
        has_support = False
        if allies:
            for ally in allies:
                if ally['alive']:
                    ally_to_enemy_dist = self._distance_between_points(
                        ally['pos'], threat['enemy']['pos']
                    )
                    if ally_to_enemy_dist < self.coordination_range:
                        has_support = True
                        break
        
        if has_support:
            # 有支援时更积极
            course_angle = target_angle
        else:
            # 无支援时谨慎迂回
            flank_angle = target_angle + pi/4 * (1 if self.agent_id % 2 == 0 else -1)
            course_angle = flank_angle
        
        course_idx = self.angle_to_course(course_angle)
        
        # 接近时伺机攻击
        attack_action = self._opportunistic_attack(obs, threat)
        
        return self.encode_action(course_idx, attack_action)
    
    def _cautious_attack_decision(self, obs, threat, allies):
        """谨慎攻击决策"""
        distance = threat['distance']
        
        # 只在理想条件下攻击
        if distance <= obs.get('s_missile_range', 0.3) and obs.get('s_missile_left', 0) > 0:
            # 检查是否有友军协同
            coordination_bonus = False
            if allies:
                for ally in allies:
                    if ally['alive']:
                        ally_dist = self._distance_between_points(
                            ally['pos'], threat['enemy']['pos']
                        )
                        if ally_dist < self.coordination_range:
                            coordination_bonus = True
                            break
            
            if coordination_bonus or distance < obs.get('s_missile_range', 0.3) * 0.8:
                return self.ATTACK_SHORT
        
        # 长程导弹作为次选
        elif (distance <= obs.get('l_missile_range', 0.8) and 
              obs.get('l_missile_left', 0) > 0 and 
              distance > self.safe_engagement_range):
            return self.ATTACK_LONG
        
        return self.ATTACK_NONE
    
    def _aggressive_attack_decision(self, obs, threat):
        """积极攻击决策"""
        distance = threat['distance']
        
        # 积极使用所有可用武器
        if distance <= obs.get('s_missile_range', 0.3) and obs.get('s_missile_left', 0) > 0:
            return self.ATTACK_SHORT
        elif distance <= obs.get('l_missile_range', 0.8) and obs.get('l_missile_left', 0) > 0:
            return self.ATTACK_LONG
        
        return self.ATTACK_NONE
    
    def _opportunistic_attack(self, obs, threat):
        """机会主义攻击"""
        distance = threat['distance']
        
        # 在合适距离时攻击
        if (distance <= obs.get('s_missile_range', 0.3) and 
            obs.get('s_missile_left', 0) > 0 and
            distance > self.min_safe_distance):
            return self.ATTACK_SHORT
        elif (distance <= obs.get('l_missile_range', 0.8) and 
              obs.get('l_missile_left', 0) > 0 and
              distance > self.safe_engagement_range):
            return self.ATTACK_LONG
        
        return self.ATTACK_NONE
    
    def _evaluate_force_ratio(self, obs, allies, enemies):
        """评估兵力对比"""
        # 己方兵力
        own_force = 1  # 自己
        if allies:
            own_force += sum(1 for ally in allies if ally['alive'])
        
        # 敌方兵力
        enemy_force = sum(1 for enemy in enemies if enemy['alive'])
        
        if enemy_force == 0:
            return float('inf')  # 无敌人
        
        return own_force / enemy_force
    
    def _distance_to_target(self, obs, target):
        """计算到目标的距离"""
        return sqrt(
            (target['pos'][0] - obs['pos'][0])**2 + 
            (target['pos'][1] - obs['pos'][1])**2
        )
    
    def _distance_between_points(self, pos1, pos2):
        """计算两点间距离"""
        return sqrt((pos2[0] - pos1[0])**2 + (pos2[1] - pos1[1])**2)
    
    def get_agent_info(self):
        """获取智能体信息"""
        return {
            'name': f'蓝方防御者{self.agent_id}',
            'type': 'BlueDefender',
            'stance': self.stance,
            'defensive_posture': self.defensive_posture,
            'team_id': self.team_id
        }


class BlueInterceptor(BlueDefenderAgent):
    """蓝方拦截机 - 专门拦截敌方攻击"""
    
    def __init__(self, agent_id, team_id):
        super().__init__(agent_id, team_id, stance="counter_attack")
        self.threat_detection_range = 1.0  # 更大的威胁检测范围
        
    def get_agent_info(self):
        info = super().get_agent_info()
        info['name'] = f'蓝方拦截机{self.agent_id}'
        return info


class BlueGuard(BlueDefenderAgent):
    """蓝方警卫机 - 专注防御和保护"""
    
    def __init__(self, agent_id, team_id):
        super().__init__(agent_id, team_id, stance="defensive")
        self.formation_spacing = 0.12  # 更紧密的编队
        
    def get_agent_info(self):
        info = super().get_agent_info()
        info['name'] = f'蓝方警卫机{self.agent_id}'
        return info
