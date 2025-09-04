#!/usr/bin/env python3
"""
红方假想敌智能体 - 积极主动的攻击型智能体
实现编队前进 -> 分散探索 -> 协同攻击的战术流程
"""
import numpy as np
from math import pi, atan2, sqrt, cos, sin
from .base_agent import BaseAgent

class RedAggressorAgent(BaseAgent):
    """红方假想敌智能体 - 高攻击性的多阶段战术"""
    
    def __init__(self, agent_id, team_id, role="assault"):
        super().__init__(agent_id, team_id)
        self.role = role  # "leader", "assault", "scout", "support"
        
        # 战术阶段
        self.PHASE_FORMATION = "formation"      # 编队前进阶段
        self.PHASE_DISPERSION = "dispersion"    # 分散探索阶段  
        self.PHASE_HUNT = "hunt"                # 狩猎攻击阶段
        self.PHASE_REGROUP = "regroup"          # 重新集结阶段
        
        self.current_phase = self.PHASE_FORMATION
        self.phase_start_step = 0
        
        # 阶段转换参数
        self.formation_duration = 8  # 编队前进持续步数
        self.dispersion_trigger_range = 0.6  # 开始分散的敌人距离
        self.regroup_health_threshold = 0.5  # 重新集结的血量阈值
        
        # 探索区域分配（基于agent_id）
        self.exploration_sectors = {
            0: (0, pi/2),      # 右上象限
            1: (pi/2, pi),     # 左上象限  
            2: (pi, 3*pi/2),   # 左下象限
            3: (3*pi/2, 2*pi)  # 右下象限
        }
        
        # 边界检测参数
        self.boundary_margin = 0.15  # 距离边界的安全距离
        self.world_size = 1.0  # 假设世界大小为 [-1, 1]
        
        # 攻击参数
        self.aggressive_range = 0.7  # 主动攻击距离
        self.preferred_attack_range = 0.4  # 理想攻击距离
        self.min_safe_distance = 0.2  # 最小安全距离
        
        # 协同参数
        self.coordination_range = 0.3  # 协同作战距离
        
    def get_action(self, obs, allies, enemies, step_count):
        """红方假想敌主要决策逻辑"""
        if not obs['alive']:
            return 0
        
        # 更新战术阶段
        self._update_tactical_phase(obs, allies, enemies, step_count)
        
        # 边界检测和规避
        if self._is_near_boundary(obs):
            return self._boundary_avoidance_action(obs)
        
        # 根据当前阶段执行相应战术
        if self.current_phase == self.PHASE_FORMATION:
            return self._formation_advance(obs, allies, enemies, step_count)
        elif self.current_phase == self.PHASE_DISPERSION:
            return self._dispersed_exploration(obs, allies, enemies, step_count)
        elif self.current_phase == self.PHASE_HUNT:
            return self._aggressive_hunt(obs, allies, enemies, step_count)
        elif self.current_phase == self.PHASE_REGROUP:
            return self._tactical_regroup(obs, allies, enemies, step_count)
        else:
            return self._defensive_fallback(obs, allies, enemies)
    
    def _update_tactical_phase(self, obs, allies, enemies, step_count):
        """更新战术阶段"""
        old_phase = self.current_phase
        
        # 检查敌人距离
        min_enemy_distance = float('inf')
        if enemies:
            min_enemy_distance = min(
                self._distance_to_target(obs, enemy) 
                for enemy in enemies if enemy['alive']
            )
        
        # 检查队伍健康状况
        alive_allies = sum(1 for ally in allies if ally['alive'])
        total_allies = len(allies) + 1  # +1 为自己
        health_ratio = alive_allies / total_allies if total_allies > 0 else 0
        
        # 阶段转换逻辑
        if self.current_phase == self.PHASE_FORMATION:
            # 编队前进 -> 分散探索
            if (step_count - self.phase_start_step >= self.formation_duration or
                min_enemy_distance < self.dispersion_trigger_range):
                self.current_phase = self.PHASE_DISPERSION
                self.phase_start_step = step_count
                
        elif self.current_phase == self.PHASE_DISPERSION:
            # 分散探索 -> 狩猎攻击
            if min_enemy_distance < self.aggressive_range:
                self.current_phase = self.PHASE_HUNT
                self.phase_start_step = step_count
                
        elif self.current_phase == self.PHASE_HUNT:
            # 狩猎攻击 -> 重新集结
            if health_ratio < self.regroup_health_threshold:
                self.current_phase = self.PHASE_REGROUP
                self.phase_start_step = step_count
            # 狩猎攻击 -> 分散探索 (敌人逃离)
            elif min_enemy_distance > self.aggressive_range * 1.5:
                self.current_phase = self.PHASE_DISPERSION
                self.phase_start_step = step_count
                
        elif self.current_phase == self.PHASE_REGROUP:
            # 重新集结 -> 编队前进
            if health_ratio > 0.7 and step_count - self.phase_start_step > 10:
                self.current_phase = self.PHASE_FORMATION
                self.phase_start_step = step_count
        
        # 输出阶段变化信息
        if old_phase != self.current_phase:
            print(f"🔴 红方UAV{self.agent_id} 战术阶段: {old_phase} -> {self.current_phase}")
    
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
        angle_offset = (self.agent_id * pi/4) % (2*pi) - pi  # -π到π的偏移
        escape_angle = center_angle + angle_offset * 0.3
        
        course_idx = self.angle_to_course(escape_angle)
        
        print(f"🔴 红方UAV{self.agent_id} 边界规避: 位置({x:.2f},{y:.2f}) -> 航向{course_idx}")
        return self.encode_action(course_idx, self.ATTACK_NONE)
    
    def _formation_advance(self, obs, allies, enemies, step_count):
        """编队前进阶段 - 保持编队向敌人方向推进"""
        # 确定前进方向
        if enemies:
            # 朝向最近敌人集群
            enemy_center = self._calculate_enemy_center(enemies)
            advance_angle = atan2(
                enemy_center[1] - obs['pos'][1],
                enemy_center[0] - obs['pos'][0]
            )
        else:
            # 默认向前推进（基于初始部署）
            if obs['pos'][0] < 0:  # 从左侧部署
                advance_angle = 0  # 向右
            else:  # 从右侧部署
                advance_angle = pi  # 向左
        
        # 编队位置调整
        formation_offset = self._get_formation_offset(obs, allies)
        target_angle = advance_angle + formation_offset
        
        course_idx = self.angle_to_course(target_angle)
        
        # 在前进过程中寻找攻击机会
        attack_action = self._opportunistic_attack(obs, enemies)
        
        return self.encode_action(course_idx, attack_action)
    
    def _dispersed_exploration(self, obs, allies, enemies, step_count):
        """分散探索阶段 - 不同UAV负责不同方向探索"""
        # 获取分配的探索扇区
        sector_start, sector_end = self.exploration_sectors.get(
            self.agent_id % 4, (0, pi/2)
        )
        
        # 在分配扇区内寻找目标
        if enemies:
            sector_enemies = self._get_enemies_in_sector(
                obs, enemies, sector_start, sector_end
            )
            
            if sector_enemies:
                # 朝向扇区内最近的敌人
                closest_enemy = min(
                    sector_enemies,
                    key=lambda e: self._distance_to_target(obs, e)
                )
                target_angle = atan2(
                    closest_enemy['pos'][1] - obs['pos'][1],
                    closest_enemy['pos'][0] - obs['pos'][0]
                )
            else:
                # 在分配扇区内探索
                exploration_angle = (sector_start + sector_end) / 2
                # 添加时间变化的探索偏移
                time_offset = (step_count * 0.1 + self.agent_id) % (2*pi)
                target_angle = exploration_angle + sin(time_offset) * 0.5
        else:
            # 系统性扇区探索
            base_angle = (sector_start + sector_end) / 2
            search_offset = sin(step_count * 0.2 + self.agent_id) * (sector_end - sector_start) / 3
            target_angle = base_angle + search_offset
        
        course_idx = self.angle_to_course(target_angle)
        attack_action = self._opportunistic_attack(obs, enemies)
        
        return self.encode_action(course_idx, attack_action)
    
    def _aggressive_hunt(self, obs, allies, enemies, step_count):
        """狩猎攻击阶段 - 全力攻击最有价值目标"""
        if not enemies:
            # 没有敌人时转为搜索模式
            return self._dispersed_exploration(obs, allies, enemies, step_count)
        
        # 选择最优攻击目标
        target = self._select_priority_target(obs, allies, enemies)
        if not target:
            return self._dispersed_exploration(obs, allies, enemies, step_count)
        
        distance = self._distance_to_target(obs, target)
        
        # 计算攻击角度
        target_angle = atan2(
            target['pos'][1] - obs['pos'][1],
            target['pos'][0] - obs['pos'][0]
        )
        
        # 选择机动策略
        if distance > self.preferred_attack_range:
            # 距离过远，主动接近
            course_angle = target_angle
        elif distance < self.min_safe_distance:
            # 距离过近，战术规避同时攻击
            evasion_angle = target_angle + pi + sin(step_count * 0.3) * pi/3
            course_angle = evasion_angle
        else:
            # 理想攻击距离，保持攻击态势
            circle_angle = target_angle + pi/2 + cos(step_count * 0.2) * pi/4
            course_angle = circle_angle
        
        course_idx = self.angle_to_course(course_angle)
        
        # 激进攻击策略
        attack_action = self._aggressive_attack_decision(obs, target, distance)
        
        return self.encode_action(course_idx, attack_action)
    
    def _tactical_regroup(self, obs, allies, enemies, step_count):
        """重新集结阶段 - 与友军集结并规避威胁"""
        # 寻找集结点
        if allies:
            alive_allies = [ally for ally in allies if ally['alive']]
            if alive_allies:
                # 朝向友军中心集结
                ally_center_x = sum(ally['pos'][0] for ally in alive_allies) / len(alive_allies)
                ally_center_y = sum(ally['pos'][1] for ally in alive_allies) / len(alive_allies)
                
                regroup_angle = atan2(
                    ally_center_y - obs['pos'][1],
                    ally_center_x - obs['pos'][0]
                )
            else:
                # 没有活着的友军，向安全区域撤退
                regroup_angle = atan2(-obs['pos'][1], -obs['pos'][0])
        else:
            # 向中心区域移动
            regroup_angle = atan2(-obs['pos'][1], -obs['pos'][0])
        
        # 威胁规避
        if enemies:
            threat_angle = self._calculate_threat_vector(obs, enemies)
            if threat_angle is not None:
                # 结合集结方向和威胁规避
                regroup_angle = (regroup_angle + threat_angle + pi) / 2
        
        course_idx = self.angle_to_course(regroup_angle)
        
        # 保守攻击策略
        attack_action = self._defensive_attack_decision(obs, enemies)
        
        return self.encode_action(course_idx, attack_action)
    
    def _defensive_fallback(self, obs, allies, enemies):
        """防御性后撤"""
        # 向安全区域后撤
        fallback_angle = atan2(-obs['pos'][1], -obs['pos'][0])
        course_idx = self.angle_to_course(fallback_angle)
        
        # 仅在必要时反击
        attack_action = self.ATTACK_NONE
        if enemies:
            min_distance = min(
                self._distance_to_target(obs, enemy) 
                for enemy in enemies if enemy['alive']
            )
            if min_distance < self.min_safe_distance:
                attack_action = self._defensive_attack_decision(obs, enemies)
        
        return self.encode_action(course_idx, attack_action)
    
    def _select_priority_target(self, obs, allies, enemies):
        """选择优先攻击目标"""
        if not enemies:
            return None
        
        alive_enemies = [enemy for enemy in enemies if enemy['alive']]
        if not alive_enemies:
            return None
        
        # 目标优先级评分
        target_scores = []
        
        for enemy in alive_enemies:
            distance = self._distance_to_target(obs, enemy)
            
            # 基础分数（距离越近分数越高）
            distance_score = 1.0 / (distance + 0.1)
            
            # 威胁度加权（血量、武器等）
            threat_score = 1.0  # 暂时设为1，可以根据敌人状态调整
            
            # 是否有友军协同攻击加分
            coordination_bonus = 0.0
            for ally in allies:
                if ally['alive']:
                    ally_distance = self._distance_between_points(
                        ally['pos'], enemy['pos']
                    )
                    if ally_distance < self.coordination_range:
                        coordination_bonus += 0.5
            
            # 角度优势加分（侧面或后方攻击）
            angle_advantage = 0.0
            attack_angle = atan2(
                enemy['pos'][1] - obs['pos'][1],
                enemy['pos'][0] - obs['pos'][0]
            )
            enemy_facing = enemy.get('yaw', 0)
            relative_angle = abs(attack_angle - enemy_facing)
            if relative_angle > pi/2:  # 侧面或后方攻击
                angle_advantage = 0.3
            
            total_score = (distance_score + threat_score + 
                          coordination_bonus + angle_advantage)
            
            target_scores.append((enemy, total_score))
        
        # 返回分数最高的目标
        target_scores.sort(key=lambda x: x[1], reverse=True)
        return target_scores[0][0]
    
    def _opportunistic_attack(self, obs, enemies):
        """机会主义攻击 - 发现目标就攻击"""
        if not enemies:
            return self.ATTACK_NONE
        
        for enemy in enemies:
            if not enemy['alive']:
                continue
            
            distance = self._distance_to_target(obs, enemy)
            
            # 短程导弹优先
            if (distance <= obs.get('s_missile_range', 0.3) and 
                obs.get('s_missile_left', 0) > 0):
                return self.ATTACK_SHORT
            # 长程导弹次之
            elif (distance <= obs.get('l_missile_range', 0.8) and 
                  obs.get('l_missile_left', 0) > 0):
                return self.ATTACK_LONG
        
        return self.ATTACK_NONE
    
    def _aggressive_attack_decision(self, obs, target, distance):
        """激进攻击决策"""
        # 优先短程导弹（更高命中率）
        if (distance <= obs.get('s_missile_range', 0.3) and 
            obs.get('s_missile_left', 0) > 0):
            return self.ATTACK_SHORT
        # 长程导弹
        elif (distance <= obs.get('l_missile_range', 0.8) and 
              obs.get('l_missile_left', 0) > 0):
            return self.ATTACK_LONG
        
        return self.ATTACK_NONE
    
    def _defensive_attack_decision(self, obs, enemies):
        """防御性攻击决策"""
        if not enemies:
            return self.ATTACK_NONE
        
        # 只攻击最近的威胁
        closest_enemy = min(
            [enemy for enemy in enemies if enemy['alive']],
            key=lambda e: self._distance_to_target(obs, e),
            default=None
        )
        
        if closest_enemy:
            distance = self._distance_to_target(obs, closest_enemy)
            
            # 只在安全距离内反击
            if distance < self.min_safe_distance * 1.5:
                if (distance <= obs.get('s_missile_range', 0.3) and 
                    obs.get('s_missile_left', 0) > 0):
                    return self.ATTACK_SHORT
                elif (distance <= obs.get('l_missile_range', 0.8) and 
                      obs.get('l_missile_left', 0) > 0):
                    return self.ATTACK_LONG
        
        return self.ATTACK_NONE
    
    def _get_formation_offset(self, obs, allies):
        """获取编队位置偏移"""
        # 根据UAV ID和角色确定编队位置
        if self.role == "leader" or self.agent_id == 0:
            return 0.0  # 长机居中
        else:
            # 僚机分布在长机两侧
            side = 1 if self.agent_id % 2 == 0 else -1
            return side * pi/6  # ±30度偏移
    
    def _calculate_enemy_center(self, enemies):
        """计算敌人中心位置"""
        alive_enemies = [enemy for enemy in enemies if enemy['alive']]
        if not alive_enemies:
            return (0.0, 0.0)
        
        center_x = sum(enemy['pos'][0] for enemy in alive_enemies) / len(alive_enemies)
        center_y = sum(enemy['pos'][1] for enemy in alive_enemies) / len(alive_enemies)
        return (center_x, center_y)
    
    def _get_enemies_in_sector(self, obs, enemies, sector_start, sector_end):
        """获取指定扇区内的敌人"""
        sector_enemies = []
        
        for enemy in enemies:
            if not enemy['alive']:
                continue
            
            # 计算敌人相对于自己的角度
            dx = enemy['pos'][0] - obs['pos'][0]
            dy = enemy['pos'][1] - obs['pos'][1]
            angle = atan2(dy, dx)
            
            # 标准化角度到 [0, 2π]
            if angle < 0:
                angle += 2 * pi
            
            # 检查是否在扇区内
            if sector_start <= angle <= sector_end:
                sector_enemies.append(enemy)
        
        return sector_enemies
    
    def _calculate_threat_vector(self, obs, enemies):
        """计算威胁矢量方向"""
        if not enemies:
            return None
        
        threat_x = 0.0
        threat_y = 0.0
        total_threat = 0.0
        
        for enemy in enemies:
            if not enemy['alive']:
                continue
            
            distance = self._distance_to_target(obs, enemy)
            if distance > 0:
                # 威胁强度与距离成反比
                threat_weight = 1.0 / distance
                
                # 威胁方向矢量
                dx = enemy['pos'][0] - obs['pos'][0]
                dy = enemy['pos'][1] - obs['pos'][1]
                
                threat_x += (dx / distance) * threat_weight
                threat_y += (dy / distance) * threat_weight
                total_threat += threat_weight
        
        if total_threat > 0:
            # 平均威胁方向
            threat_x /= total_threat
            threat_y /= total_threat
            return atan2(threat_y, threat_x)
        
        return None
    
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
            'name': f'红方假想敌{self.agent_id}',
            'type': 'RedAggressor',
            'role': self.role,
            'current_phase': self.current_phase,
            'team_id': self.team_id
        }


class RedFormationLeader(RedAggressorAgent):
    """红方编队长机 - 指挥整体战术"""
    
    def __init__(self, agent_id, team_id):
        super().__init__(agent_id, team_id, role="leader")
        self.formation_duration = 10  # 长机的编队阶段更长
        
    def get_agent_info(self):
        info = super().get_agent_info()
        info['name'] = f'红方编队长机{self.agent_id}'
        return info


class RedScout(RedAggressorAgent):
    """红方侦察机 - 前出侦察和长程打击"""
    
    def __init__(self, agent_id, team_id):
        super().__init__(agent_id, team_id, role="scout")
        self.formation_duration = 5  # 侦察机更快分散
        self.aggressive_range = 0.9  # 更大的活动范围
        
    def get_agent_info(self):
        info = super().get_agent_info()
        info['name'] = f'红方侦察机{self.agent_id}'
        return info


class RedSupport(RedAggressorAgent):
    """红方支援机 - 提供火力支援和掩护"""
    
    def __init__(self, agent_id, team_id):
        super().__init__(agent_id, team_id, role="support")
        self.preferred_attack_range = 0.6  # 更远的攻击距离
        self.min_safe_distance = 0.3  # 更保守的安全距离
        
    def get_agent_info(self):
        info = super().get_agent_info()
        info['name'] = f'红方支援机{self.agent_id}'
        return info
