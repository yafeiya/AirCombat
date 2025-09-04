
import numpy as np
from math import cos, sin, tan, pi, atan2, acos
from random import random, uniform, randint
from gymnasium import spaces


# 4DoF UAV model with enhanced action space
class UAVModel(object):
    def __init__(self, args):
        super(UAVModel, self).__init__()
        # 无人机的标识
        self.id = None
        self.enemy = None
        self.uav_type = getattr(args, 'agent_type', 'default')  # UAV类型
        self.size = 0.02
        self.color = None
        # 无人机的状态
        self.pos = np.zeros(2)
        self.speed = 0  # 速度标量
        self.vel = None  # 速度矢量
        self.yaw = 0  # 偏航角，0为x轴正方向，逆时针为正，(-pi, pi)
        self.roll = 0  # 横滚角, 顺时针为正
        # 无人机飞行约束
        self.speed_max = args.speed_max
        self.speed_min = args.speed_min
        self.roll_max = args.roll_max
        self.roll_min = args.roll_min
        # 无人机对抗相关
        self.being_attacked = False
        self.death = False
        # 无人机的感知范围和攻击范围
        self.detect_range = args.detect_range
        self.attack_range = args.attack_range
        self.attack_angle = args.attack_angle
        
        # 新增：武器系统
        self.l_missile_left = getattr(args, 'l_missile_num', 4)  # 长程导弹数量
        self.s_missile_left = getattr(args, 's_missile_num', 8)  # 短程导弹数量
        self.l_missile_range = getattr(args, 'l_missile_range', 0.8)  # 长程导弹射程
        self.s_missile_range = getattr(args, 's_missile_range', 0.3)  # 短程导弹射程
        
        # 新增：离散动作空间常量
        self.COURSE_NUM = 16  # 16个航向选择
        self.ATTACK_NONE = 0  # 不攻击
        self.ATTACK_LONG = 1  # 长程导弹攻击
        self.ATTACK_SHORT = 2  # 短程导弹攻击
        self.ATTACK_NUM = 3   # 攻击选项数量
        self.TOTAL_ACTIONS = self.COURSE_NUM * self.ATTACK_NUM  # 总动作数：48


class Battle(object):
    """为避免神经网络输入数值过大，采用等比例缩小模型"""

    def __init__(self, args):
        super(Battle, self).__init__()
        self.args = args
        self.dt = 1  # simulation interval，1 second
        self.t = 0
        self.render_geoms = None
        self.render_geoms_xform = None
        
        # 攻击效果可视化
        self.attack_lines = []  # 存储当前活跃的攻击线
        self.attack_line_duration = getattr(args, 'attack_line_duration', 30)  # 攻击线显示持续时间(步数)
        
        # 击毁通知系统
        self.kill_notifications = []  # 存储击毁通知
        self.kill_notification_duration = 60  # 击毁通知显示时间(步数)
        self.max_kill_notifications = 3  # 最大显示3条击毁通知
        
        # 胜负通知系统
        self.winner_notification = None  # 存储胜者通知
        self.simulation_ended = False  # 仿真是否结束
        
        # 累计奖励跟踪
        self.r_cumulative_rewards = [0.0] * args.num_RUAVs
        self.b_cumulative_rewards = [0.0] * args.num_BUAVs
        self.num_UAVs = args.num_RUAVs + args.num_BUAVs
        self.num_RUAVs = args.num_RUAVs
        self.num_BUAVs = args.num_BUAVs
        self.UAVs = [UAVModel(args) for _ in range(self.num_UAVs)]
        self.RUAVs = []
        self.BUAVs = []
        for i, UAV in enumerate(self.UAVs):
            UAV.id = i
            if i < args.num_RUAVs:
                UAV.enemy = False
                UAV.color = np.array([1, 0, 0])  # 红方：红色
                UAV.original_color = (1, 0, 0)   # 保存原始颜色，防止意外修改
                self.RUAVs.append(UAV)
            else:
                UAV.enemy = True
                UAV.color = np.array([0, 0, 1])  # 蓝方：蓝色
                UAV.original_color = (0, 0, 1)   # 保存原始颜色，防止意外修改
                self.BUAVs.append(UAV)
        self.viewer = None
        # 动作空间配置
        self.COURSE_NUM = 16  # 16个航向选择
        self.ATTACK_NUM = 3   # 3个攻击选项：不攻击、长程导弹、短程导弹
        self.TOTAL_ACTIONS = self.COURSE_NUM * self.ATTACK_NUM  # 总动作数：48
        
        self.reset()
        # 修改为离散动作空间
        self.r_action_spaces = [spaces.Discrete(self.TOTAL_ACTIONS) for _ in range(self.num_RUAVs)]
        self.b_action_spaces = [spaces.Discrete(self.TOTAL_ACTIONS) for _ in range(self.num_BUAVs)]
        r_obs_n, b_obs_n = self.get_obs()
        self.r_obs_spaces = [spaces.Box(low=-np.inf, high=+np.inf, shape=obs.shape, dtype=np.float32) for obs in
                             r_obs_n]
        self.b_obs_spaces = [spaces.Box(low=-np.inf, high=+np.inf, shape=obs.shape, dtype=np.float32) for obs in
                             b_obs_n]

    def reset(self):
        self.t = 0
        self.current_step = 0
        # reset render
        self.render_geoms = None
        self.render_geoms_xform = None
        # 清空攻击线
        self.attack_lines = []
        # 重置累计奖励
        self.r_cumulative_rewards = [0.0] * self.num_RUAVs
        self.b_cumulative_rewards = [0.0] * self.num_BUAVs
        # 重置仿真结束状态
        self.simulation_ended = False
        self.winner_notification = None
        random_side = randint(0, 1)
        for i, UAV in enumerate(self.UAVs):
            UAV.being_attacked = False
            UAV.death = False
            if not UAV.enemy:
                interval = 2.0 / (self.num_RUAVs + 1)
                UAV.pos = np.array([random_side*1.8-0.9, 1 - (i+1)*interval])
                UAV.speed = random() * (UAV.speed_max - UAV.speed_min) + UAV.speed_min
                UAV.yaw = pi * random_side
                UAV.vel = UAV.speed * np.array([cos(UAV.yaw), sin(UAV.yaw)])
                UAV.roll = random() * (UAV.roll_max - UAV.roll_min) + UAV.roll_min
            else:
                interval = 2.0 / (self.num_BUAVs + 1)
                UAV.pos = np.array([(1 - random_side) * 1.8 - 0.9, 1 - (i - self.num_RUAVs + 1) * interval])
                UAV.speed = random() * (UAV.speed_max - UAV.speed_min) + UAV.speed_min
                UAV.yaw = pi * (1-random_side)
                UAV.vel = UAV.speed * np.array([cos(UAV.yaw), sin(UAV.yaw)])
                UAV.roll = random() * (UAV.roll_max - UAV.roll_min) + UAV.roll_min

    def step(self, r_actions, b_actions):
        """
        处理新的离散动作空间
        每个动作是一个整数，编码了航向和攻击决策
        """
        # 更新步数计数
        self.current_step = getattr(self, 'current_step', 0) + 1
        
        # 清理过期的攻击线
        self.attack_lines = [line for line in self.attack_lines 
                           if (self.current_step - line['step_created']) < line['duration']]
        
        actions = r_actions + b_actions
        
        # 处理每个UAV的动作
        for UAV, action in zip(self.UAVs, actions):
            if UAV.death: 
                continue
                
            # 解码动作：action = course_idx * ATTACK_NUM + attack_idx
            course_idx = action // self.ATTACK_NUM
            attack_idx = action % self.ATTACK_NUM
            
            # 1. 处理航向控制
            target_yaw = (course_idx * 2 * pi / self.COURSE_NUM) - pi  # 映射到[-π, π]
            
            # 计算转向角度差
            yaw_diff = target_yaw - UAV.yaw
            # 处理角度环绕
            if yaw_diff > pi:
                yaw_diff -= 2 * pi
            elif yaw_diff < -pi:
                yaw_diff += 2 * pi
            
            # 限制转向速度（类似于原来的roll控制）
            max_turn_rate = pi / 12 * self.dt  # 最大转向速率
            yaw_change = np.clip(yaw_diff, -max_turn_rate, max_turn_rate)
            UAV.yaw += yaw_change
            UAV.yaw = atan2(sin(UAV.yaw), cos(UAV.yaw))  # 规范化到[-π, π]
            
            # 2. 处理速度控制（简化为固定速度）
            UAV.speed = (UAV.speed_max + UAV.speed_min) / 2  # 保持中等速度
            
            # 3. 更新位置与边界规避
            UAV.vel = UAV.speed * np.array([cos(UAV.yaw), sin(UAV.yaw)])
            
            # 预测下一步位置
            next_pos = UAV.pos + UAV.vel * self.dt
            
            # 边界规避逻辑
            boundary_margin = 0.1  # 边界缓冲区
            boundary_limit = 0.98 - boundary_margin
            
            # 检查是否接近边界
            need_boundary_avoidance = False
            avoidance_yaw = UAV.yaw
            
            # X边界检查
            if next_pos[0] > boundary_limit:  # 右边界
                need_boundary_avoidance = True
                # 转向左侧（西向）
                if UAV.yaw < pi/2 and UAV.yaw > -pi/2:  # 当前朝东
                    avoidance_yaw = pi - UAV.yaw  # 反射角度
                else:
                    avoidance_yaw = pi/2  # 朝北
            elif next_pos[0] < -boundary_limit:  # 左边界
                need_boundary_avoidance = True
                # 转向右侧（东向）
                if UAV.yaw > pi/2 or UAV.yaw < -pi/2:  # 当前朝西
                    avoidance_yaw = -pi - UAV.yaw  # 反射角度
                else:
                    avoidance_yaw = -pi/2  # 朝南
            
            # Y边界检查
            if next_pos[1] > boundary_limit:  # 上边界
                need_boundary_avoidance = True
                # 转向下方（南向）
                if UAV.yaw > 0:  # 当前朝北
                    avoidance_yaw = -UAV.yaw  # 反射角度
                else:
                    avoidance_yaw = -pi/2  # 朝南
            elif next_pos[1] < -boundary_limit:  # 下边界
                need_boundary_avoidance = True
                # 转向上方（北向）
                if UAV.yaw < 0:  # 当前朝南
                    avoidance_yaw = -UAV.yaw  # 反射角度
                else:
                    avoidance_yaw = pi/2  # 朝北
            
            # 特殊处理四个角落
            corner_distance = 0.15
            center_point = np.array([0.0, 0.0])
            
            # 检查是否在角落区域
            corners = [
                np.array([-boundary_limit, -boundary_limit]),  # 左下
                np.array([boundary_limit, -boundary_limit]),   # 右下
                np.array([boundary_limit, boundary_limit]),    # 右上
                np.array([-boundary_limit, boundary_limit])    # 左上
            ]
            
            for corner in corners:
                if np.linalg.norm(next_pos - corner) < corner_distance:
                    need_boundary_avoidance = True
                    # 朝向中心点
                    to_center = center_point - UAV.pos
                    avoidance_yaw = atan2(to_center[1], to_center[0])
                    break
            
            # 应用边界规避
            if need_boundary_avoidance:
                UAV.yaw = atan2(sin(avoidance_yaw), cos(avoidance_yaw))  # 规范化
            UAV.vel = UAV.speed * np.array([cos(UAV.yaw), sin(UAV.yaw)])
            
            # 更新位置
            UAV.pos += UAV.vel * self.dt
            UAV.pos = UAV.pos.clip(-0.98, 0.98)
            
            # 4. 处理攻击动作（将在奖励计算中处理）
            UAV.current_attack_action = attack_idx
        
        # 计算奖励（包含攻击处理）
        r_reward_n, b_reward_n = self.get_reward()
        r_dones, b_dones = self.get_done()
        terminate = self.get_terminate()
        return r_reward_n, b_reward_n, r_dones, b_dones, terminate

    def get_obs(self):
        r_obs_n = []
        b_obs_n = []
        for i in range(self.num_RUAVs):
            own_feat = np.zeros((7,), dtype=np.float32)
            ally_feats = np.zeros((self.num_RUAVs - 1, 5), dtype=np.float32)
            adv_feats = np.zeros((self.num_BUAVs, 6), dtype=np.float32)
            ally_alive_mask = np.zeros((self.num_RUAVs - 1,), dtype=np.float32)
            adv_alive_mask = np.zeros((self.num_BUAVs,), dtype=np.float32)
            own = self.RUAVs[i]
            if not own.death:
                own_feat[0:2] = own.pos
                own_feat[2:4] = own.vel
                own_feat[4] = own.speed
                own_feat[5] = own.yaw
                own_feat[6] = own.roll
                ally_idx = 0
                for ally in self.RUAVs:
                    if ally is own: continue
                    if not ally.death:
                        relative_pos = ally.pos - own.pos
                        distance = np.linalg.norm(relative_pos)
                        ally_feats[ally_idx, 0:2] = relative_pos
                        ally_feats[ally_idx, 2] = distance
                        ally_feats[ally_idx, 3] = ally.yaw - own.yaw
                        ally_feats[ally_idx, 4] = ally.roll
                        ally_alive_mask[ally_idx] = 1
                    else:
                        ally_alive_mask[ally_idx] = 0
                    ally_idx += 1
                for adv_idx, adv in enumerate(self.BUAVs):
                    if not adv.death:
                        relative_pos = adv.pos - own.pos
                        distance = np.linalg.norm(relative_pos)
                        adv_feats[adv_idx, 0:2] = relative_pos
                        adv_feats[adv_idx, 2] = distance
                        adv_feats[adv_idx, 3] = atan2(relative_pos[1], relative_pos[0])
                        adv_feats[adv_idx, 4] = adv.yaw - own.yaw
                        adv_feats[adv_idx, 5] = adv.roll
                        adv_alive_mask[adv_idx] = 1
                    else:
                        adv_alive_mask[adv_idx] = 0
            r_obs = np.concatenate([
                own_feat.flatten(),
                ally_feats.flatten(),
                adv_feats.flatten(),
                ally_alive_mask.flatten(),
                adv_alive_mask.flatten()
            ])
            r_obs_n.append(r_obs)
        for i in range(self.num_BUAVs):
            own_feat = np.zeros((7,), dtype=np.float32)
            ally_feats = np.zeros((self.num_BUAVs - 1, 5), dtype=np.float32)
            adv_feats = np.zeros((self.num_RUAVs, 6), dtype=np.float32)
            ally_alive_mask = np.zeros((self.num_BUAVs - 1,), dtype=np.float32)
            adv_alive_mask = np.zeros((self.num_RUAVs,), dtype=np.float32)
            own = self.BUAVs[i]
            if not own.death:
                own_feat[0:2] = own.pos
                own_feat[2:4] = own.vel
                own_feat[4] = own.speed
                own_feat[5] = own.yaw
                own_feat[6] = own.roll
                ally_idx = 0
                for ally in self.BUAVs:
                    if ally is own: continue
                    if not ally.death:
                        relative_pos = ally.pos - own.pos
                        distance = np.linalg.norm(relative_pos)
                        ally_feats[ally_idx, 0:2] = relative_pos
                        ally_feats[ally_idx, 2] = distance
                        ally_feats[ally_idx, 3] = ally.yaw - own.yaw
                        ally_feats[ally_idx, 4] = ally.roll
                        ally_alive_mask[ally_idx] = 1
                    else:
                        ally_alive_mask[ally_idx] = 0
                    ally_idx += 1
                for adv_idx, adv in enumerate(self.RUAVs):
                    if not adv.death:
                        relative_pos = adv.pos - own.pos
                        distance = np.linalg.norm(relative_pos)
                        adv_feats[adv_idx, 0:2] = relative_pos
                        adv_feats[adv_idx, 2] = distance
                        adv_feats[adv_idx, 3] = atan2(relative_pos[1], relative_pos[0])
                        adv_feats[adv_idx, 4] = adv.yaw - own.yaw
                        adv_feats[adv_idx, 5] = adv.roll
                        adv_alive_mask[adv_idx] = 1
                    else:
                        adv_alive_mask[adv_idx] = 0
            b_obs = np.concatenate([
                own_feat.flatten(),
                ally_feats.flatten(),
                adv_feats.flatten(),
                ally_alive_mask.flatten(),
                adv_alive_mask.flatten()
            ])
            b_obs_n.append(b_obs)
        return np.stack(r_obs_n), np.stack(b_obs_n)

    def get_reward(self):
        """增强的奖励函数，支持多种武器类型和精确射程检查"""
        # 不同武器的命中概率
        l_missile_hit_prob = 0.8  # 长程导弹命中率
        s_missile_hit_prob = 0.9  # 短程导弹命中率
        
        r_launch_attack = [False] * self.num_RUAVs
        b_launch_attack = [False] * self.num_BUAVs
        r_reward_n = np.zeros((self.num_RUAVs,), dtype=np.float32)
        b_reward_n = np.zeros((self.num_BUAVs,), dtype=np.float32)
        
        # 记录攻击事件
        attack_events = []
        
        # 处理蓝方对红方的攻击
        for adv_idx, BUAV in enumerate(self.BUAVs):
            if BUAV.death: 
                continue
                
            attack_action = getattr(BUAV, 'current_attack_action', 0)
            
            for ally_idx, RUAV in enumerate(self.RUAVs):
                if RUAV.death: 
                    continue
                    
                relative_pos = RUAV.pos - BUAV.pos
                distance = np.linalg.norm(relative_pos)
                attack_angle = acos(np.clip(relative_pos.dot(BUAV.vel) / (BUAV.speed * distance), -1, 1))
                
                # 检查是否可以攻击
                can_attack = False
                hit_prob = 0.0
                reward_hit = 0.0
                reward_miss = 0.0
                
                if attack_action == 1 and BUAV.l_missile_left > 0:  # 长程导弹攻击
                    # 检查是否在射程和攻击角度内
                    if attack_angle < BUAV.attack_angle and distance <= BUAV.l_missile_range:
                        can_attack = True
                        hit_prob = l_missile_hit_prob
                        reward_hit = 8.0  # 长程导弹击中奖励更高
                        reward_miss = 0.3
                        weapon_type = "long_missile"
                        # 消耗导弹
                        BUAV.l_missile_left -= 1
                        
                elif attack_action == 2 and BUAV.s_missile_left > 0:  # 短程导弹攻击
                    # 检查是否在射程和攻击角度内
                    if attack_angle < BUAV.attack_angle and distance <= BUAV.s_missile_range:
                        can_attack = True
                        hit_prob = s_missile_hit_prob
                        reward_hit = 6.0  # 短程导弹击中奖励
                        reward_miss = 0.4
                        weapon_type = "short_missile"
                        # 消耗导弹
                        BUAV.s_missile_left -= 1
                
                # 执行攻击
                if can_attack and (not RUAV.being_attacked) and (not b_launch_attack[adv_idx]):
                    hit = random() < hit_prob
                    RUAV.being_attacked = hit
                    if hit:
                        RUAV.attacker_id = BUAV.id  # 记录攻击者ID
                    
                    # 记录攻击事件
                    attack_events.append({
                        'attacker': f"blue_{adv_idx}",
                        'target': f"red_{ally_idx}",
                        'weapon': weapon_type,
                        'distance': distance,
                        'hit': hit,
                        'attack_angle': attack_angle * 180 / pi
                    })
                    
                    # 添加攻击线可视化
                    attack_line = {
                        'start_pos': BUAV.pos.copy(),
                        'end_pos': RUAV.pos.copy(),
                        'weapon_type': weapon_type,
                        'hit': hit,
                        'attacker_team': 'blue',
                        'duration': self.attack_line_duration,
                        'step_created': getattr(self, 'current_step', 0)
                    }
                    self.attack_lines.append(attack_line)
                    
                    if hit:
                        b_reward_n[adv_idx] += reward_hit
                        print(f"🎯 蓝方UAV{adv_idx} 用{weapon_type}击中红方UAV{ally_idx}!")
                    else:
                        b_reward_n[adv_idx] += reward_miss
                        print(f"💥 蓝方UAV{adv_idx} 用{weapon_type}攻击红方UAV{ally_idx}但未命中")
                    
                    r_reward_n[ally_idx] -= 0.1  # 被攻击惩罚
                    b_launch_attack[adv_idx] = True
                
                # 无效攻击惩罚（导弹用完或距离不够）
                elif attack_action > 0:
                    b_reward_n[adv_idx] -= 0.1  # 无效攻击惩罚
                    if attack_action == 1 and BUAV.l_missile_left == 0:
                        print(f"⚠️ 蓝方UAV{adv_idx} 长程导弹已用完!")
                    elif attack_action == 2 and BUAV.s_missile_left == 0:
                        print(f"⚠️ 蓝方UAV{adv_idx} 短程导弹已用完!")
                    elif distance > (BUAV.l_missile_range if attack_action == 1 else BUAV.s_missile_range):
                        print(f"⚠️ 蓝方UAV{adv_idx} 攻击距离过远 ({distance:.3f})")
        
        # 处理红方对蓝方的攻击（对称逻辑）
        for ally_idx, RUAV in enumerate(self.RUAVs):
            if RUAV.death: 
                continue
                
            attack_action = getattr(RUAV, 'current_attack_action', 0)
            
            for adv_idx, BUAV in enumerate(self.BUAVs):
                if BUAV.death: 
                    continue
                    
                relative_pos = BUAV.pos - RUAV.pos
                distance = np.linalg.norm(relative_pos)
                attack_angle = acos(np.clip(relative_pos.dot(RUAV.vel) / (RUAV.speed * distance), -1, 1))
                
                can_attack = False
                hit_prob = 0.0
                reward_hit = 0.0
                reward_miss = 0.0
                
                if attack_action == 1 and RUAV.l_missile_left > 0:  # 长程导弹攻击
                    if attack_angle < RUAV.attack_angle and distance < RUAV.l_missile_range:
                        can_attack = True
                        hit_prob = l_missile_hit_prob
                        reward_hit = 8.0
                        reward_miss = 0.3
                        weapon_type = "long_missile"
                        RUAV.l_missile_left -= 1
                        
                elif attack_action == 2 and RUAV.s_missile_left > 0:  # 短程导弹攻击
                    if attack_angle < RUAV.attack_angle and distance < RUAV.s_missile_range:
                        can_attack = True
                        hit_prob = s_missile_hit_prob
                        reward_hit = 6.0
                        reward_miss = 0.4
                        weapon_type = "short_missile"
                        RUAV.s_missile_left -= 1
                
                if can_attack and (not BUAV.being_attacked) and (not r_launch_attack[ally_idx]):
                    hit = random() < hit_prob
                    BUAV.being_attacked = hit
                    if hit:
                        BUAV.attacker_id = RUAV.id  # 记录攻击者ID
                    
                    # 添加红方攻击线可视化
                    attack_line = {
                        'start_pos': RUAV.pos.copy(),
                        'end_pos': BUAV.pos.copy(),
                        'weapon_type': weapon_type,
                        'hit': hit,
                        'attacker_team': 'red',
                        'duration': self.attack_line_duration,
                        'step_created': getattr(self, 'current_step', 0)
                    }
                    self.attack_lines.append(attack_line)
                    
                    if hit:
                        r_reward_n[ally_idx] += reward_hit
                        print(f"🎯 红方UAV{ally_idx} 用{weapon_type}击中蓝方UAV{adv_idx}!")
                    else:
                        r_reward_n[ally_idx] += reward_miss
                        print(f"💥 红方UAV{ally_idx} 用{weapon_type}攻击蓝方UAV{adv_idx}但未命中")
                    
                    b_reward_n[adv_idx] -= 0.1
                    r_launch_attack[ally_idx] = True
                
                elif attack_action > 0:
                    r_reward_n[ally_idx] -= 0.1  # 无效攻击惩罚
                
                # 碰撞检测
                if distance < RUAV.size + BUAV.size + 0.02:
                    b_reward_n[adv_idx] -= 0.1
                    r_reward_n[ally_idx] -= 0.1
        
        # 存活奖励和移动成本
        r_reward_n -= 0.003  # 降低移动成本
        b_reward_n -= 0.003
        
        # 更新累计奖励
        for i in range(self.num_RUAVs):
            self.r_cumulative_rewards[i] += r_reward_n[i]
        for i in range(self.num_BUAVs):
            self.b_cumulative_rewards[i] += b_reward_n[i]
        
        self.clear_death()
        return r_reward_n, b_reward_n

    def get_done(self):
        r_alive = np.array([UAV.being_attacked for UAV in self.RUAVs], dtype=np.float32)
        b_alive = np.array([UAV.being_attacked for UAV in self.BUAVs], dtype=np.float32)
        return r_alive, b_alive

    def get_terminate(self):
        r_alive = [not UAV.death for UAV in self.RUAVs]
        b_alive = [not UAV.death for UAV in self.BUAVs]
        
        # 检查是否有队伍全军覆没
        if not any(r_alive):  # 红方全军覆没，蓝方胜利
            if not self.simulation_ended:
                self.simulation_ended = True
                self.winner_notification = {
                    'winner': 'blue',
                    'text': 'BLUE WIN!',
                    'color': (0.2, 0.2, 1.0, 1.0)
                }
                print("🏆 蓝方胜利！（红方全军覆没）")
            return True
        elif not any(b_alive):  # 蓝方全军覆没，红方胜利
            if not self.simulation_ended:
                self.simulation_ended = True
                self.winner_notification = {
                    'winner': 'red', 
                    'text': 'RED WIN!',
                    'color': (1.0, 0.2, 0.2, 1.0)
                }
                print("🏆 红方胜利！（蓝方全军覆没）")
            return True
        
        # 检查双方是否都没有弹药剩余
        r_total_ammo = sum(uav.l_missile_left + uav.s_missile_left for uav in self.RUAVs if not uav.death)
        b_total_ammo = sum(uav.l_missile_left + uav.s_missile_left for uav in self.BUAVs if not uav.death)
        
        if r_total_ammo == 0 and b_total_ammo == 0:
            if not self.simulation_ended:
                self.simulation_ended = True
                
                # 计算双方累计奖励来判定胜负
                r_total_reward = sum(self.r_cumulative_rewards)
                b_total_reward = sum(self.b_cumulative_rewards)
                
                print(f"🎯 双方弹药耗尽！红方累计奖励: {r_total_reward:.2f}, 蓝方累计奖励: {b_total_reward:.2f}")
                
                if r_total_reward > b_total_reward:
                    self.winner_notification = {
                        'winner': 'red',
                        'text': 'RED WIN!',
                        'color': (1.0, 0.2, 0.2, 1.0)
                    }
                    print("🏆 红方胜利！（奖励更高）")
                elif b_total_reward > r_total_reward:
                    self.winner_notification = {
                        'winner': 'blue',
                        'text': 'BLUE WIN!',
                        'color': (0.2, 0.2, 1.0, 1.0)
                    }
                    print("🏆 蓝方胜利！（奖励更高）")
                else:
                    self.winner_notification = {
                        'winner': 'draw',
                        'text': 'DRAW!',
                        'color': (0.5, 0.5, 0.5, 1.0)
                    }
                    print("🤝 平局！（奖励相等）")
            return True
        
        return False

    def clear_death(self):
        for UAV in self.UAVs:
            if UAV.being_attacked and not UAV.death:
                # UAV被击毁，创建击毁通知
                attacker_id = getattr(UAV, 'attacker_id', None)
                if attacker_id is not None:
                    # 限制通知数量，新通知覆盖旧通知
                    if len(self.kill_notifications) >= self.max_kill_notifications:
                        # 移除最旧的通知（列表开头）
                        self.kill_notifications.pop(0)
                    
                    self.kill_notifications.append({
                        'killer_id': attacker_id,
                        'victim_id': UAV.id,
                        'killer_team': 'red' if attacker_id < self.num_RUAVs else 'blue',
                        'victim_team': 'red' if UAV.id < self.num_RUAVs else 'blue',
                        'remaining_time': self.kill_notification_duration,
                        'pos': UAV.pos.copy()  # 击毁位置
                    })
            UAV.death = UAV.being_attacked

    def render(self, mode='rgb_array'):
        from . import rendering
        if self.viewer is None:
            self.viewer = rendering.Viewer(800, 800)
        if self.render_geoms is None:
            self.render_geoms = []
            self.render_geoms_xform = []
            # 为每个UAV单独跟踪其几何对象
            self.uav_geom_mapping = []  # 存储每个UAV的几何对象索引范围
            
            for UAV in self.UAVs:
                uav_geoms_start = len(self.render_geoms)  # 记录这个UAV的几何对象开始索引
                
                xform = rendering.Transform()
                # 创建UAV主体几何对象
                for x in rendering.make_UAV(UAV.size, uav_type="default"):
                    # 使用UAV的原始颜色，确保颜色一致性
                    x.set_color(*UAV.original_color)
                    x.add_attr(xform)
                    self.render_geoms.append(x)
                    self.render_geoms_xform.append(xform)
                
                # render detect range (only for scout UAVs)
                if 'scout' in UAV.uav_type.lower():
                    circle = rendering.make_circle(radius=0.5*UAV.detect_range, filled=False)
                    # 探测圆圈使用半透明的UAV原始颜色
                    circle.set_color(*UAV.original_color, 0.2)  # 半透明
                    circle.add_attr(xform)
                    self.render_geoms.append(circle)
                    self.render_geoms_xform.append(xform)
                # render attack range
                sector = rendering.make_sector(radius=UAV.attack_range, theta=2*UAV.attack_angle)
                # 为攻击扇形添加特殊标识，防止颜色被覆盖
                sector._is_attack_sector = True
                sector._uav_enemy = UAV.enemy  # 保存UAV的敌我属性
                # 设置浅色攻击扇形，便于与UAV本体区分
                if UAV.enemy:  # 蓝方
                    sector.set_color(0.7, 0.8, 1.0, 0.3)  # 更浅的蓝色，与纯蓝色UAV形成对比
                else:  # 红方
                    sector.set_color(1.0, 0.7, 0.7, 0.3)  # 更浅的红色，与纯红色UAV形成对比
                sector.add_attr(xform)
                self.render_geoms.append(sector)
                self.render_geoms_xform.append(xform)               
                uav_geoms_end = len(self.render_geoms)  # 记录这个UAV的几何对象结束索引
                self.uav_geom_mapping.append((uav_geoms_start, uav_geoms_end))  # 存储索引范围
            self.viewer.geoms = []
            for geom in self.render_geoms:
                self.viewer.add_geom(geom)
        results = []
        self.viewer.set_bounds(-1, +1, -1, +1)
        for i, UAV in enumerate(self.UAVs):
            # 使用精确的几何对象映射，避免索引错误
            geom_start, geom_end = self.uav_geom_mapping[i]
            
            for geom_idx in range(geom_start, geom_end):
                if UAV.death:
                    # 将阵亡UAV移到屏幕外，完全隐藏
                    self.render_geoms_xform[geom_idx].set_translation(-100, -100)
                    # 设置为半透明灰色，但不影响其他UAV
                    geom = self.render_geoms[geom_idx]
                    if hasattr(geom, 'set_color') and not (hasattr(geom, '_is_attack_sector') and geom._is_attack_sector):
                        geom.set_color(0.5, 0.5, 0.5, 0.2)  # 半透明灰色
                else:
                    # 存活UAV正常显示
                    self.render_geoms_xform[geom_idx].set_translation(*UAV.pos)
                    self.render_geoms_xform[geom_idx].set_rotation(UAV.yaw)
                    # 恢复正常颜色，但跳过攻击扇形
                    geom = self.render_geoms[geom_idx]
                    if hasattr(geom, 'set_color'):
                        # 如果是攻击扇形，保持其自定义颜色
                        if hasattr(geom, '_is_attack_sector') and geom._is_attack_sector:
                            # 重新应用攻击扇形的自定义颜色
                            if geom._uav_enemy:  # 蓝方
                                geom.set_color(0.7, 0.8, 1.0, 0.3)
                            else:  # 红方
                                geom.set_color(1.0, 0.7, 0.7, 0.3)
                        else:
                            # 其他几何体使用UAV的原始颜色，确保颜色不被污染
                            geom.set_color(*UAV.original_color)
        
        # 绘制攻击线
        self._render_attack_lines()
        
        # 绘制击毁通知
        self._render_kill_notifications()
        
        # 绘制胜者通知
        self._render_winner_notification()
        
        # 绘制弹药状态
        self._render_ammo_status()
        
        results.append(self.viewer.render(return_rgb_array=mode == 'rgb_array'))
        
        # 如果仿真结束，保持窗口打开等待用户关闭
        if self.simulation_ended and mode != 'rgb_array':
            self._wait_for_user_close()
        
        return results
    
    def _render_attack_lines(self):
        """渲染攻击线"""
        from . import rendering
        
        for attack_line in self.attack_lines:
            # 计算攻击线的剩余显示时间
            remaining_time = attack_line['duration'] - (self.current_step - attack_line['step_created'])
            if remaining_time <= 0:
                continue
            
            # 根据剩余时间计算透明度
            alpha = remaining_time / attack_line['duration']
            
            # 根据攻击方和武器类型选择颜色和线型
            if attack_line['attacker_team'] == 'red':
                # 红方攻击
                if attack_line['weapon_type'] == 'long_missile':
                    color = (1.0, 0.0, 0.0, alpha)  # 红色 - 远程导弹
                    line_style = 'solid'  # 实线
                else:
                    color = (1.0, 0.0, 0.0, alpha)  # 红色 - 短程导弹  
                    line_style = 'dashed'  # 虚线
            else:
                # 蓝方攻击
                if attack_line['weapon_type'] == 'long_missile':
                    color = (0.0, 0.0, 1.0, alpha)  # 蓝色 - 远程导弹
                    line_style = 'solid'  # 实线
                else:
                    color = (0.0, 0.0, 1.0, alpha)  # 蓝色 - 短程导弹
                    line_style = 'dashed'  # 虚线
            
            # 设置线宽
            linewidth = 3 if attack_line['hit'] else 2
            
            # 创建攻击线
            start_pos = attack_line['start_pos']
            end_pos = attack_line['end_pos']
            
            line = rendering.Line(start_pos, end_pos)
            line.set_color(*color[:3])  # pyglet可能不支持alpha，先用RGB
            if hasattr(line, 'set_linewidth'):
                line.set_linewidth(linewidth)
            if hasattr(line, 'set_linestyle'):
                line.set_linestyle(line_style)
            
            # 添加到一次性几何对象中
            self.viewer.add_onetime(line)

    def _render_kill_notifications(self):
        """渲染击毁通知"""
        from . import rendering
        
        # 更新击毁通知状态（减少剩余时间，但不自动删除）
        for notification in self.kill_notifications:
            if notification['remaining_time'] > 0:
                notification['remaining_time'] -= 1
        
        # 渲染每个击毁通知
        for i, notification in enumerate(self.kill_notifications):
            
            # 计算透明度（随时间衰减）
            alpha = notification['remaining_time'] / self.kill_notification_duration
            
            # 确定通知颜色（根据击杀者的队伍）
            if notification['killer_team'] == 'Red':
                text_color = (1.0, 0.2, 0.2, alpha)  # 红色
            else:
                text_color = (0.2, 0.2, 1.0, alpha)  # 蓝色
            
            # 计算显示位置（屏幕右上角，向下排列）
            screen_x = 0.6
            screen_y = 0.8 - i * 0.08
            
            # 创建通知文本 - 包含具体的UAV编号
            killer_uav_index = notification['killer_id'] if notification['killer_team'] == 'red' else notification['killer_id'] - self.num_RUAVs
            victim_uav_index = notification['victim_id'] if notification['victim_team'] == 'red' else notification['victim_id'] - self.num_RUAVs
            kill_text = f"{notification['killer_team']} UAV{killer_uav_index} kill {notification['victim_team']} UAV{victim_uav_index}"
            
            # 计算像素坐标位置（屏幕右上角，向下排列）
            pixel_x = self.viewer.width - 300  # 距离右边界300像素
            pixel_y = self.viewer.height - 60 - i * 30  # 从顶部开始，每行间距30像素
            
            # 绘制背景框增强可读性
            try:
                # 先尝试绘制文本背景（白色半透明框）
                bg_width = 290
                bg_height = 25
                bg_rect = self.viewer.draw_polygon(
                    v=[(pixel_x-5, pixel_y-5), (pixel_x+bg_width, pixel_y-5), 
                       (pixel_x+bg_width, pixel_y+bg_height), (pixel_x-5, pixel_y+bg_height)],
                    filled=True,
                    color=(1.0, 1.0, 1.0, 0.8)  # 白色半透明背景
                )
                
                # 绘制边框
                border_rect = self.viewer.draw_polygon(
                    v=[(pixel_x-5, pixel_y-5), (pixel_x+bg_width, pixel_y-5), 
                       (pixel_x+bg_width, pixel_y+bg_height), (pixel_x-5, pixel_y+bg_height)],
                    filled=False,
                    color=(0.0, 0.0, 0.0)  # 黑色边框
                )
            except:
                pass  # 如果背景绘制失败，继续绘制文本
            
            # 绘制文本通知
            self.viewer.draw_text(
                text=kill_text,
                x=pixel_x,
                y=pixel_y + 10,  # 稍微下移以配合背景框
                font_size=14,    # 增大字体
                color=text_color
            )
            
            # 在控制台打印击毁信息
            if notification['remaining_time'] == self.kill_notification_duration - 1:  # 首次显示
                print(f"💀 {notification['killer_team']} UAV{killer_uav_index} kill {notification['victim_team']} UAV{victim_uav_index}")

    def _render_winner_notification(self):
        """渲染胜者通知"""
        if self.winner_notification is None:
            return
            
        # 在屏幕中央显示胜者通知
        center_x = self.viewer.width // 2
        center_y = self.viewer.height // 2
        
        # 绘制大的背景框
        bg_width = 300
        bg_height = 80
        try:
            # 绘制背景
            bg_rect = self.viewer.draw_polygon(
                v=[(center_x - bg_width//2, center_y - bg_height//2), 
                   (center_x + bg_width//2, center_y - bg_height//2),
                   (center_x + bg_width//2, center_y + bg_height//2), 
                   (center_x - bg_width//2, center_y + bg_height//2)],
                filled=True,
                color=(0.0, 0.0, 0.0, 0.8)  # 黑色半透明背景
            )
            
            # 绘制边框
            border_rect = self.viewer.draw_polygon(
                v=[(center_x - bg_width//2, center_y - bg_height//2), 
                   (center_x + bg_width//2, center_y - bg_height//2),
                   (center_x + bg_width//2, center_y + bg_height//2), 
                   (center_x - bg_width//2, center_y + bg_height//2)],
                filled=False,
                color=self.winner_notification['color'][:3]  # 胜者颜色边框
            )
        except:
            pass
        
        # 绘制胜者文本
        self.viewer.draw_text(
            text=self.winner_notification['text'],
            x=center_x - 60,  # 居中偏移
            y=center_y,
            font_size=24,     # 大字体
            color=self.winner_notification['color']
        )
    
    def _render_ammo_status(self):
        """渲染弹药状态显示"""
        if self.viewer is None:
            return
            
        # 计算双方总弹药数
        r_total_long = sum(uav.l_missile_left for uav in self.RUAVs if not uav.death)
        r_total_short = sum(uav.s_missile_left for uav in self.RUAVs if not uav.death)
        b_total_long = sum(uav.l_missile_left for uav in self.BUAVs if not uav.death)
        b_total_short = sum(uav.s_missile_left for uav in self.BUAVs if not uav.death)
        
        # 在屏幕左上角显示弹药状态
        ammo_text = f"红方弹药: L{r_total_long}/S{r_total_short}  蓝方弹药: L{b_total_long}/S{b_total_short}"
        
        # 计算像素坐标位置（屏幕左上角）
        pixel_x = 20
        pixel_y = self.viewer.height - 30
        
        # 绘制背景框
        try:
            bg_width = 400
            bg_height = 25
            # 背景框
            bg_rect = self.viewer.draw_polygon(
                v=[(pixel_x-5, pixel_y-5), (pixel_x+bg_width, pixel_y-5), 
                   (pixel_x+bg_width, pixel_y+bg_height), (pixel_x-5, pixel_y+bg_height)],
                filled=True,
                color=(0.0, 0.0, 0.0, 0.7)  # 黑色半透明背景
            )
            
            # 边框
            border_rect = self.viewer.draw_polygon(
                v=[(pixel_x-5, pixel_y-5), (pixel_x+bg_width, pixel_y-5), 
                   (pixel_x+bg_width, pixel_y+bg_height), (pixel_x-5, pixel_y+bg_height)],
                filled=False,
                color=(1.0, 1.0, 1.0)  # 白色边框
            )
        except:
            pass
        
        # 绘制弹药状态文本
        self.viewer.draw_text(
            text=ammo_text,
            x=pixel_x,
            y=pixel_y + 10,
            font_size=16,
            color=(1.0, 0.0, 0.0, 1.0)  # 红色文字
        )
        
        # 如果弹药即将耗尽，显示警告
        total_ammo = r_total_long + r_total_short + b_total_long + b_total_short
        if total_ammo <= 5 and total_ammo > 0:
            warning_text = "⚠️ 弹药即将耗尽！"
            self.viewer.draw_text(
                text=warning_text,
                x=pixel_x,
                y=pixel_y - 25,
                font_size=14,
                color=(1.0, 1.0, 0.0, 1.0)  # 黄色警告文字
            )
    
    def _wait_for_user_close(self):
        """仿真结束后等待用户关闭窗口"""
        import time
        
        if self.viewer is None or self.viewer.window is None:
            return
            
        print("🎮 仿真已结束，渲染窗口已暂停。请手动关闭窗口以退出。")
        
        try:
            # 设置窗口标题提示用户
            self.viewer.window.set_caption("仿真已结束 - 请手动关闭窗口")
            
            # 保持窗口打开，持续处理事件直到用户关闭
            while not self.viewer.window.has_exit:
                # 处理窗口事件（包括关闭事件）
                self.viewer.window.dispatch_events()
                
                # 继续渲染以保持显示
                self.viewer.window.clear()
                
                # 安全地切换到窗口上下文
                try:
                    self.viewer.window.switch_to()
                except:
                    # 如果切换失败，可能窗口已经被销毁
                    break
                
                # 重新绘制所有内容
                try:
                    self.viewer.transform.enable()
                    for geom in self.viewer.geoms:
                        geom.render()
                    for geom in self.viewer.onetime_geoms:
                        geom.render()
                    self.viewer.transform.disable()
                    
                    # 重新绘制攻击线、击毁通知和胜者通知
                    self._render_attack_lines()
                    self._render_kill_notifications()
                    self._render_winner_notification()
                    
                    self.viewer.window.flip()
                except:
                    # 如果渲染失败，可能窗口已经被销毁
                    break
                
                # 短暂休眠以减少CPU占用
                time.sleep(0.05)  # 20 FPS刷新率
                
        except Exception as e:
            print(f"⚠️ 窗口事件处理出错: {e}")
            # 作为备用方案，简单等待几秒钟
            print("🕐 备用方案：等待5秒后自动关闭...")
            time.sleep(5)

    def close(self):
        if self.viewer:
            self.viewer.close()
            self.viewer = None
