#!/usr/bin/env python3
"""
基础智能体接口类
参考MaCA项目设计
"""
import numpy as np
from abc import ABC, abstractmethod

class BaseAgent(ABC):
    """智能体基类"""
    
    def __init__(self, agent_id, team_id, uav_type="fighter"):
        self.agent_id = agent_id
        self.team_id = team_id  # 0: 红方, 1: 蓝方
        self.uav_type = uav_type
        self.name = f"{self.__class__.__name__}_{agent_id}"
        
        # 动作空间常量
        self.COURSE_NUM = 16
        self.ATTACK_NONE = 0
        self.ATTACK_LONG = 1
        self.ATTACK_SHORT = 2
        self.ATTACK_NUM = 3
        self.TOTAL_ACTIONS = self.COURSE_NUM * self.ATTACK_NUM
        
    @abstractmethod
    def get_action(self, obs, step_count):
        """
        根据观测获取动作
        
        Args:
            obs: 观测信息
            step_count: 当前步数
            
        Returns:
            int: 动作编码 (0-47)
        """
        pass
    
    def encode_action(self, course_idx, attack_idx):
        """编码动作"""
        return course_idx * self.ATTACK_NUM + attack_idx
    
    def decode_action(self, action):
        """解码动作"""
        course_idx = action // self.ATTACK_NUM
        attack_idx = action % self.ATTACK_NUM
        return course_idx, attack_idx
    
    def course_to_angle(self, course_idx):
        """将航向索引转换为角度（弧度）"""
        return (course_idx * 2 * np.pi / self.COURSE_NUM) - np.pi
    
    def angle_to_course(self, angle):
        """将角度转换为航向索引"""
        if angle < 0:
            angle += 2 * np.pi
        course_idx = int((angle / (2 * np.pi)) * self.COURSE_NUM) % self.COURSE_NUM
        return course_idx
    
    def get_agent_info(self):
        """获取智能体信息"""
        return {
            "name": self.name,
            "agent_id": self.agent_id,
            "team_id": self.team_id,
            "uav_type": self.uav_type
        }
