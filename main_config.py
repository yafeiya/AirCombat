#!/usr/bin/env python3
"""
基于配置文件的UAV仿真主程序
支持从.conf文件加载完整的战斗配置
"""
import argparse
import time
import numpy as np
from math import pi
from core.config import ConfigLoader, config_to_args
from core.simulation_env import SimulationEnvironment
from core.agent_manager import AgentManager

def create_agent_configs_from_config(battle_config):
    """从配置文件创建智能体配置"""
    red_configs = []
    blue_configs = []
    
    # 创建红方智能体配置
    for i, uav_config in enumerate(battle_config.red_team.uav_configs):
        # 映射agent_type到新的智能体类型
        agent_type = uav_config.agent_type
        if agent_type == "red_leader":
            config = {'type': 'red_leader'}
        elif agent_type == "red_scout":
            config = {'type': 'red_scout'}
        elif agent_type == "red_aggressor":
            config = {'type': 'red_aggressor', 'role': uav_config.agent_behavior}
        elif agent_type == "red_support":
            config = {'type': 'red_support'}
        else:
            # 默认使用原有的映射
            config = {
                'type': 'tactical' if agent_type in ['tactical', 'aggressive', 'defensive'] else 'simple',
                'tactics': uav_config.agent_behavior if agent_type == 'tactical' else 'aggressive'
            }
        
        red_configs.append(config)
    
    # 创建蓝方智能体配置
    for i, uav_config in enumerate(battle_config.blue_team.uav_configs):
        # 映射agent_type到新的智能体类型
        agent_type = uav_config.agent_type
        if agent_type == "blue_interceptor":
            config = {'type': 'blue_interceptor'}
        elif agent_type == "blue_guard":
            config = {'type': 'blue_guard'}
        elif agent_type == "blue_defender":
            config = {'type': 'blue_defender', 'stance': uav_config.agent_behavior}
        else:
            # 默认使用原有的映射
            config = {
                'type': 'tactical' if agent_type in ['tactical', 'aggressive', 'defensive'] else 'simple',
                'tactics': uav_config.agent_behavior if agent_type == 'tactical' else 'balanced'
            }
        
        blue_configs.append(config)
    
    return red_configs, blue_configs

def apply_initial_positions(env, battle_config):
    """应用配置文件中的初始位置"""
    from math import cos, sin
    
    # 设置红方UAV初始位置
    for i, (uav, uav_config) in enumerate(zip(env.battle_env.RUAVs, battle_config.red_team.uav_configs)):
        if uav_config.initial_pos:
            uav.pos = np.array(uav_config.initial_pos)
            uav.yaw = uav_config.initial_yaw
            uav.speed = uav_config.initial_speed
            uav.vel = uav.speed * np.array([cos(uav.yaw), sin(uav.yaw)])
            
            # 应用武器配置
            uav.l_missile_left = uav_config.l_missile_num
            uav.s_missile_left = uav_config.s_missile_num
            uav.l_missile_range = uav_config.l_missile_range
            uav.s_missile_range = uav_config.s_missile_range
            uav.detect_range = uav_config.detect_range
            uav.attack_range = uav_config.attack_range
            uav.attack_angle = uav_config.attack_angle
            uav.speed_max = uav_config.speed_max
            uav.speed_min = uav_config.speed_min
            
            # 设置UAV类型（从配置文件中的agent_type）
            uav.uav_type = uav_config.agent_type
            
            # 设置UAV类型（从配置文件中的agent_type）
            uav.uav_type = uav_config.agent_type
    
    # 设置蓝方UAV初始位置
    for i, (uav, uav_config) in enumerate(zip(env.battle_env.BUAVs, battle_config.blue_team.uav_configs)):
        if uav_config.initial_pos:
            uav.pos = np.array(uav_config.initial_pos)
            uav.yaw = uav_config.initial_yaw
            uav.speed = uav_config.initial_speed
            uav.vel = uav.speed * np.array([cos(uav.yaw), sin(uav.yaw)])
            
            # 应用武器配置
            uav.l_missile_left = uav_config.l_missile_num
            uav.s_missile_left = uav_config.s_missile_num
            uav.l_missile_range = uav_config.l_missile_range
            uav.s_missile_range = uav_config.s_missile_range
            uav.detect_range = uav_config.detect_range
            uav.attack_range = uav_config.attack_range
            uav.attack_angle = uav_config.attack_angle
            uav.speed_max = uav_config.speed_max
            uav.speed_min = uav_config.speed_min
            
            # 设置UAV类型（从配置文件中的agent_type）
            uav.uav_type = uav_config.agent_type

def get_args():
    parser = argparse.ArgumentParser("基于配置文件的UAV仿真")
    parser.add_argument("--config", type=str, default="conf/default_battle.conf", 
                       help="配置文件路径")
    parser.add_argument("--list-configs", action="store_true", 
                       help="列出可用配置文件")
    parser.add_argument("--create-config", type=str, 
                       help="创建新的配置文件")
    parser.add_argument("--no-render", action="store_true", 
                       help="关闭渲染")
    parser.add_argument("--render-delay", type=float, 
                       help="覆盖配置文件中的渲染延迟")
    parser.add_argument("--max-episode-len", type=int,
                       help="覆盖配置文件中的最大步数")
    
    return parser.parse_args()

def list_available_configs():
    """列出可用的配置文件"""
    import os
    import glob
    
    config_files = glob.glob("conf/*.conf")
    
    print("📋 可用配置文件:")
    if not config_files:
        print("  未找到配置文件")
        return
    
    for config_file in sorted(config_files):
        try:
            config = ConfigLoader.load_from_file(config_file)
            print(f"  🔹 {config_file}")
            print(f"     名称: {config.config_name}")
            print(f"     描述: {config.description}")
            print(f"     红方: {config.red_team.uav_count}架, 蓝方: {config.blue_team.uav_count}架")
            print()
        except Exception as e:
            print(f"  ❌ {config_file} (加载失败: {e})")

def create_new_config(config_name: str):
    """创建新配置文件"""
    default_config = ConfigLoader.create_default_config()
    default_config.config_name = f"自定义配置 - {config_name}"
    default_config.description = f"基于默认模板创建的配置文件: {config_name}"
    
    config_path = f"conf/{config_name}.conf"
    ConfigLoader.save_to_file(default_config, config_path)
    print(f"✅ 新配置文件已创建: {config_path}")
    print("您可以编辑此文件来自定义UAV属性和环境参数")

def main():
    args = get_args()
    
    # 处理特殊命令
    if args.list_configs:
        list_available_configs()
        return
    
    if args.create_config:
        create_new_config(args.create_config)
        return
    
    print("🚁 基于配置文件的UAV仿真系统")
    print("=" * 70)
    
    # 加载配置文件
    print(f"📂 加载配置文件: {args.config}")
    battle_config = ConfigLoader.load_from_file(args.config)
    
    print(f"📊 配置信息:")
    print(f"  - 名称: {battle_config.config_name}")
    print(f"  - 描述: {battle_config.description}")
    print(f"  - 版本: {battle_config.version}")
    print(f"  - 红方: {battle_config.red_team.team_name} ({battle_config.red_team.uav_count}架)")
    print(f"  - 蓝方: {battle_config.blue_team.team_name} ({battle_config.blue_team.uav_count}架)")
    print(f"  - 任务: {battle_config.mission.mission_type}")
    
    # 应用命令行覆盖
    if args.no_render:
        battle_config.environment.render_enabled = False
    if args.render_delay is not None:
        battle_config.environment.render_delay = args.render_delay
    if args.max_episode_len is not None:
        battle_config.environment.max_episode_len = args.max_episode_len
    
    # 转换为环境参数
    env_args = config_to_args(battle_config)
    
    # 创建智能体配置
    red_configs, blue_configs = create_agent_configs_from_config(battle_config)
    
    # 创建仿真环境
    sim_env = SimulationEnvironment(env_args, red_configs, blue_configs)
    
    # 应用初始位置和自定义参数
    apply_initial_positions(sim_env, battle_config)
    
    # 显示攻击效果说明
    if battle_config.environment.render_enabled:
        print(f"\n🎨 攻击效果说明:")
        print(f"  - 红色线: 长程导弹攻击")
        print(f"  - 橙色线: 短程导弹攻击")
        print(f"  - 鲜艳颜色: 导弹命中, 暗色: 导弹未命中")
        print(f"  - 粗线: 红方攻击, 细线: 蓝方攻击")
        print(f"  - 攻击线显示{battle_config.environment.attack_line_duration}步后消失")
        print(f"  - 阵亡UAV将从屏幕中消失")
    
    print(f"\n🎮 开始仿真 (最大{battle_config.environment.max_episode_len}步)...")
    
    # 统计变量
    total_attacks = 0
    total_hits = 0
    
    try:
        for step in range(battle_config.environment.max_episode_len):
            # 渲染
            if battle_config.environment.render_enabled:
                try:
                    sim_env.render()
                    time.sleep(battle_config.environment.render_delay)
                except Exception as e:
                    if step == 0:
                        print(f"⚠️ 渲染功能暂时不可用: {e}")
                        battle_config.environment.render_enabled = False
            
            # 执行仿真步骤
            if step > 0:
                state = sim_env.step()
            else:
                state = sim_env.get_current_state()
            
            # 统计攻击事件
            if hasattr(sim_env.battle_env, 'attack_lines'):
                attacks_this_step = len([line for line in sim_env.battle_env.attack_lines 
                                       if line['step_created'] == sim_env.battle_env.current_step])
                hits_this_step = len([line for line in sim_env.battle_env.attack_lines 
                                    if line['step_created'] == sim_env.battle_env.current_step and line['hit']])
                
                total_attacks += attacks_this_step
                total_hits += hits_this_step
                
                if attacks_this_step > 0:
                    print(f"💥 步骤{step}: {attacks_this_step}次攻击, {hits_this_step}次命中")
            
            # 定期显示状态
            if step % 30 == 0:
                red_alive = sum(1 for uav in state.red_uavs if uav.is_alive)
                blue_alive = sum(1 for uav in state.blue_uavs if uav.is_alive)
                active_lines = len(sim_env.battle_env.attack_lines) if hasattr(sim_env.battle_env, 'attack_lines') else 0
                print(f"步骤{step:3d}: 红方{red_alive}存活, 蓝方{blue_alive}存活, "
                      f"奖励 红:{state.red_total_reward:6.2f} 蓝:{state.blue_total_reward:6.2f}, "
                      f"活跃攻击线:{active_lines}")
            
            # 检查结束条件
            if state.is_terminated:
                print(f"\n🏁 仿真在第{state.step}步结束!")
                
                # 仿真结束后进行最后一次渲染以触发暂停功能
                if battle_config.environment.render_enabled:
                    print("🎮 显示最终结果，渲染窗口将暂停等待手动关闭...")
                    try:
                        sim_env.render()  # 这会触发暂停等待
                    except Exception as e:
                        print(f"⚠️ 最终渲染失败: {e}")
                
                break
        
        # 如果循环正常结束（达到最大步数），也需要设置结束状态并触发暂停
        else:
            print(f"\n⏰ 仿真达到最大步数({battle_config.environment.max_episode_len})结束!")
            
            # 手动设置仿真结束状态
            sim_env.is_terminated = True
            sim_env.battle_env.simulation_ended = True
            
            # 确定胜负
            red_alive = sum(1 for uav in state.red_uavs if uav.is_alive)
            blue_alive = sum(1 for uav in state.blue_uavs if uav.is_alive)
            
            if red_alive > blue_alive:
                winner = "red"
                winner_text = "RED WIN!"
                winner_color = (1.0, 0.2, 0.2, 1.0)
            elif blue_alive > red_alive:
                winner = "blue"
                winner_text = "BLUE WIN!"
                winner_color = (0.2, 0.2, 1.0, 1.0)
            else:
                winner = "draw"
                winner_text = "DRAW!"
                winner_color = (0.5, 0.5, 0.5, 1.0)
            
            # 设置胜者通知
            sim_env.battle_env.winner_notification = {
                'winner': winner,
                'text': winner_text,
                'color': winner_color
            }
            
            # 触发最终渲染和暂停
            if battle_config.environment.render_enabled:
                print("🎮 显示最终结果，渲染窗口将暂停等待手动关闭...")
                try:
                    sim_env.render()  # 这会触发暂停等待
                except Exception as e:
                    print(f"⚠️ 最终渲染失败: {e}")
    
    except KeyboardInterrupt:
        print(f"\n⏹️ 仿真被用户中断")
        state = sim_env.get_current_state()
    
    # 最终结果
    stats = sim_env.get_battle_statistics()
    
    print(f"\n📈 最终结果:")
    print(f"  仿真步数: {stats['step']}")
    print(f"  红方存活: {stats['red_alive']}/{stats['red_total']}")
    print(f"  蓝方存活: {stats['blue_alive']}/{stats['blue_total']}")
    print(f"  最终奖励: 红方{stats['red_reward']:.2f}, 蓝方{stats['blue_reward']:.2f}")
    print(f"  总攻击次数: {total_attacks}, 命中次数: {total_hits}")
    print(f"  命中率: {total_hits/total_attacks*100:.1f}%" if total_attacks > 0 else "  命中率: 0%")
    print(f"  导弹消耗: 红方L{stats['red_missiles_used']['long']}/S{stats['red_missiles_used']['short']}, "
          f"蓝方L{stats['blue_missiles_used']['long']}/S{stats['blue_missiles_used']['short']}")
    
    winner_text = {
        "red": "🏆 红方获胜!",
        "blue": "🏆 蓝方获胜!",
        "draw": "🤝 平局!",
        None: "🔄 仿真未完成"
    }
    print(f"\n{winner_text.get(stats['winner'], '未知')}")
    
    print(f"\n✨ 配置文件仿真完成!")
    print(f"使用的配置: {args.config}")

if __name__ == "__main__":
    main()
