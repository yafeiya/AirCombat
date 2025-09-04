"""
2D rendering framework
"""
from __future__ import division
import os
import six
import sys

if "Apple" in sys.version:
    if 'DYLD_FALLBACK_LIBRARY_PATH' in os.environ:
        os.environ['DYLD_FALLBACK_LIBRARY_PATH'] += ':/usr/lib'
        # (JDS 2016/04/15): avoid bug on Anaconda 2.3.0 / Yosemite

# from gymnasium.utils import reraise
from gymnasium import error

try:
    import pyglet
except ImportError as e:
    raise ImportError("HINT: you can install pyglet directly via 'pip install pyglet'. But if you really just want to install all Gymnasium dependencies and not have to think about it, 'pip install gymnasium[all]' will do it.")

try:
    import pyglet.gl as gl
    # 导入所有OpenGL函数到全局命名空间
    from pyglet.gl import *
    
    # 为了兼容性，手动创建可能缺失的函数引用
    if 'glPushMatrix' not in globals():
        try:
            glPushMatrix = gl.glPushMatrix
            glPopMatrix = gl.glPopMatrix
            glTranslatef = gl.glTranslatef
            glRotatef = gl.glRotatef
            glScalef = gl.glScalef
            glLoadIdentity = gl.glLoadIdentity
        except AttributeError:
            # 如果pyglet版本太新，这些函数可能已被弃用
            # 创建兼容的替代函数
            def glPushMatrix():
                pass
            def glPopMatrix():
                pass
            def glTranslatef(x, y, z):
                pass
            def glRotatef(angle, x, y, z):
                pass
            def glScalef(x, y, z):
                pass
            print("警告: 使用pyglet的兼容模式，某些OpenGL功能可能受限")
            
except ImportError as e:
    raise ImportError("Error occurred while importing OpenGL. HINT: make sure you have OpenGL installed. On Ubuntu, you can run 'apt-get install python-opengl'. If you're running on a server, you may need a virtual frame buffer; something like this should work: 'xvfb-run -s \"-screen 0 1400x900x24\" python <your_script.py>'")

import math
import numpy as np

RAD2DEG = 57.29577951308232

def get_display(spec):
    """Convert a display specification (such as :0) into an actual Display
    object.

    Pyglet only supports multiple Displays on Linux.
    """
    if spec is None:
        return None
    elif isinstance(spec, six.string_types):
        return pyglet.canvas.Display(spec)
    else:
        raise error.Error('Invalid display specification: {}. (Must be a string like :0 or None.)'.format(spec))

class Viewer(object):
    def __init__(self, width, height, display=None):
        display = get_display(display)

        self.width = width
        self.height = height

        self.window = pyglet.window.Window(width=width, height=height, display=display)
        self.window.on_close = self.window_closed_by_user
        self.geoms = []
        self.onetime_geoms = []
        self.transform = Transform()

        glEnable(GL_BLEND)
        # glEnable(GL_MULTISAMPLE)
        glEnable(GL_LINE_SMOOTH)
        # glHint(GL_LINE_SMOOTH_HINT, GL_DONT_CARE)
        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)
        glLineWidth(2.0)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def close(self):
        self.window.close()

    def window_closed_by_user(self):
        self.close()

    def set_bounds(self, left, right, bottom, top):
        assert right > left and top > bottom
        scalex = self.width/(right-left)
        scaley = self.height/(top-bottom)
        self.transform = Transform(
            translation=(-left*scalex, -bottom*scaley),
            scale=(scalex, scaley))

    def add_geom(self, geom):
        self.geoms.append(geom)

    def add_onetime(self, geom):
        self.onetime_geoms.append(geom)

    def render(self, return_rgb_array=False):
        glClearColor(1,1,1,1)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()
        self.transform.enable()
        for geom in self.geoms:
            geom.render()
        for geom in self.onetime_geoms:
            geom.render()
        self.transform.disable()
        arr = None
        if return_rgb_array:
            arr = pyglet.image.get_buffer_manager().get_color_buffer()
        self.window.flip()
        self.onetime_geoms = []
        return arr

    # Convenience
    def draw_circle(self, radius=10, res=30, filled=True, **attrs):
        geom = make_circle(radius=radius, res=res, filled=filled)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_polygon(self, v, filled=True, **attrs):
        geom = make_polygon(v=v, filled=filled)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_polyline(self, v, **attrs):
        geom = make_polyline(v=v)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_line(self, start, end, **attrs):
        geom = Line(start, end)
        _add_attrs(geom, attrs)
        self.add_onetime(geom)
        return geom

    def draw_text(self, text, x=0, y=0, font_size=12, color=(1,1,1,1)):
        geom = Text(text, x, y, font_size, color)
        self.add_onetime(geom)
        return geom

    def get_array(self):
        self.window.flip()
        image_data = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
        self.window.flip()
        arr = np.frombuffer(image_data.data, dtype=np.uint8)
        arr = arr.reshape(self.height, self.width, 4)
        return arr[::-1,:,0:3]

def _add_attrs(geom, attrs):
    if "color" in attrs:
        geom.set_color(*attrs["color"])
    if "linewidth" in attrs:
        geom.set_linewidth(attrs["linewidth"])

class Geom(object):
    def __init__(self):
        self._color=Color((0, 0, 0, 1.0))
        self.attrs = [self._color]
    def render(self):
        for attr in reversed(self.attrs):
            attr.enable()
        self.render1()
        for attr in self.attrs:
            attr.disable()
    def render1(self):
        raise NotImplementedError
    def add_attr(self, attr):
        self.attrs.append(attr)
    def set_color(self, r, g, b, alpha=1):
        self._color.vec4 = (r, g, b, alpha)

class Attr(object):
    def enable(self):
        raise NotImplementedError
    def disable(self):
        pass

class Transform(Attr):
    def __init__(self, translation=(0.0, 0.0), rotation=0.0, scale=(1,1)):
        self.set_translation(*translation)
        self.set_rotation(rotation)
        self.set_scale(*scale)
    def enable(self):
        glPushMatrix()
        glTranslatef(self.translation[0], self.translation[1], 0) # translate to GL loc ppint
        glRotatef(RAD2DEG * self.rotation, 0, 0, 1.0)
        glScalef(self.scale[0], self.scale[1], 1)
    def disable(self):
        glPopMatrix()
    def set_translation(self, newx, newy):
        self.translation = (float(newx), float(newy))
    def set_rotation(self, new):
        self.rotation = float(new)
    def set_scale(self, newx, newy):
        self.scale = (float(newx), float(newy))

class Color(Attr):
    def __init__(self, vec4):
        self.vec4 = vec4
    def enable(self):
        glColor4f(*self.vec4)

class LineStyle(Attr):
    def __init__(self, style):
        self.style = style
    def enable(self):
        glEnable(GL_LINE_STIPPLE)
        glLineStipple(1, self.style)
    def disable(self):
        glDisable(GL_LINE_STIPPLE)

class LineWidth(Attr):
    def __init__(self, stroke):
        self.stroke = stroke
    def enable(self):
        glLineWidth(self.stroke)

class Point(Geom):
    def __init__(self):
        Geom.__init__(self)
    def render1(self):
        glBegin(GL_POINTS) # draw point
        glVertex3f(0.0, 0.0, 0.0)
        glEnd()

class FilledPolygon(Geom):
    def __init__(self, v):
        Geom.__init__(self)
        self.v = v
    def render1(self):
        if   len(self.v) == 4 : glBegin(GL_QUADS)
        elif len(self.v)  > 4 : glBegin(GL_POLYGON)
        else: glBegin(GL_TRIANGLES)
        for p in self.v:
            glVertex3f(p[0], p[1],0)  # draw each vertex
        glEnd()

        color = (self._color.vec4[0] * 0.5, self._color.vec4[1] * 0.5, self._color.vec4[2] * 0.5, self._color.vec4[3] * 0.5)
        glColor4f(*color)
        glBegin(GL_LINE_LOOP)
        #for p in self.v:
         #   glVertex3f(p[0], p[1],0)  # draw each vertex
        glEnd()

def make_UAV(radius=10, res=30, filled=True, uav_type="default"):
    """
    根据UAV类型创建不同的图标
    uav_type: scout, interceptor, aggressor, leader, guard, support, striker, defender, default
    """
    if uav_type in ["scout", "red_scout", "blue_scout"]:
        return make_scout_UAV(radius, filled)
    elif uav_type in ["interceptor", "red_interceptor", "blue_interceptor"]:
        return make_interceptor_UAV(radius, filled)
    elif uav_type in ["aggressor", "red_aggressor", "blue_aggressor"]:
        return make_aggressor_UAV(radius, filled)
    elif uav_type in ["leader", "red_leader", "blue_leader"]:
        return make_leader_UAV(radius, filled)
    elif uav_type in ["guard", "red_guard", "blue_guard"]:
        return make_guard_UAV(radius, filled)
    elif uav_type in ["support", "red_support", "blue_support"]:
        return make_support_UAV(radius, filled)
    elif uav_type in ["striker", "red_striker", "blue_striker"]:
        return make_striker_UAV(radius, filled)
    elif uav_type in ["defender", "blue_defender"]:
        return make_defender_UAV(radius, filled)
    else:
        return make_default_UAV(radius, filled)

def make_default_UAV(radius=10, filled=True):
    """默认UAV图标 - 原始设计"""
    points1 = []
    points2 = []
    points3 = []
    points4 = []
    ang1=(1*radius,0)
    ang2=(0.3*radius,0.2*radius)
    ang3 = (-0.2*radius, 0.8*radius)
    ang4 = (-0.3*radius, 0.1*radius)
    ang5 = (-0.31*radius,0.1*radius)
    ang6 = (-0.8*radius, 0.6*radius)
    ang7 = (-0.8*radius, -0.6*radius)
    ang8 = (-0.31*radius, -0.1*radius)
    ang9 = (-0.3*radius, -0.1*radius)
    ang10 = (-0.2*radius, -0.8*radius)
    ang11 = (0.3*radius, -0.2*radius)
    ang12 = (-0.6 * radius, 0 * radius)

    points1.append(ang1)
    points1.append(ang2)
    points1.append(ang11)
    points2.append(ang2)
    points2.append(ang3)
    points2.append(ang4)
    points2.append(ang9)
    points2.append(ang10)
    points2.append(ang11)
    points3.append(ang4)
    points3.append(ang5)
    points3.append(ang8)
    points3.append(ang9)
    points4.append(ang5)
    points4.append(ang6)
    points4.append(ang12)
    points4.append(ang7)
    points4.append(ang8)
    return FilledPolygon(points1),FilledPolygon(points2),FilledPolygon(points3),FilledPolygon(points4)

def make_scout_UAV(radius=10, filled=True):
    """侦察机图标 - 细长机身，强调速度和探测能力"""
    # 主机身 - 更细长的流线型
    body = []
    body.append((1.2*radius, 0))           # 尖锐机头
    body.append((0.4*radius, 0.15*radius)) # 机身上侧
    body.append((-0.6*radius, 0.1*radius)) # 机身后部上侧
    body.append((-0.8*radius, 0))          # 机尾
    body.append((-0.6*radius, -0.1*radius))# 机身后部下侧  
    body.append((0.4*radius, -0.15*radius))# 机身下侧
    
    # 机翼 - 较小的三角翼，强调机动性
    wing_left = []
    wing_left.append((0.1*radius, 0.1*radius))
    wing_left.append((-0.3*radius, 0.4*radius))
    wing_left.append((-0.4*radius, 0.2*radius))
    wing_left.append((0*radius, 0.05*radius))
    
    wing_right = []
    wing_right.append((0.1*radius, -0.1*radius))
    wing_right.append((-0.3*radius, -0.4*radius))
    wing_right.append((-0.4*radius, -0.2*radius))
    wing_right.append((0*radius, -0.05*radius))
    
    return FilledPolygon(body), FilledPolygon(wing_left), FilledPolygon(wing_right)

def make_interceptor_UAV(radius=10, filled=True):
    """拦截机图标 - 三角形设计，强调速度和拦截能力"""
    # 主体 - 锐利的三角形机身
    body = []
    body.append((1.1*radius, 0))           # 锐利机头
    body.append((0.2*radius, 0.3*radius))  # 上翼尖
    body.append((-0.7*radius, 0.15*radius))# 后翼上侧
    body.append((-0.8*radius, 0))          # 机尾中心
    body.append((-0.7*radius, -0.15*radius))# 后翼下侧
    body.append((0.2*radius, -0.3*radius)) # 下翼尖
    
    # 尾翼
    tail = []
    tail.append((-0.7*radius, 0.1*radius))
    tail.append((-0.9*radius, 0.2*radius))
    tail.append((-0.9*radius, -0.2*radius))
    tail.append((-0.7*radius, -0.1*radius))
    
    return FilledPolygon(body), FilledPolygon(tail)

def make_aggressor_UAV(radius=10, filled=True):
    """攻击机图标 - 重装设计，强调火力"""
    # 主机身 - 较宽厚的设计
    body = []
    body.append((1.0*radius, 0))           # 机头
    body.append((0.5*radius, 0.25*radius)) # 机身上侧
    body.append((-0.4*radius, 0.2*radius)) # 机身后部上侧
    body.append((-0.7*radius, 0.1*radius)) # 机尾上侧
    body.append((-0.7*radius, -0.1*radius))# 机尾下侧
    body.append((-0.4*radius, -0.2*radius))# 机身后部下侧
    body.append((0.5*radius, -0.25*radius))# 机身下侧
    
    # 武器挂点
    weapon_left = []
    weapon_left.append((0.2*radius, 0.25*radius))
    weapon_left.append((0.1*radius, 0.4*radius))
    weapon_left.append((-0.1*radius, 0.35*radius))
    weapon_left.append((0*radius, 0.2*radius))
    
    weapon_right = []
    weapon_right.append((0.2*radius, -0.25*radius))
    weapon_right.append((0.1*radius, -0.4*radius))
    weapon_right.append((-0.1*radius, -0.35*radius))
    weapon_right.append((0*radius, -0.2*radius))
    
    # 进气道
    intake = []
    intake.append((0.3*radius, 0.1*radius))
    intake.append((0.1*radius, 0.1*radius))
    intake.append((0.1*radius, -0.1*radius))
    intake.append((0.3*radius, -0.1*radius))
    
    return FilledPolygon(body), FilledPolygon(weapon_left), FilledPolygon(weapon_right), FilledPolygon(intake)

def make_leader_UAV(radius=10, filled=True):
    """指挥机图标 - 带指挥天线的设计"""
    # 主机身 - 标准战斗机设计
    body = []
    body.append((1.1*radius, 0))           # 机头
    body.append((0.4*radius, 0.2*radius))  # 机身上侧
    body.append((-0.5*radius, 0.15*radius))# 机身后部上侧
    body.append((-0.8*radius, 0))          # 机尾
    body.append((-0.5*radius, -0.15*radius))# 机身后部下侧
    body.append((0.4*radius, -0.2*radius)) # 机身下侧
    
    # 主翼
    wing = []
    wing.append((0.1*radius, 0.2*radius))
    wing.append((-0.3*radius, 0.5*radius))
    wing.append((-0.4*radius, 0.3*radius))
    wing.append((-0.4*radius, -0.3*radius))
    wing.append((-0.3*radius, -0.5*radius))
    wing.append((0.1*radius, -0.2*radius))
    wing.append((0.2*radius, 0))
    
    # 指挥天线 - 特殊标识
    antenna = []
    antenna.append((-0.2*radius, 0.05*radius))
    antenna.append((-0.1*radius, 0.3*radius))  # 天线顶部
    antenna.append((-0.05*radius, 0.25*radius))
    antenna.append((-0.15*radius, 0*radius))
    antenna.append((-0.05*radius, -0.25*radius))
    antenna.append((-0.1*radius, -0.3*radius))
    antenna.append((-0.2*radius, -0.05*radius))
    
    return FilledPolygon(body), FilledPolygon(wing), FilledPolygon(antenna)

def make_guard_UAV(radius=10, filled=True):
    """护卫机图标 - 盾牌形状设计"""
    # 主机身 - 盾牌形状
    body = []
    body.append((1.0*radius, 0))           # 机头
    body.append((0.3*radius, 0.3*radius))  # 上翼
    body.append((-0.2*radius, 0.4*radius)) # 护盾上部
    body.append((-0.6*radius, 0.2*radius)) # 护盾侧部
    body.append((-0.8*radius, 0))          # 机尾
    body.append((-0.6*radius, -0.2*radius))# 护盾侧部
    body.append((-0.2*radius, -0.4*radius))# 护盾下部
    body.append((0.3*radius, -0.3*radius)) # 下翼
    
    # 护盾装甲
    shield = []
    shield.append((0.2*radius, 0.25*radius))
    shield.append((-0.1*radius, 0.35*radius))
    shield.append((-0.3*radius, 0.2*radius))
    shield.append((-0.3*radius, -0.2*radius))
    shield.append((-0.1*radius, -0.35*radius))
    shield.append((0.2*radius, -0.25*radius))
    shield.append((0.3*radius, 0))
    
    return FilledPolygon(body), FilledPolygon(shield)

def make_support_UAV(radius=10, filled=True):
    """支援机图标 - 带支援设备的设计"""
    # 主机身
    body = []
    body.append((0.9*radius, 0))           # 机头
    body.append((0.3*radius, 0.2*radius))  # 机身上侧
    body.append((-0.5*radius, 0.15*radius))# 机身后部上侧
    body.append((-0.7*radius, 0))          # 机尾
    body.append((-0.5*radius, -0.15*radius))# 机身后部下侧
    body.append((0.3*radius, -0.2*radius)) # 机身下侧
    
    # 支援设备舱
    equipment = []
    equipment.append((0.1*radius, 0.15*radius))
    equipment.append((-0.2*radius, 0.25*radius))
    equipment.append((-0.4*radius, 0.2*radius))
    equipment.append((-0.4*radius, -0.2*radius))
    equipment.append((-0.2*radius, -0.25*radius))
    equipment.append((0.1*radius, -0.15*radius))
    
    # 通信天线
    antenna_left = []
    antenna_left.append((-0.1*radius, 0.2*radius))
    antenna_left.append((-0.05*radius, 0.35*radius))
    antenna_left.append((0*radius, 0.3*radius))
    antenna_left.append((-0.05*radius, 0.15*radius))
    
    antenna_right = []
    antenna_right.append((-0.1*radius, -0.2*radius))
    antenna_right.append((-0.05*radius, -0.35*radius))
    antenna_right.append((0*radius, -0.3*radius))
    antenna_right.append((-0.05*radius, -0.15*radius))
    
    return FilledPolygon(body), FilledPolygon(equipment), FilledPolygon(antenna_left), FilledPolygon(antenna_right)

def make_striker_UAV(radius=10, filled=True):
    """重火力打击机图标 - 强调武器挂载"""
    # 主机身 - 更宽厚的设计
    body = []
    body.append((1.0*radius, 0))           # 机头
    body.append((0.4*radius, 0.3*radius))  # 机身上侧
    body.append((-0.3*radius, 0.25*radius))# 机身后部上侧
    body.append((-0.7*radius, 0.1*radius)) # 机尾上侧
    body.append((-0.7*radius, -0.1*radius))# 机尾下侧
    body.append((-0.3*radius, -0.25*radius))# 机身后部下侧
    body.append((0.4*radius, -0.3*radius)) # 机身下侧
    
    # 重型武器挂点
    heavy_weapon_left = []
    heavy_weapon_left.append((0.3*radius, 0.3*radius))
    heavy_weapon_left.append((0.1*radius, 0.5*radius))
    heavy_weapon_left.append((-0.2*radius, 0.45*radius))
    heavy_weapon_left.append((-0.1*radius, 0.25*radius))
    
    heavy_weapon_right = []
    heavy_weapon_right.append((0.3*radius, -0.3*radius))
    heavy_weapon_right.append((0.1*radius, -0.5*radius))
    heavy_weapon_right.append((-0.2*radius, -0.45*radius))
    heavy_weapon_right.append((-0.1*radius, -0.25*radius))
    
    # 导弹发射器
    launcher = []
    launcher.append((0.2*radius, 0.1*radius))
    launcher.append((0*radius, 0.1*radius))
    launcher.append((0*radius, -0.1*radius))
    launcher.append((0.2*radius, -0.1*radius))
    
    return FilledPolygon(body), FilledPolygon(heavy_weapon_left), FilledPolygon(heavy_weapon_right), FilledPolygon(launcher)

def make_defender_UAV(radius=10, filled=True):
    """防御机图标 - 平衡的多角形设计"""
    # 主机身 - 八角形设计，强调防御
    body = []
    body.append((1.0*radius, 0))           # 前方
    body.append((0.7*radius, 0.2*radius))  # 右前
    body.append((0.2*radius, 0.3*radius))  # 右侧
    body.append((-0.3*radius, 0.2*radius)) # 右后
    body.append((-0.7*radius, 0.1*radius)) # 后方右
    body.append((-0.7*radius, -0.1*radius))# 后方左
    body.append((-0.3*radius, -0.2*radius))# 左后
    body.append((0.2*radius, -0.3*radius)) # 左侧
    body.append((0.7*radius, -0.2*radius)) # 左前
    
    # 防御装甲
    armor = []
    armor.append((0.3*radius, 0.2*radius))
    armor.append((0*radius, 0.25*radius))
    armor.append((-0.2*radius, 0.15*radius))
    armor.append((-0.2*radius, -0.15*radius))
    armor.append((0*radius, -0.25*radius))
    armor.append((0.3*radius, -0.2*radius))
    armor.append((0.4*radius, 0))
    
    return FilledPolygon(body), FilledPolygon(armor)

def make_detection_circle(radius, detect_range, filled=False):
    """为侦察机创建探测圆"""
    # 创建探测圆 - 虚线圆圈
    points = []
    res = 48  # 更多的点以获得平滑的圆
    for i in range(res):
        ang = 2*math.pi*i / res
        points.append((math.cos(ang)*detect_range*radius*50, math.sin(ang)*detect_range*radius*50))
    
    if filled:
        return FilledPolygon(points)
    else:
        circle = PolyLine(points, True)
        # 设置虚线样式
        circle.add_attr(LineStyle(0x5555))  # 虚线模式
        circle.set_linewidth(1.5)
        return circle

def make_circle(radius=10, res=30, filled=True):
    points = []
    for i in range(res):
        ang = 2*math.pi*i / res
        points.append((math.cos(ang)*radius, math.sin(ang)*radius))
    if filled:
        return FilledPolygon(points)
    else:
        return PolyLine(points, True)

def make_sector(radius=10, theta=math.pi, res=60, filled=True):
    points = []
    for i in range(-res//2, res//2):
        ang = theta * i / res
        points.append((math.cos(ang)*radius, math.sin(ang)*radius))
    points.append((0, 0))
    if filled:
        return FilledPolygon(points)
    else:
        return PolyLine(points, True)


def make_polygon(v, filled=True):
    if filled: return FilledPolygon(v)
    else: return PolyLine(v, True)

def make_polyline(v):
    return PolyLine(v, False)

def make_capsule(length, width):
    l, r, t, b = 0, length, width/2, -width/2
    box = make_polygon([(l,b), (l,t), (r,t), (r,b)])
    circ0 = make_circle(width/2)
    circ1 = make_circle(width/2)
    circ1.add_attr(Transform(translation=(length, 0)))
    geom = Compound([box, circ0, circ1])
    return geom

class Compound(Geom):
    def __init__(self, gs):
        Geom.__init__(self)
        self.gs = gs
        for g in self.gs:
            g.attrs = [a for a in g.attrs if not isinstance(a, Color)]
    def render1(self):
        for g in self.gs:
            g.render()

class PolyLine(Geom):
    def __init__(self, v, close):
        Geom.__init__(self)
        self.v = v
        self.close = close
        self.linewidth = LineWidth(1)
        self.add_attr(self.linewidth)
    def render1(self):
        glBegin(GL_LINE_LOOP if self.close else GL_LINE_STRIP)
        for p in self.v:
            glVertex3f(p[0], p[1],0)  # draw each vertex
        glEnd()
    def set_linewidth(self, x):
        self.linewidth.stroke = x

class Line(Geom):
    def __init__(self, start=(0.0, 0.0), end=(0.0, 0.0)):
        Geom.__init__(self)
        self.start = start
        self.end = end
        self.linewidth = LineWidth(1)
        self.add_attr(self.linewidth)
        self.linestyle = None
    
    def set_linestyle(self, style):
        """设置线型: 'solid' 实线, 'dashed' 虚线"""
        if style == 'dashed':
            if self.linestyle:
                self.remove_attr(self.linestyle)
            self.linestyle = LineStyle(0x00FF)  # 虚线模式
            self.add_attr(self.linestyle)
        elif style == 'solid':
            if self.linestyle:
                self.remove_attr(self.linestyle)
                self.linestyle = None

    def render1(self):
        glBegin(GL_LINES)
        glVertex2f(*self.start)
        glVertex2f(*self.end)
        glEnd()

class Text(Geom):
    def __init__(self, text, x=0, y=0, font_size=12, color=(1,1,1,1)):
        Geom.__init__(self)
        self.text = text
        self.x = x
        self.y = y
        self.font_size = font_size
        self.color = color
        self.label = None
        
    def _ensure_label(self):
        """延迟创建label对象，确保在正确的渲染上下文中"""
        if self.label is None:
            try:
                self.label = pyglet.text.Label(
                    self.text,
                    font_name='Arial',
                    font_size=self.font_size,
                    x=self.x, y=self.y,
                    anchor_x='left', anchor_y='center',
                    color=(int(self.color[0]*255), int(self.color[1]*255), 
                          int(self.color[2]*255), int(self.color[3]*255))
                )
            except:
                # 如果pyglet文本失败，使用简单的几何图形代替
                self.label = False
    
    def render1(self):
        self._ensure_label()
        if self.label and self.label is not False:
            # 保存当前变换状态
            glPushMatrix()
            # 重置变换矩阵，使用像素坐标
            glLoadIdentity()
            self.label.draw()
            glPopMatrix()
        elif self.label is False:
            # 使用简单的几何图形代替文本
            # 绘制一个小圆圈代表通知
            glBegin(GL_TRIANGLES)
            for i in range(6):
                angle = i * math.pi / 3
                x = self.x + 5 * math.cos(angle)
                y = self.y + 5 * math.sin(angle) 
                glVertex2f(x, y)
            glEnd()
    
    def set_text(self, text):
        self.text = text
        if self.label and self.label is not False:
            self.label.text = text
    
    def set_position(self, x, y):
        self.x = x
        self.y = y
        if self.label and self.label is not False:
            self.label.x = x
            self.label.y = y

class Image(Geom):
    def __init__(self, fname, width, height):
        Geom.__init__(self)
        self.width = width
        self.height = height
        img = pyglet.image.load(fname)
        self.img = img
        self.flip = False
    def render1(self):
        self.img.blit(-self.width/2, -self.height/2, width=self.width, height=self.height)
