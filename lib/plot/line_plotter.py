#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar  5 14:56:49 2026
@author: gezhy

"""

import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
import numpy as np
from typing import List, Union, Optional, Tuple, Dict, Any
import os
from math import ceil

# 设置中文字体
def setup_chinese_font():
    """设置中文字体支持"""
    try:
        # 尝试设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    except:
        print("警告：无法设置中文字体，可能无法正确显示中文")

class LinePlotter:
    """通用折线图绘制工具（支持单图和多子图）"""
    
    def __init__(self, figsize: Tuple[int, int] = (10, 6), dpi: int = 100):
        """
        初始化绘图工具
        
        Parameters:
        -----------
        figsize : tuple, default (10, 6)
            图形大小 (宽, 高) 英寸
        dpi : int, default 100
            图形分辨率
        """
        setup_chinese_font()
        self.figsize = figsize
        self.dpi = dpi
        self.fig = None
        self.axes = None
    
    def plot(self, 
             data: pd.DataFrame,
             x_col: Optional[str] = None,
             y_cols: Optional[Union[str, List[str], Dict[str, str], List[Dict]]] = None,
             title: Optional[Union[str, List[str]]] = None,
             xlabel: Optional[Union[str, List[str]]] = None,
             ylabel: Optional[Union[str, List[str]]] = None,
             smooth: bool = False,
             smooth_window: int = 5,
             smooth_order: int = 2,
             marker: Optional[str] = None,
             grid: bool = True,
             legend: bool = True,
             subplots: Optional[Union[Tuple[int, int], int]] = None,
             sharex: bool = False,
             sharey: bool = False,
             **kwargs) -> Tuple[plt.Figure, Union[plt.Axes, np.ndarray]]:
        """
        绘制折线图（支持单图和多子图）
        
        Parameters:
        -----------
        data : pd.DataFrame
            要绘制的数据
        x_col : str, optional
            作为x轴的列名，如果为None则使用索引
        y_cols : str, list, dict, or list of dict, optional
            要绘制的y轴列名，可以是：
            - str: 单个列名（单图）
            - List[str]: 多个列名列表（单图）
            - Dict[str, str]: 列名到显示名称的映射字典（单图）
            - List[Dict]: 多个字典，每个字典对应一个子图的数据
        title : str or list, optional
            图表标题，如果是多子图，可以传入列表为每个子图指定标题
        xlabel : str or list, optional
            x轴标签，如果是多子图，可以传入列表为每个子图指定标签
        ylabel : str or list, optional
            y轴标签，如果是多子图，可以传入列表为每个子图指定标签
        smooth : bool, default False
            是否使用平滑曲线
        smooth_window : int, default 5
            平滑窗口大小
        smooth_order : int, default 2
            平滑多项式阶数
        marker : str, optional
            数据点标记样式
        grid : bool, default True
            是否显示网格
        legend : bool, default True
            是否显示图例
        subplots : tuple or int, optional
            子图布局，例如：
            - (2, 2): 2行2列
            - 4: 自动排列4个子图（尽可能方阵）
            - None: 普通单图模式
        sharex : bool, default False
            子图是否共享x轴
        sharey : bool, default False
            子图是否共享y轴
        **kwargs : dict
            其他matplotlib绘图参数
        
        Returns:
        --------
        fig, axes : matplotlib图形和坐标轴对象（或多个坐标轴）
        """
        
        # 判断是否使用子图模式
        if subplots is not None:
            return self._plot_subplots(
                data=data,
                x_col=x_col,
                y_cols=y_cols,
                title=title,
                xlabel=xlabel,
                ylabel=ylabel,
                smooth=smooth,
                smooth_window=smooth_window,
                smooth_order=smooth_order,
                marker=marker,
                grid=grid,
                legend=legend,
                subplots=subplots,
                sharex=sharex,
                sharey=sharey,
                **kwargs
            )
        else:
            return self._plot_single(
                data=data,
                x_col=x_col,
                y_cols=y_cols,
                title=title,
                xlabel=xlabel,
                ylabel=ylabel,
                smooth=smooth,
                smooth_window=smooth_window,
                smooth_order=smooth_order,
                marker=marker,
                grid=grid,
                legend=legend,
                **kwargs
            )
    
    def _plot_single(self, **kwargs):
        """绘制单图（内部方法）"""
        data = kwargs['data']
        x_col = kwargs['x_col']
        y_cols = kwargs['y_cols']
        title = kwargs['title']
        xlabel = kwargs['xlabel']
        ylabel = kwargs['ylabel']
        smooth = kwargs['smooth']
        smooth_window = kwargs['smooth_window']
        smooth_order = kwargs['smooth_order']
        marker = kwargs['marker']
        grid = kwargs['grid']
        legend = kwargs['legend']
        
        # 从kwargs中移除这些参数，剩下的传递给plot
        plot_kwargs = {k: v for k, v in kwargs.items() 
                      if k not in ['data', 'x_col', 'y_cols', 'title', 'xlabel', 
                                 'ylabel', 'smooth', 'smooth_window', 'smooth_order', 
                                 'marker', 'grid', 'legend', 'y_bottom']}
        
        # 创建图形
        self.fig, self.ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        self.axes = self.ax
        
        # 确定x轴数据
        if x_col is None:
            x_data = data.index
            x_label = xlabel or 'Index'
        else:
            x_data = data[x_col]
            x_label = xlabel or x_col
        
        # 处理y_cols参数
        plot_items, name_mapping = self._process_y_cols(y_cols, data, x_col)
        
        if 'y_bottom' in kwargs:
            self.ax.set_ylim(bottom= kwargs.get('y_bottom'))
        
        # 绘制每条线
        for col in plot_items:
            y_data = data[col]
            display_name = name_mapping.get(col, col)
            
            if smooth:
                y_data = self._apply_smoothing(y_data, smooth_window, smooth_order, col)
            
            self.ax.plot(x_data, y_data, label=display_name, marker=marker, **plot_kwargs)
        
        # 设置标签和标题
        self.ax.set_xlabel(x_label)
        self.ax.set_ylabel(ylabel or 'Values')
        if title:
            self.ax.set_title(title)
        
        # 设置网格
        if grid:
            self.ax.grid(True, alpha=0.3, linestyle='--')
        
        # 设置图例
        if legend and len(plot_items) > 0:
            self.ax.legend(loc='best')
        
        plt.tight_layout()
        return self.fig, self.ax
    
    def _plot_subplots(self, 
                       data: pd.DataFrame,
                       x_col: Optional[str] = None,
                       y_cols: Optional[Union[List[Dict], List[List[str]]]] = None,
                       title: Optional[Union[str, List[str]]] = None,
                       xlabel: Optional[Union[str, List[str]]] = None,
                       ylabel: Optional[Union[str, List[str]]] = None,
                       smooth: bool = False,
                       smooth_window: int = 5,
                       smooth_order: int = 2,
                       marker: Optional[str] = None,
                       grid: bool = True,
                       legend: bool = True,
                       subplots: Union[Tuple[int, int], int] = (1, 1),
                       sharex: bool = False,
                       sharey: bool = False,
                       **kwargs):
        """绘制多子图（内部方法）"""
        
        # 确定子图布局
        if isinstance(subplots, int):
            # 自动计算行列数
            n_cols = ceil(subplots ** 0.5)
            n_rows = ceil(subplots / n_cols)
        else:
            n_rows, n_cols = subplots
        
        # 计算子图数量
        if y_cols is None:
            raise ValueError("在多子图模式下，必须指定 y_cols")
        
        n_subplots = len(y_cols)
        
        # 创建子图
        self.fig, self.axes = plt.subplots(
            n_rows, n_cols, 
            figsize=self.figsize,
            dpi=self.dpi,
            sharex=sharex,
            sharey=sharey,
            squeeze=False
        )
        print(sharey, ' share Y?')
        
        # 扁平化axes以便遍历
        axes_flat = self.axes.flatten()
        
        # 确定x轴数据
        if x_col is None:
            x_data = data.index
            x_label_default = 'Index'
        else:
            x_data = data[x_col]
            x_label_default = x_col
        
        if 'y_bottom' in kwargs:
            y_bottom = kwargs.get('y_bottom')
            if isinstance(y_bottom, (int, float)):
                y_bottom = [y_bottom] * n_cols * n_rows
        
        # 从kwargs中移除这些参数，剩下的传递给plot
        plot_kwargs = {k: v for k, v in kwargs.items() 
                      if k not in ['y_bottom']}
        
        # 为每个子图绘制数据
        for idx, y_sub in enumerate(y_cols):
            if idx >= len(axes_flat):
                print(f"警告：子图数量不足，只绘制前 {len(axes_flat)} 个子图")
                break
            
            ax = axes_flat[idx]
            
            # 处理当前子图的y列数据
            plot_items, name_mapping = self._process_y_cols(y_sub, data, x_col)
            
            # 绘制当前子图的线条
            for col in plot_items:
                y_data = data[col]
                display_name = name_mapping.get(col, col)
                
                if smooth:
                    y_data = self._apply_smoothing(y_data, smooth_window, smooth_order, col)
                
                if y_bottom:
                    ax.set_ylim(bottom=y_bottom[idx])
                #ax.plot(x_data, y_data, label=display_name, marker=marker, **kwargs)
                ax.plot(x_data, y_data, label=display_name, marker=marker, **plot_kwargs)
            
            # 设置当前子图的标签和标题
            if isinstance(xlabel, list) and idx < len(xlabel):
                ax.set_xlabel(xlabel[idx])
            else:
                ax.set_xlabel(xlabel or x_label_default)
            
            if isinstance(ylabel, list) and idx < len(ylabel):
                ax.set_ylabel(ylabel[idx])
            else:
                ax.set_ylabel(ylabel or 'Values')
            
            if isinstance(title, list) and idx < len(title):
                ax.set_title(title[idx])
            elif title and idx == 0 and n_subplots == 1:
                # 只在单子图且标题为字符串时设置主标题
                self.fig.suptitle(title)
            
            # 设置网格
            if grid:
                ax.grid(True, alpha=0.3, linestyle='--')
            
            # 设置图例
            if legend and len(plot_items) > 0:
                ax.legend(loc='best')
        
        # 隐藏多余的子图
        for idx in range(n_subplots, len(axes_flat)):
            axes_flat[idx].set_visible(False)
        
        plt.tight_layout()
        return self.fig, self.axes
    
    def _process_y_cols(self, y_cols, data, x_col):
        """处理y_cols参数，返回绘图列列表和名称映射"""
        if y_cols is None:
            # 如果未指定y列，使用所有数值列
            if x_col is not None:
                numeric_cols = data.select_dtypes(include=[np.number]).columns
                plot_items = [col for col in numeric_cols if col != x_col]
            else:
                plot_items = list(data.select_dtypes(include=[np.number]).columns)
            name_mapping = {col: col for col in plot_items}
            
        elif isinstance(y_cols, str):
            # 单个列名
            plot_items = [y_cols]
            name_mapping = {y_cols: y_cols}
            
        elif isinstance(y_cols, list):
            # 列名列表
            plot_items = y_cols
            name_mapping = {col: col for col in y_cols}
            
        elif isinstance(y_cols, dict):
            # 列名到显示名称的映射字典
            plot_items = list(y_cols.keys())
            name_mapping = y_cols
            
        else:
            raise ValueError("y_cols 必须是 str, list, dict 或 None")
        
        # 检查列是否存在
        for col in plot_items:
            if col not in data.columns:
                raise ValueError(f"列 '{col}' 不存在于数据中")
        
        return plot_items, name_mapping
    
    def _apply_smoothing(self, y_data, window, order, col_name):
        """应用平滑处理"""
        from scipy.signal import savgol_filter
        
        # 确保窗口大小有效
        window = min(window, len(y_data))
        if window % 2 == 0:
            window -= 1
        window = max(3, window)
        
        try:
            return savgol_filter(y_data, window, order)
        except:
            print(f"警告：{col_name} 平滑失败，使用原始数据")
            return y_data
    
    def save(self, 
             filename: str, 
             format: str = 'png', 
             dpi: Optional[int] = None,
             bbox_inches: str = 'tight'):
        """
        保存图形
        
        Parameters:
        -----------
        filename : str
            保存的文件名
        format : str, default 'png'
            图片格式：'png', 'jpg', 'pdf', 'svg'等
        dpi : int, optional
            图片分辨率，如果为None则使用初始化时的dpi
        bbox_inches : str, default 'tight'
            边框处理方式
        """
        if self.fig is None:
            raise ValueError("请先绘制图形")
        
        # 确保文件扩展名正确
        if not filename.lower().endswith(f'.{format.lower()}'):
            filename = f"{filename}.{format}"
        
        # 创建保存目录（如果不存在）
        os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)
        
        # 保存图形
        self.fig.savefig(filename, format=format, dpi=dpi or self.dpi, bbox_inches=bbox_inches)
        print(f"图形已保存到: {filename}")
    
    def show(self):
        """显示图形"""
        if self.fig is None:
            raise ValueError("请先绘制图形")
        plt.show()
    
    def clear(self):
        """清除当前图形"""
        plt.close(self.fig)
        self.fig = None
        self.axes = None


# 使用示例
if __name__ == "__main__":
    # 创建示例数据
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=50, freq='D')
    df = pd.DataFrame({
        '日期': dates,
        '销售额': np.random.randn(50).cumsum() + 100,
        '利润': np.random.randn(50).cumsum() * 0.5 + 20,
        '成本': np.random.randn(50).cumsum() * 0.3 + 80,
        '毛利率': np.random.randn(50).cumsum() * 0.1 + 0.3,
        '客流量': np.random.randint(50, 200, 50),
        '转化率': np.random.randn(50).cumsum() * 0.05 + 0.1
    })
    
    # 创建绘图工具实例
    plotter = LinePlotter(figsize=(15, 10), dpi=100)
    
    # 示例1：一行四个子图
    plotter.plot(
        data=df,
        x_col='日期',
        y_cols=[
            {'销售额': 'Revenue'},
            {'利润': 'Profit'},
            {'成本': 'Cost'},
            {'毛利率': 'Margin (%)'}
        ],
        title=['销售额趋势', '利润趋势', '成本趋势', '毛利率趋势'],
        subplots=(1, 4),  # 1行4列
        sharey=False,
        grid=True,
        linewidth=2
    )
    plotter.save('subplots_1x4', format='png')
    
    # 示例2：两行两列的子图
    plotter.clear()
    plotter.plot(
        data=df,
        x_col='日期',
        y_cols=[
            ['销售额', '利润'],  # 第一个子图画两条线
            {'成本': 'Total Cost'},  # 第二个子图画一条线（重命名）
            {'毛利率': 'Gross Margin'},  # 第三个子图画一条线
            ['客流量', '转化率']  # 第四个子图画两条线
        ],
        title=['收入与利润', '成本分析', '毛利率分析', '流量指标'],
        ylabel=['金额 (万元)', '金额 (万元)', '百分比', '数量'],
        subplots=(2, 2),  # 2行2列
        grid=True,
        marker='o',
        markersize=3
    )
    plotter.save('subplots_2x2', format='pdf')
    
    # 示例3：自动排列子图（指定数量）
    plotter.clear()
    plotter.plot(
        data=df,
        x_col='日期',
        y_cols=[
            {'销售额': 'Revenue'},
            {'利润': 'Profit'},
            {'成本': 'Cost'},
            {'毛利率': 'Margin'},
            {'客流量': 'Traffic'}
        ],
        title='自动排列子图',
        subplots=5,  # 自动排列5个子图（2行3列）
        sharex=True,
        grid=True,
        linewidth=1.5
    )
    plotter.save('subplots_auto', format='png')
    
    # 示例4：一列多个子图
    plotter.clear()
    plotter.plot(
        data=df,
        x_col='日期',
        y_cols=[
            {'销售额': 'Revenue'},
            {'利润': 'Profit'},
            {'成本': 'Cost'}
        ],
        title=['销售额趋势', '利润趋势', '成本趋势'],
        subplots=(3, 1),  # 3行1列
        sharex=True,
        grid=True,
        linewidth=2
    )
    plotter.save('subplots_3x1', format='png')
    
    # 示例5：单图模式（保持原有功能）
    plotter.clear()
    plotter.plot(
        data=df,
        x_col='日期',
        y_cols={
            '销售额': 'Revenue',
            '利润': 'Profit',
            '成本': 'Cost'
        },
        title='单图示例 - 所有指标',
        xlabel='日期',
        ylabel='金额 (万元)',
        grid=True,
        linewidth=2
    )
    plotter.save('single_plot', format='png')
    
    plotter.show()
    print("所有图形绘制完成！")
