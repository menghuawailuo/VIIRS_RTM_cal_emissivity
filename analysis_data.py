import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import datetime as dt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import MaxNLocator
import os  # 新增：用于创建保存目录


# --------------------------
# 1. 全局配置（中文字体 + 图片保存参数）
# --------------------------
import matplotlib.font_manager as fm

# 配置中文字体（解决字体缺失警告）
try:
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # Windows 默认中文字体
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示异常
except:
    try:
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'PingFang SC']  # Linux/macOS 中文字体
        plt.rcParams['axes.unicode_minus'] = False
    except:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS']  # 兜底 Unicode 字体
        plt.rcParams['axes.unicode_minus'] = False

# 图片保存参数（可根据需求修改）
SAVE_DIR = "./VIIRS_analysis_plots"  # 图片保存目录（相对路径，自动创建）
DPI = 300  # 分辨率（300dpi 适合论文/报告，150dpi 适合快速预览）
FORMAT = "png"  # 保存格式（支持 png/jpg/svg/pdf，svg/pdf 为矢量图，放大不失真）
TRANSPARENT = False  # 是否透明背景（True 适合嵌入文档，False 适合单独查看）

# 自动创建保存目录（不存在则创建，避免报错）
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)
    print(f"已创建图片保存目录：{os.path.abspath(SAVE_DIR)}")


def analyze_coverage(viirs_data):
    # --------------------------
    # 2. 空间覆盖分析（带世界地图底图 + 保存）
    # --------------------------
    print("\n===== 空间覆盖分析 =====")
    if 'latitude' in viirs_data and 'longitude' in viirs_data:
        lat = viirs_data['latitude'].flatten()
        lon = viirs_data['longitude'].flatten()
        
        # 经纬度范围统计
        lat_min, lat_max = np.min(lat), np.max(lat)
        lon_min, lon_max = np.min(lon), np.max(lon)
        print(f"纬度覆盖范围：{lat_min:.2f}° ~ {lat_max:.2f}°")
        print(f"经度覆盖范围：{lon_min:.2f}° ~ {lon_max:.2f}°")
        
        # 数据采样（避免点过多导致绘图卡顿）
        sample_rate = 0.01 if len(lat) > 100000 else 1.0
        sample_mask = np.random.choice([True, False], size=len(lat), p=[sample_rate, 1-sample_rate])
        sample_lat = lat[sample_mask]
        sample_lon = lon[sample_mask]
        
        # 绘制图表
        plt.figure(figsize=(14, 8))
        ax = plt.axes(projection=ccrs.PlateCarree())
        # 添加地图要素（陆地、海岸线、国界）
        ax.add_feature(cfeature.LAND, color='lightgray')
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=':')
        # 网格线（带经纬度标签）
        ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', linestyle='--')
        # 绘制数据点
        ax.scatter(sample_lon, sample_lat, s=1, color='blue', alpha=0.5, label='数据像元')

        # 设置全经纬度范围（关键修改：强制显示全球范围）
        ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
        plt.legend()
        plt.title('VIIRS数据全球空间分布')

        
        
        # 保存图片（路径：保存目录/文件名.格式）
        save_path = os.path.join(SAVE_DIR, "viirs_spatial_distribution." + FORMAT)
        plt.savefig(
            save_path,
            dpi=DPI,
            format=FORMAT,
            transparent=TRANSPARENT,
            bbox_inches='tight'  # 自动裁剪空白区域（避免标签被截断）
        )
        print(f"空间分布图已保存至：{save_path}")
        
        plt.show()  # 显示图表（可注释掉，仅保存不显示）
    else:
        print("警告：缺少纬度或经度数据，无法分析空间覆盖")

    # --------------------------
    # 3. 时间覆盖分析（按月/10天间隔 + 保存）
    # --------------------------
    print("\n===== 时间覆盖分析 =====")
    if 'time' in viirs_data:
        time_strs = viirs_data['time']
        # 时间格式转换（兼容两种常见格式）datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S.%f")
        try:
            times = np.array([dt.datetime.strptime(t, "%Y-%m-%d %H:%M:%S.%f") for t in time_strs])
        except ValueError:
            try:
                times = np.array([dt.datetime.strptime(t, '%Y%m%d%H%M%S') for t in time_strs])
            except:
                print("警告：时间格式无法解析，无法分析时间覆盖")
                times = None
        
        if times is not None:
            time_min, time_max = times.min(), times.max()
            time_span = time_max - time_min
            print(f"时间范围：{time_min.strftime('%Y-%m-%d')} ~ {time_max.strftime('%Y-%m-%d')}")
            print(f"时间跨度：{time_span.days}天")
            
            # --------------------------
            # 3.1 按月统计 + 保存
            # --------------------------
            months = np.array([t.strftime('%Y-%m') for t in times])
            unique_months = np.unique(months)
            month_counts = [np.sum(months == m) for m in unique_months]
            
            plt.figure(figsize=(12, 5))
            plt.bar(unique_months, month_counts, width=0.6, color='skyblue')
            plt.xticks(rotation=45, ha='right')  # 月份标签旋转45度，避免重叠
            plt.xlabel('月份')
            plt.ylabel('数据量')
            plt.title('VIIRS数据按月分布')
            plt.grid(axis='y', alpha=0.3)  # 仅显示水平网格线
            plt.tight_layout()  # 自动调整布局
            
            # 保存按月分布图
            save_path = os.path.join(SAVE_DIR, "viirs_time_monthly." + FORMAT)
            plt.savefig(save_path, dpi=DPI, format=FORMAT, transparent=TRANSPARENT, bbox_inches='tight')
            print(f"按月时间分布图已保存至：{save_path}")
            
            plt.show()
            
            # --------------------------
            # 3.2 按10天间隔统计 + 保存
            # --------------------------
            # 生成10天间隔（从数据起始月1号开始）
            start_date = time_min.replace(day=1)
            end_date = time_max
            intervals = []
            current = start_date
            while current <= end_date:
                next_interval = current + dt.timedelta(days=10)
                intervals.append((current, next_interval))
                current = next_interval
            
            # 统计每个间隔的数据量
            interval_counts = []
            interval_labels = []
            for start, end in intervals:
                mask = (times >= start) & (times < end)
                interval_counts.append(np.sum(mask))
                # 间隔标签：简化为“起始日期-结束日期”（换行显示）
                interval_labels.append(f"{start.strftime('%m-%d')}\n~{end.strftime('%m-%d')}")
            
            plt.figure(figsize=(14, 5))
            plt.bar(interval_labels, interval_counts, width=0.8, color='lightcoral')
            plt.xticks(rotation=45, ha='right')
            plt.xlabel('10天间隔（月-日）')
            plt.ylabel('数据量')
            plt.title('VIIRS数据按10天间隔分布')
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            
            # 保存10天间隔分布图
            save_path = os.path.join(SAVE_DIR, "viirs_time_10day." + FORMAT)
            plt.savefig(save_path, dpi=DPI, format=FORMAT, transparent=TRANSPARENT, bbox_inches='tight')
            print(f"按10天间隔时间分布图已保存至：{save_path}")
            
            plt.show()
    else:
        print("警告：缺少时间数据，无法分析时间覆盖")

    # --------------------------
    # 4. M15/M16波段数据分布（直方图 + 保存）
    # --------------------------
    print("\n===== M15/M16波段数据分布 =====")
    for band in ['M15', 'M16']:
        if band in viirs_data:
            data = viirs_data[band].flatten()
            # 过滤无效值（假设无效值为-9999，需根据实际数据文档调整！）
            valid_mask = data != -9999
            valid_data = data[valid_mask]
            valid_ratio = np.mean(valid_mask) * 100
            
            # 统计信息输出
            print(f"{band}波段：")
            print(f"  有效数据占比：{valid_ratio:.2f}%")
            print(f"  有效值范围：{np.min(valid_data):.2f} ~ {np.max(valid_data):.2f}")
            print(f"  有效值平均值：{np.mean(valid_data):.2f}")
            
            # 绘制直方图
            plt.figure(figsize=(10, 4))
            plt.hist(valid_data, bins=50, alpha=0.7, color='teal', edgecolor='black', linewidth=0.5)
            # 添加平均值辅助线（红色虚线）
            plt.axvline(
                np.mean(valid_data), 
                color='red', 
                linestyle='--', 
                linewidth=2, 
                label=f'平均值：{np.mean(valid_data):.2f}'
            )
            plt.xlabel(f'{band} 波段数值（物理单位需参考数据文档）')
            plt.ylabel('频数')
            plt.title(f'VIIRS {band} 波段数据分布直方图')
            plt.legend()
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            
            # 保存波段直方图
            save_path = os.path.join(SAVE_DIR, f"viirs_band_{band}_distribution." + FORMAT)
            plt.savefig(save_path, dpi=DPI, format=FORMAT, transparent=TRANSPARENT, bbox_inches='tight')
            print(f"{band}波段分布图已保存至：{save_path}")
            
            plt.show()
        else:
            print(f"警告：缺少{band}波段数据")

    # --------------------------
    # 5. 卫星天顶角分布（直方图 + 保存）
    # --------------------------
    print("\n===== 卫星天顶角分布分析 =====")
    if 'sensor_zenith' in viirs_data:
        sz = viirs_data['sensor_zenith'].flatten()
        # 统计信息
        sz_min, sz_max = np.min(sz), np.max(sz)
        sz_mean = np.mean(sz)
        print(f"卫星天顶角范围：{sz_min:.2f}° ~ {sz_max:.2f}°")
        print(f"平均卫星天顶角：{sz_mean:.2f}°")
        
        # 绘制直方图
        plt.figure(figsize=(10, 4))
        plt.hist(sz, bins=50, alpha=0.7, color='orange', edgecolor='black', linewidth=0.5)
        # 添加平均值辅助线
        plt.axvline(
            sz_mean, 
            color='red', 
            linestyle='--', 
            linewidth=2, 
            label=f'平均值：{sz_mean:.2f}°'
        )
        plt.xlabel('卫星天顶角（°）')
        plt.ylabel('频数')
        plt.title('VIIRS卫星天顶角分布直方图')
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        # 保存天顶角分布图
        save_path = os.path.join(SAVE_DIR, "viirs_sensor_zenith_distribution." + FORMAT)
        plt.savefig(save_path, dpi=DPI, format=FORMAT, transparent=TRANSPARENT, bbox_inches='tight')
        print(f"卫星天顶角分布图已保存至：{save_path}")
        
        plt.show()
    else:
        print("警告：缺少卫星天顶角数据，无法分析")


# --------------------------
# 6. 数据读取部分（保持不变）
# --------------------------
import h5py
from tqdm import tqdm
from datetime import datetime


VIIRS_data = "./VIIRS_non_ice_sample.h5"  # 数据文件路径（需确认是否正确）
required_datasets = [
    'M15', 'M16', 'latitude', 'longitude',
    'sensor_azimuth', 'sensor_zenith',
    'solar_azimuth', 'solar_zenith', 'time'
]


# 读取VIIRS H5数据
viirs_data = {}
try:
    with h5py.File(VIIRS_data, 'r') as f:
        # 确认数据集组是否存在（避免路径错误）
        if 'viirs_merged_data' not in f:
            raise KeyError("H5文件中不存在 'viirs_merged_data' 数据集组，请检查文件结构")
        
        group = f['viirs_merged_data']
        for name in tqdm(required_datasets, desc="读取指定数据集"):
            if name not in group:
                print(f"警告：数据集 '{name}' 不存在于文件中，已跳过")
                continue
            try:
                data = group[name][:]
                viirs_data[name] = data
                # 清理时间字符串（处理嵌套的b''格式）
                if name == 'time':
                    viirs_data[name] = np.array([t.decode().strip("b'") for t in data], dtype=str)
            except Exception as e:
                print(f"读取数据集 '{name}' 时出错: {str(e)}")
    print(f"\n数据读取完成，共成功加载 {len(viirs_data)} 个数据集")

except FileNotFoundError:
    print(f"错误：未找到数据文件 '{VIIRS_data}'，请检查文件路径是否正确")
    exit()  # 终止程序（避免后续报错）
except Exception as e:
    print(f"数据读取失败：{str(e)}")
    exit()


# --------------------------
# 7. 调用分析函数（执行分析+保存图片）
# --------------------------
if viirs_data:  # 仅当数据加载成功时执行分析
    analyze_coverage(viirs_data)
    print(f"\n所有分析完成！图片已统一保存至：{os.path.abspath(SAVE_DIR)}")
else:
    print("无有效数据可分析，程序终止")