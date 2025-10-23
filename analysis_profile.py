import numpy as np
import matplotlib.pyplot as plt
import os

# 创建保存图片的目录
output_dir = 'analysis_results'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 加载数据
emissivity_11 = np.loadtxt('Geer_input/emissivity_11.txt')
emissivity_12 = np.loadtxt('Geer_input/emissivity_12.txt')
sp = np.loadtxt('Geer_input/sp.txt')
skt = np.loadtxt('Geer_input/skt.txt')
temperature = np.loadtxt('Geer_input/temperature.txt')
wind = np.loadtxt('Geer_input/wind.txt')

# 创建数据字典便于批量处理
data_dict = {
    'Emissivity_11': emissivity_11,
    'Emissivity_12': emissivity_12,
    'Surface_Pressure': sp,
    'Skin_Temperature': skt,
    'Wind': wind
}

# 1. 为每个变量单独绘制直方图并保存
print("=== 各变量统计特征 ===")
for name, data in data_dict.items():
    # 创建单独的图形
    plt.figure(figsize=(10, 6))
    
    # 绘制直方图
    n, bins, patches = plt.hist(data.flatten(), bins=50, alpha=0.7, color='skyblue', 
                               edgecolor='black', density=True)
    
    # 计算统计特征
    data_flat = data.flatten()
    stats = {
        'Min': np.min(data_flat),
        'Max': np.max(data_flat),
        'Mean': np.mean(data_flat),
        'Median': np.median(data_flat),
        'Std': np.std(data_flat),
        'Data Points': len(data_flat)
    }
    
    # 设置图形标题和标签
    plt.title(f'{name} Distribution\nData Coverage Analysis', fontsize=14, fontweight='bold')
    plt.xlabel('Value')
    plt.ylabel('Probability Density')
    plt.grid(True, alpha=0.3)
    
    # 添加统计信息文本框
    stats_text = '\n'.join([f'{key}: {value:.4f}' if isinstance(value, float) else f'{key}: {value}' 
                           for key, value in stats.items()])
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.8),
             fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    # 添加均值线
    plt.axvline(stats['Mean'], color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {stats["Mean"]:.4f}')
    plt.axvline(stats['Median'], color='green', linestyle='--', linewidth=2, 
                label=f'Median: {stats["Median"]:.4f}')
    
    plt.legend()
    plt.tight_layout()
    
    # 保存图片
    filename = f'{output_dir}/{name}_histogram.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"保存图片: {filename}")
    plt.close()  # 关闭图形以释放内存
    
    # 打印统计信息
    print(f"\n{name} Statistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

# 2. 对temperature数据进行特殊分析并保存
print("\n=== Temperature Profile Analysis ===")
print(f"Temperature data shape: {temperature.shape}")

if len(temperature.shape) == 2:
    nprofile, nlayer = temperature.shape
    print(f"Number of profiles: {nprofile}")
    print(f"Number of layers: {nlayer}")
    
    # 计算每层的统计特征
    layer_stats = []
    for layer in range(nlayer):
        layer_data = temperature[:, layer]
        layer_stats.append({
            'layer': layer,
            'min': np.min(layer_data),
            'max': np.max(layer_data),
            'mean': np.mean(layer_data),
            'std': np.std(layer_data)
        })
    
    # 创建二维直方图/热图
    plt.figure(figsize=(12, 8))
    
    # 准备数据
    x_values = temperature.flatten()
    y_values = np.repeat(np.arange(nlayer), nprofile)
    
    # 创建二维直方图
    plt.hexbin(x_values, y_values, gridsize=50, cmap='viridis', bins='log')
    plt.colorbar(label='Log10(Count)')
    
    # 绘制每层的平均值红线
    layer_means = [stats['mean'] for stats in layer_stats]
    plt.plot(layer_means, np.arange(nlayer), 'r-', linewidth=3, label='Layer Mean')
    
    plt.xlabel('Temperature Value')
    plt.ylabel('Layer Index')
    plt.title('Temperature Profile 2D Distribution\n(Red line shows layer means)', 
              fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存二维直方图
    filename_2d = f'{output_dir}/temperature_2d_distribution.png'
    plt.savefig(filename_2d, dpi=300, bbox_inches='tight')
    print(f"保存图片: {filename_2d}")
    plt.close()
    
    # 绘制每层统计特征的曲线图
    plt.figure(figsize=(12, 8))
    
    layers = np.arange(nlayer)
    mins = [stats['min'] for stats in layer_stats]
    maxs = [stats['max'] for stats in layer_stats]
    means = [stats['mean'] for stats in layer_stats]
    
    plt.plot(means, layers, 'ro-', linewidth=2, markersize=4, label='Mean')
    plt.fill_betweenx(layers, mins, maxs, alpha=0.3, color='gray', label='Min-Max Range')
    
    plt.xlabel('Temperature Value')
    plt.ylabel('Layer Index')
    plt.title('Temperature Profile Statistics by Layer', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存统计曲线图
    filename_stats = f'{output_dir}/temperature_layer_statistics.png'
    plt.savefig(filename_stats, dpi=300, bbox_inches='tight')
    print(f"保存图片: {filename_stats}")
    plt.close()
    
    # 打印各层统计摘要
    print("\nTemperature Layer Statistics (前5层和后5层):")
    print("Layer\tMin\t\tMax\t\tMean\t\tStd")
    print("-" * 60)
    
    for i, stats in enumerate(layer_stats):
        if i < 5 or i >= nlayer - 5:
            print(f"{stats['layer']}\t{stats['min']:.2f}\t\t{stats['max']:.2f}\t\t{stats['mean']:.2f}\t\t{stats['std']:.2f}")
        if i == 5 and nlayer > 10:
            print("...\t...\t\t...\t\t...\t\t...")

else:
    print("Temperature data is not 2D, using standard histogram...")
    # 如果temperature不是二维数据，使用标准直方图
    plt.figure(figsize=(10, 6))
    
    data_flat = temperature.flatten()
    n, bins, patches = plt.hist(data_flat, bins=50, alpha=0.7, color='lightcoral', 
                               edgecolor='black', density=True)
    
    stats = {
        'Min': np.min(data_flat),
        'Max': np.max(data_flat),
        'Mean': np.mean(data_flat),
        'Median': np.median(data_flat),
        'Std': np.std(data_flat)
    }
    
    plt.title('Temperature Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Temperature Value')
    plt.ylabel('Probability Density')
    plt.grid(True, alpha=0.3)
    
    stats_text = '\n'.join([f'{key}: {value:.4f}' for key, value in stats.items()])
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.8),
             fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.axvline(stats['Mean'], color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {stats["Mean"]:.4f}')
    plt.legend()
    plt.tight_layout()
    
    # 保存temperature直方图
    filename_temp = f'{output_dir}/temperature_histogram.png'
    plt.savefig(filename_temp, dpi=300, bbox_inches='tight')
    print(f"保存图片: {filename_temp}")
    plt.close()

# 保存统计摘要到文本文件
print("\n=== 保存统计摘要 ===")
summary_filename = f'{output_dir}/data_statistics_summary.txt'
with open(summary_filename, 'w', encoding='utf-8') as f:
    f.write("数据统计摘要\n")
    f.write("=" * 50 + "\n\n")
    
    # 写入各变量统计
    for name, data in data_dict.items():
        data_flat = data.flatten()
        f.write(f"{name}:\n")
        f.write(f"  数据形状: {data.shape}\n")
        f.write(f"  最小值: {np.min(data_flat):.6f}\n")
        f.write(f"  最大值: {np.max(data_flat):.6f}\n")
        f.write(f"  平均值: {np.mean(data_flat):.6f}\n")
        f.write(f"  中位数: {np.median(data_flat):.6f}\n")
        f.write(f"  标准差: {np.std(data_flat):.6f}\n")
        f.write(f"  数据点数: {len(data_flat)}\n\n")
    
    # 写入temperature特殊统计
    f.write("Temperature Profile Analysis:\n")
    f.write(f"  数据形状: {temperature.shape}\n")
    if len(temperature.shape) == 2:
        f.write(f"  廓线数量: {temperature.shape[0]}\n")
        f.write(f"  层数: {temperature.shape[1]}\n")
        f.write(f"  总数据点数: {temperature.size}\n")

print(f"保存统计摘要: {summary_filename}")
print(f"\n=== 分析完成 ===")
print(f"所有结果已保存到 '{output_dir}' 目录")
print("生成的图片文件:")
for file in os.listdir(output_dir):
    if file.endswith('.png'):
        print(f"  - {file}")