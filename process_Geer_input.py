import numpy as np
import os

# 配置路径参数
GEER_INPUT_DIR = "./Geer_input/"
CRTM_DATA_PATH = "./CRTM_input/profile_0.txt"
VIIRS_DATA_PATH = "./VIIRS_data.txt"

# 创建输出目录（若已存在则忽略）
os.makedirs(GEER_INPUT_DIR, exist_ok=True)

# 加载原始数据
print("正在加载数据...")
CRTM_input = np.loadtxt(CRTM_DATA_PATH)
VIIRS_data = np.loadtxt(VIIRS_DATA_PATH)

# 验证数据行数一致性（避免筛选时索引不匹配）
if CRTM_input.shape[0] != VIIRS_data.shape[0]:
    raise ValueError(f"CRTM数据与VIIRS数据行数不匹配！CRTM: {CRTM_input.shape[0]}行, VIIRS: {VIIRS_data.shape[0]}行")

# 提取关键数据列
sp = CRTM_input[:, 37]
temperature = CRTM_input[:, 75:112]
skt = CRTM_input[:, -8]
M15 = VIIRS_data[:, 3]
M16 = VIIRS_data[:, 4]
emissivity_11 = CRTM_input[:,-2]
emissivity_12 = CRTM_input[:,-1]
wind = VIIRS_data[:, -7]


# 生成筛选掩码（保留sp<=1000的有效数据）
valid_mask = sp > 1000
total_count = len(valid_mask)
valid_count = valid_mask.sum()
invalid_count = total_count - valid_count

print(f"数据筛选完成：原始数据共{total_count}条，有效数据{valid_count}条，剔除异常数据{invalid_count}条")

# 筛选所有相关数据
filtered_temperature = temperature[valid_mask]
filtered_skt = skt[valid_mask]
filtered_M15 = M15[valid_mask]
filtered_M16 = M16[valid_mask]
filtered_sp = sp[valid_mask]  
filtered_emissivity_11 = emissivity_11[valid_mask]
filtered_emissivity_12 = emissivity_12[valid_mask]
filtered_wind = wind[valid_mask]

# 保存筛选后的数据到Geer_input目录
save_params = {
    "fmt": "%.6f",  # 科学计数法保存，保留6位小数
    "delimiter": " "  # 空格分隔（可根据需求修改为逗号等）
}

# 保存温度剖面数据（75-111列，共36个气压层）
np.savetxt(
    os.path.join(GEER_INPUT_DIR, "temperature.txt"),
    filtered_temperature,
    **save_params
)

# 保存地表温度数据
np.savetxt(
    os.path.join(GEER_INPUT_DIR, "skt.txt"),
    filtered_skt.reshape(-1, 1),  # 转为列向量保存
    **save_params
)

# 保存VIIRS M15通道数据
np.savetxt(
    os.path.join(GEER_INPUT_DIR, "M15.txt"),
    filtered_M15.reshape(-1, 1),
    **save_params
)

# 保存VIIRS M16通道数据
np.savetxt(
    os.path.join(GEER_INPUT_DIR, "M16.txt"),
    filtered_M16.reshape(-1, 1),
    **save_params
)

# 可选：保存筛选后的sp值用于验证
np.savetxt(
    os.path.join(GEER_INPUT_DIR, "sp.txt"),
    filtered_sp.reshape(-1, 1),
    **save_params
)

np.savetxt(
    os.path.join(GEER_INPUT_DIR, "emissivity_11.txt"),
    filtered_emissivity_11.reshape(-1, 1),
    **save_params
)


np.savetxt(
    os.path.join(GEER_INPUT_DIR, "emissivity_12.txt"),
    filtered_emissivity_12.reshape(-1, 1),
    **save_params
)

np.savetxt(
    os.path.join(GEER_INPUT_DIR, "wind.txt"),
    filtered_wind.reshape(-1, 1),
    **save_params
)

print(f"所有筛选后的数据已保存至：{GEER_INPUT_DIR}")
print("文件清单：")
print("  - filtered_temperature.txt: 温度剖面数据（36个气压层）")
print("  - filtered_skt.txt: 地表温度数据")
print("  - filtered_M15.txt: VIIRS M15通道数据")
print("  - filtered_M16.txt: VIIRS M16通道数据")
print("  - filtered_emissivity_11.txt: 11号波段发射效率数据")
print("  - filtered_emissivity_12.txt: 12号波段发射效率数据")
print("  - filtered_wind.txt: 风速数据")
print("  - filtered_sp.txt: 筛选后的sp值（验证用）")