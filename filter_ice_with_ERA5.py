import numpy as np
import h5py
import random
from datetime import datetime
import netCDF4 as nc
from tqdm import tqdm

def check_sea_ice(target_time, target_lat, target_lon):
    """检查指定经纬度和时间是否为非海冰区域（返回0表示非海冰，1表示海冰）"""
    ERA5_ice_dir = r"F:/ERA5/sea_ice_cover/"
    # 处理经度（转为0-360度范围）
    target_lon = target_lon + 360 if target_lon < 0 else target_lon
    if target_lon > 359.75:
        target_lon = 0

    # 解析时间格式
    try:
        target_time_str = target_time.decode('utf-8')[2:-2]
        dt = datetime.strptime(target_time_str, '%Y-%m-%d %H:%M:%S.%f')
        time_str = dt.strftime('%Y%m%d')
        hour = dt.hour
    except Exception as e:
        print(f"时间解析错误: {e}，目标时间: {target_time}")
        return 1  # 解析失败默认视为海冰

    # 读取ERA5海冰数据
    ERA5_ice_file = f"{ERA5_ice_dir}era5_iceflag_{time_str}.nc"
    try:
        with nc.Dataset(ERA5_ice_file, "r") as ds:
            lats = ds.variables['latitude'][:]
            lons = ds.variables['longitude'][:]
            
            # 找到最近的经纬度索引
            lat_idx = np.argmin(np.abs(lats - target_lat))
            lon_idx = np.argmin(np.abs(lons - target_lon))
            
            # 读取海冰覆盖率
            sea_ice_fraction = ds.variables['siconc'][hour, lat_idx, lon_idx].item()
            return 0 if sea_ice_fraction == 0 else 1
    except FileNotFoundError:
        print(f"海冰数据文件不存在: {ERA5_ice_file}")
        return 1  # 文件不存在默认视为海冰
    except Exception as e:
        print(f"读取海冰数据错误: {e}，文件: {ERA5_ice_file}")
        return 1


def main():
    # 配置参数
    input_file = "./VIIRS_data_picked.h5"
    full_output_file = "./VIIRS_full_data.h5"
    sample_output_file = "./VIIRS_non_ice_sample.h5"
    sample_size = 20000

    # 读取原始VIIRS数据
    print("开始读取VIIRS数据...")
    with h5py.File(input_file, 'r') as f:
        group = f['viirs_merged_data']
        # 提取基础信息
        viirs_info = {
            'time': group['time'][:],
            'lat': group['latitude'][:],
            'lon': group['longitude'][:],
        }
        # 保存所有数据集名称（用于后续复制）
        all_datasets = list(group.keys())
        total_count = len(viirs_info['time'])
        print(f"成功读取VIIRS数据，共{total_count}条记录")

    # 检查数据完整性
    if not (len(viirs_info['time']) == len(viirs_info['lat']) == len(viirs_info['lon'])):
        print("错误：时间、纬度、经度数组长度不一致")
        print(f"时间长度：{len(viirs_info['time'])}")
        print(f"纬度长度：{len(viirs_info['lat'])}")
        print(f"经度长度：{len(viirs_info['lon'])}")
        return

    # 筛选非海冰数据索引
    print("\n开始筛选非海冰数据...")
    non_ice_indices = []
    for i in tqdm(range(total_count), desc="处理进度"):
        try:
            # 检查是否为非海冰
            if check_sea_ice(viirs_info['time'][i], viirs_info['lat'][i], viirs_info['lon'][i]) == 0:
                non_ice_indices.append(i)
        except Exception as e:
            print(f"\n处理索引{i}时出错: {e}")
            continue

    # 统计结果
    ice_count = total_count - len(non_ice_indices)
    non_ice_count = len(non_ice_indices)
    print(f"\n筛选完成：")
    print(f"总记录数：{total_count}")
    print(f"海冰数据：{ice_count}条")
    print(f"非海冰数据：{non_ice_count}条")

    # 保存完整数据（所有条目）
    print("\n正在保存完整数据...")
    with h5py.File(full_output_file, 'w') as f_full:
        group_full = f_full.create_group('viirs_merged_data')
        with h5py.File(input_file, 'r') as f_in:
            in_group = f_in['viirs_merged_data']
            for name in tqdm(all_datasets, desc="复制完整数据集"):
                # 处理字符串类型
                data = in_group[name][:]
                if data.dtype.kind in ['U', 'S']:
                    if data.dtype.kind == 'U':
                        data = np.array([s.encode('utf-8') for s in data], dtype='S')
                group_full.create_dataset(name, data=data)
    print(f"完整数据已保存至：{full_output_file}")

    # 保存非海冰样本
    if non_ice_count >= sample_size:
        print(f"\n从{non_ice_count}条非海冰数据中随机选择{sample_size}条...")
        selected_indices = random.sample(non_ice_indices, sample_size)
        selected_indices.sort()  # 保持索引有序

        print("正在保存非海冰样本...")
        with h5py.File(sample_output_file, 'w') as f_sample:
            group_sample = f_sample.create_group('viirs_merged_data')
            with h5py.File(input_file, 'r') as f_in:
                in_group = f_in['viirs_merged_data']
                for name in tqdm(all_datasets, desc="复制样本数据集"):
                    # 根据选中的索引提取数据
                    selected_data = in_group[name][selected_indices]
                    # 处理字符串类型
                    if selected_data.dtype.kind in ['U', 'S']:
                        if selected_data.dtype.kind == 'U':
                            selected_data = np.array([s.encode('utf-8') for s in selected_data], dtype='S')
                    group_sample.create_dataset(name, data=selected_data)
        print(f"非海冰样本已保存至：{sample_output_file}")
    else:
        print(f"\n警告：非海冰数据仅{non_ice_count}条，不足{sample_size}条，无法生成样本文件")


if __name__ == "__main__":
    main()