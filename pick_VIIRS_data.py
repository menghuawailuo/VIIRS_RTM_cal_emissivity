import numpy as np
import h5py
import netCDF4 as nc
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random
from scipy.spatial import KDTree
import time
import os
from typing import List, Dict, Tuple
from dataclasses import dataclass
import glob
import re
from pathlib import Path
from tqdm import tqdm  # 新增：进度条库


def get_filtered_files(folder_dir):
    all_files = []
    duplicate_pattern = re.compile(r'\(\d+\)\.nc$')  # 过滤带(数字)的重复文件
    for root, dirs, files in os.walk(folder_dir):
        for file in files:
            if file.endswith(".nc") and not duplicate_pattern.search(file):
                file_path = os.path.join(root, file)
                all_files.append(file_path)
    return all_files
def time_list_gen(start_date_str, end_date_str):
    """
    生成起始时间到终止时间之间的时间列表，包含每个月的1号和15号
    
    参数:
        start_date_str (str): 起始时间节点，格式为'YYYYMMDD'
        end_date_str (str): 终止时间节点，格式为'YYYYMMDD'
        
    返回:
        list: 时间字符串列表，每个元素为'YYYYMMDD'格式，包含指定范围内每月1号和15号
    """
    # 解析起始日期和终止日期
    start_date = datetime.strptime(start_date_str, '%Y%m%d')
    end_date = datetime.strptime(end_date_str, '%Y%m%d')
    
    # 确保起始日期不晚于终止日期
    if start_date > end_date:
        raise ValueError("起始时间不能晚于终止时间")
    
    time_list = []
    current_year = start_date.year
    current_month = start_date.month
    
    # 循环处理每个月，直到超过终止日期所在的年月
    while (current_year, current_month) <= (end_date.year, end_date.month):
        # 处理当月1号
        first_day = datetime(current_year, current_month, 1)
        if start_date <= first_day <= end_date:
            time_list.append(first_day.strftime('%Y%m%d'))
        
        # 处理当月15号
        fifteenth_day = datetime(current_year, current_month, 15)
        if start_date <= fifteenth_day <= end_date:
            time_list.append(fifteenth_day.strftime('%Y%m%d'))
        
        # 移动到下个月
        current_month += 1
        if current_month > 12:
            current_month = 1
            current_year += 1
    
    return time_list


def extract_matching_id(filename):
    """提取文件名核心标识（如A2022046.0000）用于文件匹配"""
    basename = os.path.splitext(os.path.basename(filename))[0]
    match = re.search(r'A\d{7}\.\d{4}', basename)  # A+7位数字+点+4位数字
    if match:
        return match.group()
    return None

def find_matching_files(target_file, candidate_files):
    """根据核心标识匹配对应的文件"""
    target_id = extract_matching_id(target_file)
    if not target_id:
        return []
    return [file for file in candidate_files if extract_matching_id(file) == target_id]

def time_match(time_L1A):
    time = datetime.strptime(time_L1A, '%Y-%m-%d %H:%M:%S.%f')
    original_minute = time.minute
    adjusted_minute = (original_minute // 10) * 10  # 取整十

    # 替换分钟并格式化输出
    dt_adjusted = time.replace(minute=adjusted_minute)
    result = dt_adjusted.strftime('%Y%m%d%H%M%S')

    return result
def convert_to_object_str(arr: np.ndarray) -> np.ndarray:
    """
    将 NumPy 固定长度 Unicode 字符串数组（<U32 等）转换为 object 类型字符串数组
    确保 HDF5 保存时可兼容变长字符串格式
    """
    if arr.dtype.kind == 'U':  # 若为固定长度 Unicode 类型
        return arr.astype(object)  # 转换为 object 类型（变长字符串）
    return arr  # 其他类型保持不变
def read_single_file_data(l1b02_file, l1b03_file, cldmsk_file, SST_dir,sample_size=1000) -> Dict[str, np.ndarray]:
    """
    读取单个文件组（L1B02+L1B03+CLDMSK）的数据，返回随机采样后的样本
    
    返回：
        包含样本数据和来源文件路径的字典，无有效数据时返回空字典
    """
    try:
        with nc.Dataset(l1b02_file) as VIIRS_102_data, \
             nc.Dataset(l1b03_file) as VIIRS_103_data, \
             nc.Dataset(cldmsk_file) as VIIRS_CLDMSK_data:

            # 读取核心数据组
            start_time = VIIRS_102_data.StartTime
            sst_file_matchtime = time_match(start_time)
            sst_file = SST_dir  + "\\" + sst_file_matchtime + "-STAR-L2P_GHRSST-SSTsubskin-VIIRS_NPP-ACSPO_V2.80-v02.0-fv01.0.nc"
            # VIIRS_SST_data = nc.Dataset(sst_file)
            
            observation_data = VIIRS_102_data.groups.get("observation_data")
            location_data = VIIRS_103_data.groups.get("geolocation_data")
            cldmsk_data = VIIRS_CLDMSK_data.groups.get("geophysical_data")
            
            if not all([observation_data, location_data, cldmsk_data]):
                print(f"警告：{l1b02_file} 数据组缺失，跳过")
                return {}

            # 读取并裁剪数据（按原逻辑保留1008:2192列）
            M15 = observation_data.variables.get("M15")[:]
            M16 = observation_data.variables.get("M16")[:]
            Clear_Sky_Confidence = cldmsk_data.variables["Clear_Sky_Confidence"][:]
            longitude = location_data.variables.get("longitude")[:]
            latitude = location_data.variables.get("latitude")[:]
            sza = location_data.variables.get("sensor_zenith")[:]
            saa = location_data.variables.get("sensor_azimuth")[:]
            solarza = location_data.variables.get("solar_zenith")[:]
            solaraa = location_data.variables.get("solar_azimuth")[:]
            land_water_mask = location_data.variables.get("land_water_mask")[:]
            # ice_flag = VIIRS_SST_data.variables.get("sea_ice_fraction")[0,:,:]
            # ice_lat = VIIRS_SST_data.variables.get("latitude")
            # ice_lon = VIIRS_SST_data.variables.get("longitude")

            #其中land_water_mask = 7时为有效数据，请你补充数据挑选控制

            # 数据质量控制（清除无效值）
            valid_mask = (Clear_Sky_Confidence >= 1) & \
                         (~np.isnan(M15)) & (~np.isnan(M16)) & \
                         (~np.isnan(longitude)) & (~np.isnan(latitude)) & \
                         (land_water_mask == 7)

            clear_indices = np.where(valid_mask)
            total_valid = len(clear_indices[0])

            print(total_valid)

            if total_valid == 0:
                print(f"警告：{l1b02_file} 无有效数据，跳过")
                return {}

            # 随机采样（不足样本量时取全部）
            actual_sample_size = min(sample_size, total_valid)
            random_idx = np.random.choice(total_valid, actual_sample_size, replace=False)

            # 提取采样后的数据 + 关键修改：转换字符串类型为object
            sample = {
                # 时间信息（转换为object类型字符串，避免<U32）
                "time": convert_to_object_str(np.full(actual_sample_size, start_time, dtype=object)),
                # 地理与辐射数据（数值类型无需修改）
                "longitude": longitude[clear_indices][random_idx],
                "latitude": latitude[clear_indices][random_idx],
                "M15": M15[clear_indices][random_idx],
                "M16": M16[clear_indices][random_idx],
                "sensor_zenith": sza[clear_indices][random_idx],
                "sensor_azimuth": saa[clear_indices][random_idx],
                "solar_zenith": solarza[clear_indices][random_idx],
                "solar_azimuth": solaraa[clear_indices][random_idx],
                # 溯源信息（文件路径可能为<U32类型，需转换为object）
                "source_l1b02": convert_to_object_str(np.full(actual_sample_size, l1b02_file, dtype=object)),
                "source_l1b03": convert_to_object_str(np.full(actual_sample_size, l1b03_file, dtype=object)),
                "source_cldmsk": convert_to_object_str(np.full(actual_sample_size, cldmsk_file, dtype=object)),
                "sst_file": convert_to_object_str(np.full(actual_sample_size, sst_file, dtype=object))
            }

            print(f"成功读取 {l1b02_file}：{actual_sample_size} 个有效样本")
            return sample

    except Exception as e:
        print(f"读取文件 {l1b02_file} 出错：{str(e)}，跳过")
        return {}

def forward_pick_VIIRS(date,
                       L1B02_files, 
                       L1B03_files, 
                       CLDMSK_files,
                       SST_dir,
                       num_target_files=100, 
                       sample_per_file=1000, 
                       save_dir="output_data") -> str:
    
    # 1. 初始化参数与存储列表
    all_samples = {}  # 存储所有文件的样本（key: 变量名，value: 所有样本的数组）
    selected_count = 0  # 已成功处理的文件数量
    total_sample_count = 0  # 总样本数量

    # 2. 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)

    # 3. 随机选择不重复的L1B02文件（最多num_target_files个）
    actual_select_count = min(num_target_files, len(L1B02_files))
    selected_l1b02 = random.sample(L1B02_files, actual_select_count)
    print(f"\n=== 开始处理 {actual_select_count} 个文件 ===")

    start_time = time.time()

    # 4. 使用tqdm创建进度条
    progress_bar = tqdm(
        selected_l1b02, 
        desc=f"处理{date}数据", 
        unit="file",
        ncols=100  # 进度条宽度
    )
    
    # 5. 循环处理每个选中的L1B02文件
    for l1b02_file in progress_bar:
        if selected_count >= num_target_files:
            break  # 达到目标数量则停止

        # 更新进度条描述
        progress_bar.set_description(f"处理{date}数据 [{selected_count+1}/{actual_select_count}]")

        # 匹配对应的L1B03和CLDMSK文件
        matching_l1b03 = find_matching_files(l1b02_file, L1B03_files)
        matching_cldmsk = find_matching_files(l1b02_file, CLDMSK_files)

        # 跳过匹配失败的文件
        if len(matching_l1b03) != 1 or len(matching_cldmsk) != 1:
            # 在进度条后显示警告信息
            progress_bar.write(f"匹配失败：{os.path.basename(l1b02_file)}（L1B03:{len(matching_l1b03)}个, CLDMSK:{len(matching_cldmsk)}个），跳过")
            continue
        

        # 读取当前文件的样本（已在read_single_file_data中处理字符串类型）
        single_sample = read_single_file_data(
            l1b02_file=l1b02_file,
            l1b03_file=matching_l1b03[0],
            cldmsk_file= matching_cldmsk[0],
            SST_dir = SST_dir,
            sample_size = sample_per_file
        )

        if not single_sample:
            continue  # 无有效样本则跳过

        # 6. 累积样本到总列表（首次初始化，后续拼接）
        if not all_samples:
            # 首次处理：用第一个文件的样本初始化所有变量的列表
            all_samples = {key: [val] for key, val in single_sample.items()}
        else:
            # 后续处理：拼接每个变量的数组
            for key, val in single_sample.items():
                all_samples[key].append(val)

        # 更新计数
        selected_count += 1
        current_samples = len(single_sample["M15"])  # 当前文件样本数
        total_sample_count += current_samples
        
        # 更新进度条后缀信息
        elapsed_time = time.time() - start_time
        files_per_second = selected_count / elapsed_time if elapsed_time > 0 else 0
        progress_bar.set_postfix(
            files=f"{selected_count}/{actual_select_count}", 
            samples=total_sample_count,
            speed=f"{files_per_second:.2f} files/s"
        )

    # 关闭进度条
    progress_bar.close()
    
    # 计算总耗时
    total_time = time.time() - start_time
    print(f"文件处理完成，耗时: {total_time:.2f}秒，平均速度: {selected_count/total_time:.2f} 文件/秒")

    # 7. 检查是否有有效样本可保存
    if not all_samples or selected_count == 0:
        print("=== 无有效样本可保存，跳过HDF5生成 ===")
        return ""

    # 8. 合并所有样本（将列表中的多个数组拼接为单个大数组）
    print("正在合并样本数据...")
    merge_start = time.time()
    merged_data = {key: np.concatenate(arr_list, axis=0) for key, arr_list in all_samples.items()}
    merge_time = time.time() - merge_start
    print(f"数据合并完成，耗时: {merge_time:.2f}秒")

    # 9. 生成HDF5文件名（包含时间戳和样本信息，确保唯一性）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    h5_filename = f"{date}_viirs_100files_merged_{selected_count}files_{total_sample_count}samples_{timestamp}.h5"
    h5_save_path = os.path.join(save_dir, h5_filename)

    # 10. 保存到HDF5文件（启用gzip压缩减少体积）
    print("正在保存HDF5文件...")
    save_start = time.time()
    try:
        with h5py.File(h5_save_path, 'w') as h5file:
            # 创建主数据组
            main_group = h5file.create_group("viirs_merged_data")

            # 逐个保存变量（关键：object类型字符串用vlen=str兼容）
            for key, data in merged_data.items():
                if data.dtype.kind == 'O':  # 处理object类型（已转换为变长字符串）
                    main_group.create_dataset(
                        name=key,
                        data=data,
                        dtype=h5py.special_dtype(vlen=str),  # 明确指定变长字符串类型
                        compression="gzip",
                        compression_opts=4  # 压缩级别（1-9，越高压缩率越高）
                    )
                else:  # 数值类型（float/int）自动适配
                    main_group.create_dataset(
                        name=key,
                        data=data,
                        compression="gzip",
                        compression_opts=4
                    )

            # 添加元数据（方便后续溯源和分析）
            h5file.attrs["total_processed_files"] = selected_count  # 实际处理的文件数
            h5file.attrs["total_samples"] = total_sample_count  # 总样本数
            h5file.attrs["sample_per_file"] = sample_per_file  # 每个文件的目标采样数
            h5file.attrs["creation_time"] = datetime.now().isoformat()  # 创建时间
            h5file.attrs["processing_time_seconds"] = total_time  # 处理总耗时
            h5file.attrs["valid_mask_criteria"] = "Clear_Sky_Confidence >= 1 and no NaNs in key variables"
            # 修复来源目录获取逻辑（避免L1B02_files为空时报错）
            root_dir = L1B02_files[0].rsplit(os.sep, 2)[0] if L1B02_files else "Unknown"
            h5file.attrs["source_folders"] = root_dir

        save_time = time.time() - save_start
        print(f"\n=== 成功保存！HDF5文件路径：{h5_save_path} ===")
        print(f"=== 统计信息：{selected_count}个文件，{total_sample_count}个样本，变量数：{len(merged_data.keys())} ===")
        print(f"=== 保存耗时: {save_time:.2f}秒，总耗时: {total_time + save_time:.2f}秒 ===")
        return h5_save_path

    except Exception as e:
        print(f"=== 保存HDF5失败：{str(e)} ===")
        if os.path.exists(h5_save_path):
            os.remove(h5_save_path)  # 删除损坏的文件
        return ""
        

if __name__ == '__main__':
    start_date = '20200901'
    end_date = '20200915'
    time_list = time_list_gen(start_date, end_date)

    VIIRS_root_dir = "G:\\VIIRS_DATA\\Raw_Data\\"
    VIIRS_SST_dir = "F:\\VIIRS_SST\\"
    
    num_target_files = 100  # 目标随机挑选的文件数量
    sample_per_file = 500  # 每个文件的采样数量
    save_dir = "picked_output"  # 合并后HDF5的保存目录

    for time_str in tqdm(time_list):

        #20200901_VIIRS_L1B
        VIIRS_current_dir = VIIRS_root_dir + time_str + "_VIIRS_L1B/"

        #0901_VIIRS_L1B_02,0901_VIIRS_L1B_03,0901_VIIRS_NOAA20
        L1B02_dir = VIIRS_current_dir + time_str[4:] + "_VIIRS_L1B_02"
        L1B03_dir = VIIRS_current_dir + time_str[4:] + "_VIIRS_L1B_03"
        CLDMSK_dir = VIIRS_current_dir + time_str[4:] + "_VIIRS_NOAA20"
        SST_dir = VIIRS_SST_dir + time_str

        # 4. 过滤每个子文件夹下的有效NC文件（去除重复文件）
        L1B02_files = get_filtered_files(L1B02_dir)
        L1B03_files = get_filtered_files(L1B03_dir)
        CLDMSK_files = get_filtered_files(CLDMSK_dir)
        SST_files = get_filtered_files(SST_dir)

        # 检查有效文件数量
        print(f"\n子文件夹文件统计")
        print(f"L1B02文件夹（{L1B02_dir}）：{len(L1B02_files)}个有效文件")
        print(f"L1B03文件夹（{L1B03_dir}）：{len(L1B03_files)}个有效文件")
        print(f"CLDMSK文件夹（{CLDMSK_dir}）：{len(CLDMSK_files)}个有效文件")
        print(f"SST文件夹（{SST_dir}）：{len(SST_files)}个有效文件")

        if len(L1B02_files) == 0 or len(L1B03_files) == 0 or len(CLDMSK_files) == 0 or len(SST_files ) == 0:
            print(f"警告：至少一个子文件夹无有效NC文件，跳过时间段")
            continue


        #加载数据，随机挑选 L1B02_files 中的一些文件，开始进行数据处理，挑选100个文件
        forward_pick_VIIRS(
            time_str,
            L1B02_files = L1B02_files,
            L1B03_files = L1B03_files,
            CLDMSK_files = CLDMSK_files,
            SST_dir = SST_dir,
            num_target_files = num_target_files,
            sample_per_file = sample_per_file,
            save_dir=save_dir
        )





    
