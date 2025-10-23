import h5py
from tqdm import tqdm
from datetime import datetime
import numpy as np
import netCDF4 as nc
import os
from scipy.interpolate import RegularGridInterpolator
from collections import OrderedDict


class ERA5_data_reader:
    """优化后的ERA5数据读取类（动态释放内存）"""
    _file_cache = OrderedDict()  # 有序字典维护缓存，格式: {(file_type, date, hour): dataset}
    _max_cache_size = 3  # 最大缓存文件数（根据内存调整）
    _emissivity_interp = None
    _co2_data = None
    _current_single_key = None
    _current_pressure_key = None

    def __init__(self, era5_file_dir): 
        self.era5_file_dir = era5_file_dir
        self.era5_single_file_dir = os.path.join(era5_file_dir, "single_levels/")
        self.era5_pressure_file_dir = os.path.join(era5_file_dir, "pressure_levels/")
        self.era5_CO2_file = "./co2_levtype_pl.nc"
        self.era5_emissivity_file = "./ARCWideangleEmissivitySeaWater.nc"
        self._init_global_resources()
        
        # 初始化变量存储
        self.era5_single = None
        self.era5_pressure = None
        self.era5_lon = None
        self.era5_lat = None

    def _init_global_resources(self):
        """初始化全局共享资源（仅一次）"""
        if ERA5_data_reader._co2_data is None:
            with nc.Dataset(self.era5_CO2_file, 'r') as f:
                ERA5_data_reader._co2_data = np.array(f.variables['co2'][:])
        
        if ERA5_data_reader._emissivity_interp is None:
            with nc.Dataset(self.era5_emissivity_file) as f:
                emissivity = f.variables['emissivity'][:]
                temp_points = f.variables['temperature'][:]
                wind_points = f.variables['wind_speed'][:]
                wavenum_points = f.variables['wavenumber'][:]
                angle_points = f.variables['view_angle'][:]
            ERA5_data_reader._emissivity_interp = RegularGridInterpolator(
                (temp_points, wind_points, wavenum_points, angle_points),
                emissivity,
                method='linear',
                bounds_error=False,
                fill_value=None
            )

    def read_ERA5_data(self, match_time):
        """读取ERA5数据（动态缓存管理）"""
        target_date = match_time.strftime("%Y%m%d")
        target_hour = match_time.hour
        single_key = ('single', target_date, 0)
        pressure_key = ('pressure', target_date, target_hour)
        
        # 数据未变化，无需重新加载
        if (self._current_single_key == single_key and 
            self._current_pressure_key == pressure_key):
            return True
        
        # 读取单层级文件
        if single_key not in self._file_cache:
            single_file = os.path.join(self.era5_single_file_dir, f"era5_single_{target_date}.nc")
            if not os.path.exists(single_file):
                print(f"Warning: ERA5 single level file not found: {single_file}")
                return False
            self._trim_cache()  # 缓存满时释放最早文件
            self._file_cache[single_key] = nc.Dataset(single_file)
        self._file_cache.move_to_end(single_key)  # 标记为最近使用
        
        # 读取气压层文件
        if pressure_key not in self._file_cache:
            pressure_file = os.path.join(self.era5_pressure_file_dir, f"era5_pressure_{target_date}{target_hour:02d}.nc")
            if not os.path.exists(pressure_file):
                print(f"Warning: ERA5 pressure level file not found: {pressure_file}")
                return False
            self._trim_cache()  # 缓存满时释放最早文件
            self._file_cache[pressure_key] = nc.Dataset(pressure_file)
        self._file_cache.move_to_end(pressure_key)  # 标记为最近使用
        
        # 更新当前数据集
        self.era5_single = self._file_cache[single_key]
        self.era5_pressure = self._file_cache[pressure_key]
        self._current_single_key = single_key
        self._current_pressure_key = pressure_key
        
        # 提取经纬度和变量
        self.era5_lon = self.era5_single.variables['longitude'][:].copy()
        self.era5_lat = self.era5_single.variables['latitude'][:].copy()
        self._load_era5_variables()
        self._cal_CO2(target_hour)
        self._cal_humidity_surface()
        return True

    def _trim_cache(self):
        """缓存满时关闭并删除最早使用的文件"""
        while len(self._file_cache) >= self._max_cache_size:
            oldest_key, oldest_ds = self._file_cache.popitem(last=False)
            oldest_ds.close()
            # print(f"释放缓存: {oldest_key}")  # 调试用，可注释

    def _load_era5_variables(self):
        """加载变量并立即复制到内存（解除文件依赖）"""
        # 单层级变量
        self.skt = self.era5_single.variables['skt'][0, :, :].copy()
        self.u10 = self.era5_single.variables['u10'][0, :, :].copy()
        self.v10 = self.era5_single.variables['v10'][0, :, :].copy()
        self.sp = self.era5_single.variables['sp'][0, :, :].copy()
        self.d2m = self.era5_single.variables['d2m'][0, :, :].copy()
        self.t2m = self.era5_single.variables['t2m'][0, :, :].copy()

        # 气压层变量
        self.pressure_levels = self.era5_pressure.variables['level'][:].copy()
        self.temperature = self.era5_pressure.variables['t'][0, :, :, :].copy()
        self.humidity = self.era5_pressure.variables['q'][0, :, :, :].copy()
        self.ozone = self.era5_pressure.variables['o3'][0, :, :, :].copy()
        self.alt = (self.era5_pressure.variables['z'][0, :, :, :] * 9.80665 * 0.001).copy()

    def _cal_CO2(self, target_hour):
        """向量化计算CO2"""
        co2_temp = ERA5_data_reader._co2_data
        co2 = np.zeros((8, 37, 241, 480), dtype=co2_temp.dtype)
        
        co2[:, 0:11] = co2_temp[:, 0:11]
        co2[:, 11] = (co2_temp[:, 10] + co2_temp[:, 11]) / 2
        co2[:, 12] = co2_temp[:, 11]
        co2[:, 13] = (co2_temp[:, 11] + co2_temp[:, 12]) / 2
        co2[:, 14] = co2_temp[:, 12]
        co2[:, 15] = (co2_temp[:, 12] + co2_temp[:, 13]) / 2
        co2[:, 16] = co2_temp[:, 13]
        co2[:, 17] = co2_temp[:, 14]
        co2[:, 18] = (co2_temp[:, 14] + co2_temp[:, 15]) / 2
        co2[:, 19] = co2_temp[:, 15]
        co2[:, 20] = (co2_temp[:, 15] + co2_temp[:, 16]) / 2
        co2[:, 21] = co2_temp[:, 16]
        co2[:, 22] = (co2_temp[:, 16] + co2_temp[:, 17]) / 2
        co2[:, 23] = co2_temp[:, 17]
        co2[:, 24] = (co2_temp[:, 17] + co2_temp[:, 18]) / 2
        co2[:, 25] = co2_temp[:, 18]
        co2[:, 26] = (co2_temp[:, 18] + co2_temp[:, 19]) / 2
        co2[:, 28] = co2_temp[:, 19]
        co2[:, 30] = co2_temp[:, 20]
        co2[:, 32] = co2_temp[:, 21]
        co2[:, 33] = co2_temp[:, 22]
        co2[:, 34] = co2_temp[:, 23]
        co2[:, 36] = co2_temp[:, 24]
        co2[:, 27] = (co2[:, 26] + co2[:, 28]) / 2
        co2[:, 29] = (co2[:, 28] + co2[:, 30]) / 2
        co2[:, 31] = (co2[:, 30] + co2[:, 32]) / 2
        co2[:, 35] = (co2[:, 34] + co2[:, 36]) / 2
        
        co2_hour = np.int32(np.floor(target_hour / 3 + 0.5)) % 8
        self.CO2 = co2[co2_hour, :, :, :]

    def _cal_humidity_surface(self):
        """向量化计算表面湿度"""
        e = 6.11 * np.exp(5432 * ((1/273.15) - (1/self.d2m)))
        R = 8.314462618
        M_d = 28.97
        M_v = 18.02
        pdry = self.sp - e
        rho_d = (pdry * M_d) / (R * self.t2m)
        rho_v = (e * M_v) / (R * self.t2m)
        q = rho_v / (rho_d + rho_v)
        self.surface_humidity = q * 1000

    def cal_emissivity(self, wavenumber, sza):
        """计算发射率"""
        skt_values = np.array(self.skt_value)
        wind_values = np.sqrt(np.array(self.u10_value)**2 + np.array(self.v10_value)** 2)
        wavenum_arr = np.array(wavenumber)
        
        # 生成插值点
        points = np.zeros((len(skt_values) * len(wavenum_arr), 4))
        idx = 0
        for skt in skt_values:
            for wn in wavenum_arr:
                points[idx] = [skt, wind_values[idx//len(wavenum_arr)], wn, sza]
                idx += 1
        
        emissivity_all = ERA5_data_reader._emissivity_interp(points)
        self.emissivity = emissivity_all[:4*len(wavenum_arr)].tolist()
        
        # 插值点发射率
        interp_skt = self.skt_interpolate
        interp_wind = np.sqrt(self.u10_interpolate**2 + self.v10_interpolate**2)
        interp_points = np.array([[interp_skt, interp_wind, wn, sza] for wn in wavenum_arr])
        self.emissivity_interpolate = ERA5_data_reader._emissivity_interp(interp_points).tolist()

    def interpolate_era5_to_pixel(self, pixel_lon, pixel_lat):
        """插值到像元"""
        pixel_lon_era5 = pixel_lon + 360 if pixel_lon < 0 else pixel_lon
        if pixel_lon_era5 > 359.75:
            pixel_lon_era5 = 0
        pixel_lat_era5 = pixel_lat
        
        # 检查范围
        if (pixel_lon_era5 < self.era5_lon.min() or pixel_lon_era5 > self.era5_lon.max() or
            pixel_lat_era5 < self.era5_lat.min() or pixel_lat_era5 > self.era5_lat.max()):
            print(f"像元({pixel_lon:.2f}, {pixel_lat:.2f})超出ERA5覆盖范围")
            return None
        
        # 计算包围格点
        lon_idx = np.clip(np.searchsorted(self.era5_lon, pixel_lon_era5), 1, len(self.era5_lon)-1)
        lon_i1, lon_i2 = lon_idx - 1, lon_idx
        
        lat_idx = np.clip(np.searchsorted(-self.era5_lat, -pixel_lat_era5), 1, len(self.era5_lat)-1)
        lat_j1, lat_j2 = lat_idx - 1, lat_idx
        
        # 计算权重
        lon1, lon2 = self.era5_lon[lon_i1], self.era5_lon[lon_i2]
        lat1, lat2 = self.era5_lat[lat_j1], self.era5_lat[lat_j2]
        
        dx = (pixel_lon_era5 - lon1) / (lon2 - lon1) if (lon2 - lon1) != 0 else 0.5
        dy = (pixel_lat_era5 - lat1) / (lat2 - lat1) if (lat2 - lat1) != 0 else 0.5
        dx, dy = np.clip(dx, 0, 1), np.clip(dy, 0, 1)

        # 提取4个格点变量
        lat_indices = [lat_j1, lat_j2]
        lon_indices = [lon_i1, lon_i2]
        self.skt_value = [self.skt[j, i] for j in lat_indices for i in lon_indices]
        self.sp_value = [self.sp[j, i] for j in lat_indices for i in lon_indices]
        self.surface_humidity_value = [self.surface_humidity[j, i] for j in lat_indices for i in lon_indices]
        self.u10_value = [self.u10[j, i] for j in lat_indices for i in lon_indices]
        self.v10_value = [self.v10[j, i] for j in lat_indices for i in lon_indices]
        self.t2m_value = [self.t2m[j, i] for j in lat_indices for i in lon_indices]
        
        # 三维变量提取
        self.alt_value = [self.alt[:, j, i] for j in lat_indices for i in lon_indices]
        self.temperature_value = [self.temperature[:, j, i] for j in lat_indices for i in lon_indices]
        self.humidity_value = [self.humidity[:, j, i] for j in lat_indices for i in lon_indices]
        self.ozone_value = [self.ozone[:, j, i] for j in lat_indices for i in lon_indices]
        
        # CO2提取
        lon_idx_co2 = np.round(pixel_lon / 3).astype(int) % 480
        lat_idx_co2 = np.round(pixel_lat / 3).astype(int) % 241
        self.CO2_value = [self.CO2[:, lat_idx_co2, lon_idx_co2] for _ in range(4)]
        
        # 计算插值结果
        self.skt_interpolate = double_cross_interpolate(self.skt, lat_j1, lon_i1, lat_j2, lon_i2, dx, dy)
        self.temperature_interpolate = double_cross_interpolate(self.temperature, lat_j1, lon_i1, lat_j2, lon_i2, dx, dy)
        self.u10_interpolate = double_cross_interpolate(self.u10, lat_j1, lon_i1, lat_j2, lon_i2, dx, dy)
        self.v10_interpolate = double_cross_interpolate(self.v10, lat_j1, lon_i1, lat_j2, lon_i2, dx, dy)
        
        return dx, dy

    @classmethod
    def close_all(cls):
        """关闭所有缓存文件"""
        for ds in cls._file_cache.values():
            ds.close()
        cls._file_cache.clear()


def double_cross_interpolate(data, lat_j1, lon_i1, lat_j2, lon_i2, dx, dy):
    """双线性插值"""
    if data.ndim == 2:
        v11, v12 = data[lat_j1, lon_i1], data[lat_j2, lon_i1]
        v21, v22 = data[lat_j1, lon_i2], data[lat_j2, lon_i2]
    elif data.ndim == 3:
        v11, v12 = data[:, lat_j1, lon_i1], data[:, lat_j2, lon_i1]
        v21, v22 = data[:, lat_j1, lon_i2], data[:, lat_j2, lon_i2]
    else:
        raise ValueError(f"不支持的维度: {data.ndim}")
    v1 = v11 * (1 - dx) + v21 * dx
    v2 = v12 * (1 - dx) + v22 * dx
    return v1 * (1 - dy) + v2 * dy


def write_CRTM_profile(save_root, filename, profile):
    """写入CRTM廓线"""
    with open(os.path.join(save_root, filename), "a") as f:
        _write_profile_line(f, profile)

def _write_profile_line(f, profile):
    """写入单行廓线数据"""
    sp = profile.sp / 100
    p_level = np.append(profile.pressure, sp)
    Temperature1 = profile.temperature
    humidity1 = profile.humidity * 1e3
    co2 = profile.co2 * 1e3
    ozone1 = profile.o3 * 1e3
    skt = profile.skt
    u10, v10 = profile.u10, profile.v10
    sza = profile.sat_zenith

    emissivity = np.array([
        profile.emissivity[0], profile.emissivity[0],
        profile.emissivity[0], profile.emissivity[0],
        profile.emissivity[1]
    ])
    
    p_layer = (p_level[:-1] + p_level[1:]) / 2
    wind_speed = np.sqrt(u10**2 + v10**2)
    wind_theta_deg = np.rad2deg(np.arctan2(v10, u10)) % 360
    
    data = [
        p_level, p_layer, Temperature1, humidity1, co2, ozone1,
        np.array([sza]), np.array([skt]), np.array([wind_speed]), 
        np.array([wind_theta_deg]), emissivity
    ]
    flattened = np.concatenate([x.flatten() for x in data])
    f.write("   ".join([f"{x:.6f}" for x in flattened]) + "\n")


def write_VIIRS_data(save_filename, data_list):
    """写入VIIRS数据"""
    with open(save_filename, "a") as f:
        lines = []
        for item in data_list:
            idx, lat, lon, m15, m16, sza, saa, solarza, solaraa, dx, dy = item
            lines.append(
                f"{idx}   {lat:.3f}   {lon:.3f}   {m15:.5f}   {m16:.5f}   "
                f"{sza:.3f}   {saa:.3f}   {solarza:.3f}   {solaraa:.3f}    "
                f"{dx:.4f}    {dy:.4f}\n"
            )
        f.writelines(lines)


def fix(raw_bytes):
    """字节处理"""
    try:
        return raw_bytes.decode('utf-8')[2:-1]
    except:
        return ""


def read_picked_viirs():
    """读取VIIRS数据"""
    VIIRS_data = "./VIIRS_final.h5"
    required_datasets = [
        'M15', 'M16', 'latitude', 'longitude',
        'sensor_azimuth', 'sensor_zenith',
        'solar_azimuth', 'solar_zenith', 'time'
    ]

    viirs_data = {}
    with h5py.File(VIIRS_data, 'r') as f:
        group = f['viirs_merged_data']
        for name in tqdm(required_datasets, desc="读取VIIRS数据集"):
            if name not in group:
                print(f"警告：数据集 '{name}' 不存在，已跳过")
                continue
            data = group[name][:]
            if name == 'time':
                data = np.array([t.decode().strip("b'") for t in data], dtype=str)
            viirs_data[name] = data
    print(f"数据读取完成，共加载 {len(viirs_data)} 个数据集")
    return viirs_data


class Profile:
    """廓线数据类"""
    def __init__(self):
        pass

    def set_data(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)
        if 'pressure' in kwargs:
            self._cal_half_pressure()

    def _cal_half_pressure(self):
        self.half_pressure = np.zeros(len(self.pressure))
        self.half_pressure[0] = 0.5
        self.half_pressure[1:] = (self.pressure[:-1] + self.pressure[1:]) / 2


def main():
    # 初始化目录
    os.makedirs("./CRTM_input/", exist_ok=True)
    ERA5_root_dir = "F:/ERA5/"  # 请根据实际路径修改
    viirs_data = read_picked_viirs()
    total_samples = len(viirs_data['time']) if 'time' in viirs_data else 0
    print(f"总样本数: {total_samples}")
    
    # 处理参数（根据内存调整）
    max_samples = min(total_samples, 500000)  # 最大处理样本数
    batch_size = 100  # 每处理50个样本写入一次并清理内存
    
    # 创建ERA5读取器（单实例复用）
    era5_reader = ERA5_data_reader(ERA5_root_dir)
    
    # 临时存储结果
    viirs_results = []
    crtm_results = [[] for _ in range(4)]
    
    # 单进程处理
    for idx in tqdm(range(max_samples), desc="处理样本"):
        # idx = 2301
        try:
            # 提取当前样本数据
            current_data = {
                'time': viirs_data['time'][idx],
                'latitude': viirs_data['latitude'][idx],
                'longitude': viirs_data['longitude'][idx],
                'sensor_azimuth': viirs_data['sensor_azimuth'][idx],
                'sensor_zenith': viirs_data['sensor_zenith'][idx],
                'solar_azimuth': viirs_data['solar_azimuth'][idx],
                'solar_zenith': viirs_data['solar_zenith'][idx],
                'M15': viirs_data['M15'][idx],
                'M16': viirs_data['M16'][idx]
            }
            time_obj = datetime.strptime(current_data['time'], "%Y-%m-%d %H:%M:%S.%f")
            
            # 读取ERA5数据（自动判断是否复用）
            if not era5_reader.read_ERA5_data(time_obj):
                continue
            
            # 插值计算
            dx, dy = era5_reader.interpolate_era5_to_pixel(
                current_data['longitude'], current_data['latitude']
            )
            if dx is None:
                continue
            
            # 计算发射率
            wavenumber = [933.7492975976578, 845.002523551373]
            era5_reader.cal_emissivity(wavenumber, current_data['sensor_zenith'])
            
            # 保存VIIRS结果
            viirs_line = (
                idx, current_data['latitude'], current_data['longitude'],
                current_data['M15'], current_data['M16'], current_data['sensor_zenith'],
                current_data['sensor_azimuth'], current_data['solar_zenith'],
                current_data['solar_azimuth'], dx, dy
            )
            viirs_results.append(viirs_line)
            
            # 生成CRTM廓线
            for k in range(4):
                profile = Profile()
                profile.set_data(
                    pressure=era5_reader.pressure_levels,
                    temperature=era5_reader.temperature_value[k],
                    humidity=era5_reader.humidity_value[k],
                    co2=era5_reader.CO2_value[k],
                    o3=era5_reader.ozone_value[k],
                    t2m=era5_reader.t2m_value[k],
                    q2m=era5_reader.surface_humidity_value[k],
                    u10=era5_reader.u10_value[k],
                    v10=era5_reader.v10_value[k],
                    wind_fetch=100000,
                    skt=era5_reader.skt_value[k],
                    sp=era5_reader.sp_value[k],
                    salinity=34.0,
                    emissivity=[era5_reader.emissivity[2*k], era5_reader.emissivity[2*k+1]],
                    surface_type=1,
                    water_type=1,
                    elevation=0,
                    latitude=current_data['latitude'],
                    longitude=current_data['longitude'],
                    sat_zenith=current_data['sensor_zenith'],
                    sat_azimuth=current_data['sensor_azimuth'],
                    solar_zenith=current_data['solar_zenith'],
                    solar_azimuth=current_data['solar_azimuth']
                )
                crtm_results[k].append(profile)
        
        except Exception as e:
            print(f"处理样本 {idx} 出错: {str(e)}")
            # 出错时强制释放大变量
            if hasattr(era5_reader, 'temperature'):
                del era5_reader.temperature
            if hasattr(era5_reader, 'humidity'):
                del era5_reader.humidity
            continue
        
        # 批量写入并清理内存
        if (idx + 1) % batch_size == 0:
            write_VIIRS_data("VIIRS_data.txt", viirs_results)
            viirs_results = []  # 清空释放内存
            for k in range(4):
                for prof in crtm_results[k]:
                    write_CRTM_profile("./CRTM_input/", f"profile_{k}.txt", prof)
                crtm_results[k] = []  # 清空释放内存
    
    # 处理剩余数据
    if viirs_results:
        write_VIIRS_data("VIIRS_data.txt", viirs_results)
    for k in range(4):
        if crtm_results[k]:
            for prof in crtm_results[k]:
                write_CRTM_profile("./CRTM_input/", f"profile_{k}.txt", prof)
    
    # 关闭所有文件
    ERA5_data_reader.close_all()
    print("处理完成")


if __name__ == '__main__':
    main()