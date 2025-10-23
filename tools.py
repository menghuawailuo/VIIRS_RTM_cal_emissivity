import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import os
import random
import math

def cal_scan_angle(sza,h1,r):
    """
    计算扫描角
    :param sza: 卫星天顶角
    :param h1: 卫星观测高度
    :param r: 地球半径
    :return: 扫描角
    """
    a = h1 + r
    b = r
    angle = 180-sza
    angle_rad = angle*np.pi/180
    c = np.sqrt(b**2 + a**2 - 2*(b**2)*(np.sin(angle_rad)**2) - 2*b*np.sqrt((a**2 - b**2 * np.sin(angle_rad)**2)*(np.cos(angle_rad)**2)))
    cos_scan_angle = (a**2 + c**2 - b**2)/(2*a*c)
    scan_angle = np.arccos(cos_scan_angle) * 180 / np.pi
    return scan_angle

def double_cross_interpolate(data,lat_j1,lon_i1,lat_j2,lon_i2,dx,dy):

    # 获取数据维度
    ndim = data.ndim

    #这里补充维度的判断，如果data为二维，直接进行下述操作
    if ndim == 2:
        v11 = data[lat_j1, lon_i1]
        v12 = data[lat_j2, lon_i1]
        v21 = data[lat_j1, lon_i2]
        v22 = data[lat_j2, lon_i2]
        v1 = v11 * (1 - dx) + v21 * dx
        v2 = v12 * (1 - dx) + v22 * dx
        interpolate_data = v1 * (1 - dy) + v2 * dy
    #如果data为三维度，需要先进行切片处理data[:,latj,loni]
    
    if ndim == 3:
        v11 = data[:,lat_j1, lon_i1]
        v12 = data[:,lat_j2, lon_i1]
        v21 = data[:,lat_j1, lon_i2]
        v22 = data[:,lat_j2, lon_i2]
        v1 = v11 * (1 - dx) + v21 * dx
        v2 = v12 * (1 - dx) + v22 * dx
        interpolate_data = v1 * (1 - dy) + v2 * dy

    return interpolate_data

def get_ERA5_pixel_data(data, pixel_lat,pixel_lon):
    # 获取数据维度
    ndim = data.ndim

    #这里补充维度的判断，如果data为二维，直接进行下述操作
    if ndim == 2:
        v = data[pixel_lat, pixel_lon]
  
    #如果data为三维度，需要先进行切片处理data[:,latj,loni]
    if ndim == 3:
        v = data[:,pixel_lat, pixel_lon]
    return v



def convert_Wm2srμm_to_mWm2srcm1(radiance_W, wavelength_μm=None, wavenumber_cm1=None):
    """
    Convert radiance from W/(m²·sr·μm) to mW/(m²·sr·cm⁻¹).
    
    Parameters:
        radiance_W (float): Radiance in W/(m²·sr·μm).
        wavelength_μm (float, optional): Wavelength in micrometers (μm).
        wavenumber_cm1 (float, optional): Wavenumber in cm⁻¹.
        
    Returns:
        float: Radiance in mW/(m²·sr·cm⁻¹).
    
    Raises:
        ValueError: If neither wavelength nor wavenumber is provided.
    """
    if wavelength_μm is not None:
        # Convert using wavelength: L_σ = L_λ * (10^7 / λ^2)
        return radiance_W * 1e7 / (wavelength_μm ** 2)
    elif wavenumber_cm1 is not None:
        # Convert using wavenumber: L_σ = L_λ * (10^7 / σ^2)
        return radiance_W * 1e7 / (wavenumber_cm1 ** 2)
    else:
        raise ValueError("Either wavelength_μm or wavenumber_cm1 must be provided.")


def convert_mWm2srcm1_to_Wm2srμm(radiance_mW, wavelength_μm=None, wavenumber_cm1=None):
    """
    Convert radiance from mW/(m²·sr·cm⁻¹) to W/(m²·sr·μm).
    
    Parameters:
        radiance_mW (float): Radiance in mW/(m²·sr·cm⁻¹).
        wavelength_μm (float, optional): Wavelength in micrometers (μm).
        wavenumber_cm1 (float, optional): Wavenumber in cm⁻¹.
        
    Returns:
        float: Radiance in W/(m²·sr·μm).
    
    Raises:
        ValueError: If neither wavelength nor wavenumber is provided.
    """
    if wavelength_μm is not None:
        # Convert using wavelength: L_λ = L_σ * (λ^2 / 10^7)
        return radiance_mW * (wavelength_μm ** 2) / 1e7
    elif wavenumber_cm1 is not None:
        # Convert using wavenumber: L_λ = L_σ * (σ^2 / 10^7)
        return radiance_mW * (wavenumber_cm1 ** 2) / 1e7
    else:
        raise ValueError("Either wavelength_μm or wavenumber_cm1 must be provided.")
    
def cal_statistics(data):
    bias = np.mean(data)
    std = np.std(data)
    median = np.median(data)
    rsd = 1.4826 * np.median(np.abs(data - median))
    print("bias:{:.3f}".format(bias))
    print("std:{:.3f}".format(std))
    print("median:{:.3f}".format(median))
    print("rsd:{:.3f}".format(rsd))
    print("num:", len(data))
    print('max:{:.3f}'.format(np.max(data)))
    print('min:{:.3f}'.format(np.min(data)))
    return bias, std, median, rsd, len(data)

def paint_hist(data,xlable,title,bins,save_path,xmin,xmax,ymax):
    plt.figure(figsize=(10,5))
    #plt.hist(data,bins=bins,rwidth=0.8,weights = np.zeros_like(data) + 1 / len(data)
    plt.hist(data,bins=bins,rwidth=0.8)
    plt.ylabel('number',fontsize=15)
    plt.xticks(np.linspace(xmin,xmax,5),fontsize=15)
    plt.xlim(xmin,xmax)
    plt.ylim(0,ymax)
    plt.yticks(fontsize=15)
    plt.xlabel(xlable,fontsize=15)
    plt.title(title,fontsize=15)
    plt.savefig(save_path+'HIST of '+title+'.png',bbox_inches='tight')