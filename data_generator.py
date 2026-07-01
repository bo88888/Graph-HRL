import pandas as pd
import numpy as np
import os
from scipy.stats import poisson
from sgp4.api import Satrec, jday
from config import STATIC_CONFIG, DYNAMIC_CONFIG, EVAL_CONFIG

# 设置随机种子
np.random.seed(EVAL_CONFIG["seed"])

class SatelliteDataGenerator:
    def __init__(self):
        self.static_data_path = "../data/static_satellite_data.csv"
        self.dynamic_data_path = "../data/dynamic_satellite_data.csv"
        self.sat_ids = [f"Sat_{i:03d}" for i in range(1, STATIC_CONFIG["sat_num"]+1)]
        self.link_ids = [f"Link_{i:03d}" for i in range(1, STATIC_CONFIG["link_num"]+1)]
        os.makedirs("../data", exist_ok=True)

    # 生成静态数据（轨道+硬件+链路）
    def generate_static_data(self):
        """生成Iridium NEXT星座静态数据，保存为CSV"""
        static_list = []
        for sat_id in self.sat_ids:
            # 轨道参数（模拟实测值）
            orbit_h = np.random.uniform(*STATIC_CONFIG["orbit_height"])
            orbit_inc = np.random.uniform(*STATIC_CONFIG["orbit_inclination"])
            orbit_cyc = np.random.uniform(*STATIC_CONFIG["orbit_cycle"])
            
            # 硬件参数
            max_queue = np.random.randint(*STATIC_CONFIG["max_queue_len"])
            compute_cap = np.random.uniform(*STATIC_CONFIG["compute_capacity"])
            
            # 链路参数（每颗卫星关联2条链路）
            link_idx = (int(sat_id.split("_")[1]) - 1) * 2
            for link_id in self.link_ids[link_idx:link_idx+2]:
                max_bw = np.random.uniform(*STATIC_CONFIG["max_bandwidth"])
                fixed_dly = np.random.uniform(*STATIC_CONFIG["fixed_delay"])
                coverage = np.random.choice(STATIC_CONFIG["coverage_areas"])
                
                static_list.append({
                    "卫星ID": sat_id,
                    "链路ID": link_id,
                    "轨道高度(km)": round(orbit_h, 2),
                    "轨道倾角(°)": round(orbit_inc, 2),
                    "轨道周期(min)": round(orbit_cyc, 2),
                    "最大队列长度(packets)": max_queue,
                    "计算容量(MIPS)": round(compute_cap, 2),
                    "最大带宽(MHz)": round(max_bw, 2),
                    "固有时延(ms)": round(fixed_dly, 2),
                    "地面站覆盖区域": coverage,
                })
        
        self.static_data = pd.DataFrame(static_list)
        self.static_data.to_csv(self.static_data_path, index=False, encoding="utf-8")
        print(f"静态数据已生成并保存至：{self.static_data_path}")
        return self.static_data

    # 生成动态数据（时隙级状态+业务+故障）
    def generate_dynamic_data(self):
        """生成时隙级动态数据，包含节点状态、链路状态、业务请求、故障，保存为CSV"""
        if not os.path.exists(self.static_data_path):
            self.generate_static_data()
        self.static_data = pd.read_csv(self.static_data_path, encoding="utf-8")
        
        dynamic_list = []
        for slot in range(1, DYNAMIC_CONFIG["slot_num"]+1):
            # 业务到达率（10%概率极端负载）
            if np.random.rand() < DYNAMIC_CONFIG["extreme_prob"]:
                lambda_val = DYNAMIC_CONFIG["extreme_lambda"]
            else:
                lambda_val = np.random.uniform(*DYNAMIC_CONFIG["poisson_lambda"])
            task_num = poisson.rvs(lambda_val, size=1)[0]
            
            for _ in range(task_num):
                sat_id = np.random.choice(self.sat_ids)
                link_id = np.random.choice(self.link_ids)
                sat_static = self.static_data[self.static_data["卫星ID"] == sat_id].iloc[0]
                
                # 节点状态
                current_queue = np.random.randint(0, sat_static["最大队列长度(packets)"])
                load_coeff = current_queue / sat_static["最大队列长度(packets)"]
                
                # 链路状态
                real_bw = np.random.uniform(0, sat_static["最大带宽(MHz)"])
                real_delay = np.random.uniform(sat_static["固有时延(ms)"], 100)
                interference = np.random.uniform(0, 1)
                
                # 业务请求
                packet_size = np.random.randint(*DYNAMIC_CONFIG["packet_size"])
                delay_req = np.random.choice(DYNAMIC_CONFIG["delay_requirement"])
                priority = np.random.choice(list(DYNAMIC_CONFIG["priority_map"].keys()))
                priority_onehot = DYNAMIC_CONFIG["priority_map"][priority]
                protocol = np.random.choice(STATIC_CONFIG.get("protocols", ["TCP/IP", "UDP", "CCSDS"]))
                
                # 故障事件
                fault = np.random.choice(DYNAMIC_CONFIG["fault_types"]) if np.random.rand() < DYNAMIC_CONFIG["fault_prob"] else None
                fault_impact = np.random.randint(1, 4) if fault else 0
                plan = np.random.choice(STATIC_CONFIG.get("plans", ["节点切换预案", "链路重构预案", "协议降级预案"])) if fault else None
                
                dynamic_list.append({
                    "时隙": slot,
                    "卫星ID": sat_id,
                    "链路ID": link_id,
                    "当前队列长度": current_queue,
                    "负载系数": round(load_coeff, 3),
                    "实时带宽(MHz)": round(real_bw, 2),
                    "实时时延(ms)": round(real_delay, 2),
                    "干扰系数": round(interference, 3),
                    "数据包大小(Bytes)": packet_size,
                    "时延需求(ms)": delay_req,
                    "业务优先级": priority,
                    "优先级one-hot": priority_onehot,
                    "故障类型": fault,
                    "故障影响范围": fault_impact,
                    "适配协议": protocol,
                    "故障预案": plan
                })
        
        self.dynamic_data = pd.DataFrame(dynamic_list)
        # 数据标准化（归一化到[0,1]）
        numeric_cols = ["当前队列长度", "负载系数", "实时带宽(MHz)", "实时时延(ms)", "干扰系数", "数据包大小(Bytes)"]
        for col in numeric_cols:
            self.dynamic_data[f"{col}_归一化"] = (self.dynamic_data[col] - self.dynamic_data[col].min()) / (self.dynamic_data[col].max() - self.dynamic_data[col].min() + 1e-8)
        
        self.dynamic_data.to_csv(self.dynamic_data_path, index=False, encoding="utf-8")
        print(f"动态数据已生成并保存至：{self.dynamic_data_path}")
        return self.dynamic_data

    # 加载数据
    
    def load_data(self):
        """加载已生成的静态/动态数据"""
        if not os.path.exists(self.static_data_path) or not os.path.exists(self.dynamic_data_path):
            self.generate_static_data()
            self.generate_dynamic_data()
        static_data = pd.read_csv(self.static_data_path, encoding="utf-8")
        dynamic_data = pd.read_csv(self.dynamic_data_path, encoding="utf-8")
        return static_data, dynamic_data

if __name__ == "__main__":
    # 生成并加载数据
    data_gen = SatelliteDataGenerator()
    static_data, dynamic_data = data_gen.load_data()
    print(f"静态数据条数：{len(static_data)}")
    print(f"动态数据条数：{len(dynamic_data)}")
    print("\n静态数据示例：")
    print(static_data.head(2))
    print("\n动态数据示例：")
    print(dynamic_data.head(2))