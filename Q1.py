# -*- coding: utf-8 -*-
"""
Problem C - Q1 Usage Pattern Analysis
- Peak hours (weekday vs weekend)
- Primary OD flows (mapped to nearest campus key location)
- Spatial demand visualization (hexbin) + flow arrows
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

# =========================
# 0) 路径与参数（按需改）
# =========================
TRIP_PATH = "Trip_Data.csv"
MAP_PATH  = "Campus_Map.csv"

OUT_DIR = "./outputs"

os.makedirs(OUT_DIR, exist_ok=True)

# Top OD 显示数量
TOP_N_OD = 15

# 画图采样（数据太大时可降低，提高速度）
PLOT_SAMPLE = 200000  # None 表示不采样；或设置为整数，比如 200000

# hexbin 网格密度（越大越细）
HEX_GRIDSIZE = 45

# =========================
# 1) 读取数据
# =========================
trip = pd.read_csv(TRIP_PATH)
campus = pd.read_csv(MAP_PATH)

# 基本字段检查
required_trip_cols = [
    "TripID", "UserID", "StartTime", "EndTime",
    "StartLoc_X", "StartLoc_Y", "EndLoc_X", "EndLoc_Y",
    "Battery_Start", "Battery_End"
]
missing = [c for c in required_trip_cols if c not in trip.columns]
if missing:
    raise ValueError(f"Trip_Data.csv 缺少字段: {missing}")

required_map_cols = ["LocationID", "Loc_X", "Loc_Y", "Type"]
missing2 = [c for c in required_map_cols if c not in campus.columns]
if missing2:
    raise ValueError(f"Campus_Map.csv 缺少字段: {missing2}")

# 时间解析
trip["StartTime"] = pd.to_datetime(trip["StartTime"], errors="coerce")
trip["EndTime"]   = pd.to_datetime(trip["EndTime"], errors="coerce")

# 丢掉时间解析失败的行
trip = trip.dropna(subset=["StartTime", "EndTime"]).copy()

# =========================
# 2) 工作日/周末标注 + 小时特征
# =========================
# pandas: Monday=0 ... Sunday=6
trip["weekday_idx"] = trip["StartTime"].dt.weekday
trip["is_weekend"]  = trip["weekday_idx"].isin([5, 6])  # 5=Sat,6=Sun
trip["day_type"]    = np.where(trip["is_weekend"], "Weekend", "Weekday")

trip["start_date"]  = trip["StartTime"].dt.date
trip["start_hour"]  = trip["StartTime"].dt.hour

# =========================
# 3) 高峰时段识别（按小时统计）
# =========================
hourly = (
    trip.groupby(["day_type", "start_hour"])
        .size()
        .reset_index(name="trip_count")
        .sort_values(["day_type", "start_hour"])
)

# 找峰值小时（可改为 top3）
peak_hours = (
    hourly.sort_values(["day_type", "trip_count"], ascending=[True, False])
          .groupby("day_type")
          .head(3)
          .sort_values(["day_type", "trip_count"], ascending=[True, False])
)

# 输出结果表
hourly.to_csv(os.path.join(OUT_DIR, "hourly_trip_counts_by_daytype.csv"), index=False)
peak_hours.to_csv(os.path.join(OUT_DIR, "peak_hours_top3_by_daytype.csv"), index=False)

# =========================
# 4) 将起终点匹配到最近关键地点（OD 模式）
#    用 Campus_Map 做 KDTree 最近邻
# =========================
campus_xy = campus[["Loc_X", "Loc_Y"]].to_numpy()
tree = cKDTree(campus_xy)

start_xy = trip[["StartLoc_X", "StartLoc_Y"]].to_numpy()
end_xy   = trip[["EndLoc_X", "EndLoc_Y"]].to_numpy()

# 最近邻索引 + 距离（单位：米）
start_dist, start_idx = tree.query(start_xy, k=1)
end_dist, end_idx     = tree.query(end_xy, k=1)

trip["StartLoc_ID"] = campus.loc[start_idx, "LocationID"].to_numpy()
trip["EndLoc_ID"]   = campus.loc[end_idx, "LocationID"].to_numpy()
trip["StartLoc_Type"] = campus.loc[start_idx, "Type"].to_numpy()
trip["EndLoc_Type"]   = campus.loc[end_idx, "Type"].to_numpy()
trip["Start2KeyDist_m"] = start_dist
trip["End2KeyDist_m"]   = end_dist

# 你可以设一个阈值过滤“离任何关键点太远”的行程（可选）
# THRESH = 200  # meters
# trip = trip[(trip["Start2KeyDist_m"] <= THRESH) & (trip["End2KeyDist_m"] <= THRESH)].copy()

# =========================
# 5) OD 频次统计（工作日 vs 周末）
# =========================
od = (
    trip.groupby(["day_type", "StartLoc_ID", "EndLoc_ID"])
        .size()
        .reset_index(name="flow_count")
        .sort_values(["day_type", "flow_count"], ascending=[True, False])
)

# Top OD
od_top = (
    od.groupby("day_type")
      .head(TOP_N_OD)
      .copy()
)

od.to_csv(os.path.join(OUT_DIR, "od_counts_by_daytype.csv"), index=False)
od_top.to_csv(os.path.join(OUT_DIR, f"od_top{TOP_N_OD}_by_daytype.csv"), index=False)

# 也可以看“类型层面”的宏观流向（Residential->Academic 等）
od_type = (
    trip.groupby(["day_type", "StartLoc_Type", "EndLoc_Type"])
        .size()
        .reset_index(name="flow_count")
        .sort_values(["day_type", "flow_count"], ascending=[True, False])
)
od_type.to_csv(os.path.join(OUT_DIR, "od_type_counts_by_daytype.csv"), index=False)

# =========================
# 6) 可视化 1：小时用量曲线（工作日 vs 周末）
# =========================
plt.figure(figsize=(10, 5))
for dt in ["Weekday", "Weekend"]:
    df = hourly[hourly["day_type"] == dt]
    plt.plot(df["start_hour"], df["trip_count"], marker="o", label=dt)

plt.xticks(range(0, 24))
plt.xlabel("Start Hour (0-23)")
plt.ylabel("Trip Count")
plt.title("Hourly Usage Pattern (Weekday vs Weekend)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_hourly_usage_weekday_vs_weekend.png"), dpi=200)
plt.close()

# =========================
# 7) 可视化 2：空间需求分布（起点/终点 hexbin）
#    分工作日/周末、起点/终点 2x2
# =========================
plot_df = trip
if PLOT_SAMPLE is not None and len(trip) > PLOT_SAMPLE:
    plot_df = trip.sample(PLOT_SAMPLE, random_state=42)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# (a) Weekday Start
df = plot_df[plot_df["day_type"] == "Weekday"]
hb = axes[0, 0].hexbin(df["StartLoc_X"], df["StartLoc_Y"], gridsize=HEX_GRIDSIZE, bins="log")
axes[0, 0].set_title("Weekday - Start Demand (log count)")
axes[0, 0].set_xlabel("X (m)")
axes[0, 0].set_ylabel("Y (m)")
fig.colorbar(hb, ax=axes[0, 0])

# (b) Weekday End
hb = axes[0, 1].hexbin(df["EndLoc_X"], df["EndLoc_Y"], gridsize=HEX_GRIDSIZE, bins="log")
axes[0, 1].set_title("Weekday - End Demand (log count)")
axes[0, 1].set_xlabel("X (m)")
axes[0, 1].set_ylabel("Y (m)")
fig.colorbar(hb, ax=axes[0, 1])

# (c) Weekend Start
df = plot_df[plot_df["day_type"] == "Weekend"]
hb = axes[1, 0].hexbin(df["StartLoc_X"], df["StartLoc_Y"], gridsize=HEX_GRIDSIZE, bins="log")
axes[1, 0].set_title("Weekend - Start Demand (log count)")
axes[1, 0].set_xlabel("X (m)")
axes[1, 0].set_ylabel("Y (m)")
fig.colorbar(hb, ax=axes[1, 0])

# (d) Weekend End
hb = axes[1, 1].hexbin(df["EndLoc_X"], df["EndLoc_Y"], gridsize=HEX_GRIDSIZE, bins="log")
axes[1, 1].set_title("Weekend - End Demand (log count)")
axes[1, 1].set_xlabel("X (m)")
axes[1, 1].set_ylabel("Y (m)")
fig.colorbar(hb, ax=axes[1, 1])

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_spatial_demand_hexbin_2x2.png"), dpi=200)
plt.close()

# =========================
# 8) 可视化 3：Top OD 流向箭头图（按关键地点）
#    分工作日/周末各一张
# =========================
# 为画箭头准备地点坐标字典
loc2xy = campus.set_index("LocationID")[["Loc_X", "Loc_Y"]].to_dict("index")

def plot_top_flows(day_type: str, topN: int = TOP_N_OD):
    df = od_top[od_top["day_type"] == day_type].head(topN).copy()
    if df.empty:
        return

    # 线宽缩放
    w = df["flow_count"].to_numpy(dtype=float)
    w_scaled = 0.5 + 4.0 * (w - w.min()) / (w.max() - w.min() + 1e-9)

    plt.figure(figsize=(10, 8))

    # 画校园关键点
    plt.scatter(campus["Loc_X"], campus["Loc_Y"], s=25, alpha=0.6)
    for _, r in campus.iterrows():
        # 点太多会拥挤，若你希望全标注可取消注释
        # plt.text(r["Loc_X"], r["Loc_Y"], str(r["LocationID"]), fontsize=7, alpha=0.8)
        pass

    # 画箭头
    for i, (_, r) in enumerate(df.iterrows()):
        s_id, e_id = r["StartLoc_ID"], r["EndLoc_ID"]
        if s_id not in loc2xy or e_id not in loc2xy:
            continue
        sx, sy = loc2xy[s_id]["Loc_X"], loc2xy[s_id]["Loc_Y"]
        ex, ey = loc2xy[e_id]["Loc_X"], loc2xy[e_id]["Loc_Y"]

        dx, dy = ex - sx, ey - sy
        plt.arrow(
            sx, sy, dx, dy,
            length_includes_head=True,
            head_width=10, head_length=15,
            linewidth=w_scaled[i], alpha=0.6
        )

    plt.title(f"Top {topN} OD Flows - {day_type} (mapped to key locations)")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"fig_top{topN}_od_flows_{day_type.lower()}.png"), dpi=200)
    plt.close()

plot_top_flows("Weekday", TOP_N_OD)
plot_top_flows("Weekend", TOP_N_OD)

# =========================
# 9) 控制台输出：核心结论（文本）
# =========================
def pretty_peak(df_peak):
    lines = []
    for dt in ["Weekday", "Weekend"]:
        tmp = df_peak[df_peak["day_type"] == dt]
        hours = tmp["start_hour"].tolist()
        counts = tmp["trip_count"].tolist()
        lines.append(f"{dt} Top3 Peak Hours: " + ", ".join([f"{h}:00({c})" for h, c in zip(hours, counts)]))
    return "\n".join(lines)

print("===== Q1 Usage Pattern Summary =====")
print(pretty_peak(peak_hours))
print("\nTop OD (by day type) saved to outputs.")
print("Figures saved to outputs.")
print("====================================")

# 额外：输出一个汇总 txt
with open(os.path.join(OUT_DIR, "summary_q1.txt"), "w", encoding="utf-8") as f:
    f.write("===== Q1 Usage Pattern Summary =====\n")
    f.write(pretty_peak(peak_hours) + "\n\n")
    f.write("Top OD flows files:\n")
    f.write(f"- od_counts_by_daytype.csv\n- od_top{TOP_N_OD}_by_daytype.csv\n- od_type_counts_by_daytype.csv\n\n")
    f.write("Figures:\n")
    f.write("- fig_hourly_usage_weekday_vs_weekend.png\n")
    f.write("- fig_spatial_demand_hexbin_2x2.png\n")
    f.write(f"- fig_top{TOP_N_OD}_od_flows_weekday.png\n")
    f.write(f"- fig_top{TOP_N_OD}_od_flows_weekend.png\n")
    f.write("====================================\n")
