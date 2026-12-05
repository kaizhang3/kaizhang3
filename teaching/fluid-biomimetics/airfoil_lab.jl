# ==============================================================================
# 第 1 讲课堂作业：机翼的升力原理（固定 Re = 1000, 攻角 α = 15°）
# 用法（建议在 REPL 中操作，避免重复编译）：
#   julia> include("airfoil_lab.jl")
#   julia> try_foil(m=0.06, p=0.40, t=0.08)                  # 默认实时显示流场
#   julia> try_foil(m=0.06, p=0.40, t=0.08, viz=:gif)        # 保存为动图
#   julia> try_foil(m=0.06, p=0.40, t=0.08, viz=:snapshots)  # 保存 4 时刻演进静图（最快）
# ==============================================================================

const _FOILLAB = isfile(joinpath(@__DIR__, "FoilLab.jl")) ?
    joinpath(@__DIR__, "FoilLab.jl") : joinpath(@__DIR__, "..", "FoilLab.jl")
isfile(_FOILLAB) || error("找不到 FoilLab.jl！请将 FoilLab.jl 与本脚本放在同一个文件夹中。")
isdefined(Main, :FoilLab) || include(_FOILLAB)
using .FoilLab

# ---------- 【学生调参函数】在 REPL 里反复调用，无需重启 Julia ----------
"""
    try_foil(; m=0.06, p=0.40, t=0.08, L=32, t_end=8.0, t_avg=nothing,
               viz=:live, save_prefix="lec01_flow")

调整 NACA 4 位数翼型参数，测试 Re=1000, α=15° 下的升阻力与流场变化：
- `m`：最大弯度（0.00 为对称翼，建议 0.00 ~ 0.12）
- `p`：最大弯度位置（建议 0.20 ~ 0.70）
- `t`：最大相对厚度（L=32 时保持 >= 0.06）
- `aoa`：攻角（度，默认 `15.0`；调小如 `5.0`、`8.0`、`10.0` 可观察附着流与分离对比）
- `Re`：雷诺数（默认 `1000.0`）
- `L`：弦长网格数（课上快速试错用 32，最终复核用 64）
- `t_end`：仿真总无量纲时间 `t* = tU/L`（默认 `8.0`；改大如 `15.0` 可看更长尾涡演化）
- `t_avg`：开始做时间平均的时刻（默认 `nothing`，自动取 `0.5 * t_end`，即后半段平均）
- `viz`：流场展示模式
  - `:live`      —— 实时显示流场变化（默认），算完自动保存汇总图
  - `:gif`       —— 离线录制动图 `*.gif`（若觉得实时刷新太慢，推荐切这个）
  - `:snapshots` —— 只保存 4 个时刻的 2×2 静态演进图（最快，适合写报告）
  - `:none`      —— 不画图，全速出数值
"""
function try_foil(; m=0.06, p=0.40, t=0.08, aoa=15.0, Re=1000.0, L=32,
                    t_end=8.0, t_avg=nothing,
                    viz=:live, save_prefix="lec01_flow")
    foil = NACA4(m, p, t)
    return run_sim(foil; motion=StaticMotion(aoa), Re=Re, L=L,
                   t_end=t_end, t_avg=t_avg,
                   viz=viz, save_prefix=save_prefix)
end

# ---------- 【进阶自由调形】自定义弯度线和厚度分布 ----------
function try_custom_foil(; aoa=15.0, Re=1000.0, L=32, t_end=8.0, t_avg=nothing,
                           viz=:live, save_prefix="lec01_custom")
    yc(s) = 0.08 * sin(π * s)          # 自定义弯度线，s ∈ [0, 1]
    yt(s) = 0.08 * sin(π * sqrt(s))    # 自定义总厚度分布
    return run_sim(CustomFoil(yc, yt); motion=StaticMotion(aoa), Re=Re, L=L,
                   t_end=t_end, t_avg=t_avg,
                   viz=viz, save_prefix=save_prefix)
end

# 直接命令行运行脚本时，实时展示两组“对称翼 vs 弯翼”流场并保存汇总图
if abspath(PROGRAM_FILE) == @__FILE__
    println("--- 基准对称翼 NACA 0012 ---")
    try_foil(m=0.00, p=0.40, t=0.12, viz=:live, save_prefix="naca0012")
    println("\n--- 弯翼对照 NACA 6408 ---")
    try_foil(m=0.06, p=0.40, t=0.08, viz=:live, save_prefix="naca6408")
end
