# ==============================================================================
# 仿生鱼游课堂实验：改变鱼体摆尾频率，观察从阻力（尾流）到推力（射流）的转变
# （直接复用共享核心模块 FoilLab.jl！）
#
# 用法（在 Julia REPL 中交互调参）：
#   julia> include("fish_lab.jl")
#   julia> try_fish(f=0.5)                     # 低频摆尾：体波慢于来流 (c/U < 1)，净阻力与蓝色尾流
#   julia> try_fish(f=1.0)                     # 临界频率：接近自航巡航点 (Ct ≈ 0)
#   julia> try_fish(f=1.5)                     # 中频游动：体波快于来流，反卡门涡街与红色推力射流
#   julia> try_fish(f=2.0)                     # 高频加速：强推力射流，Ct 显著增大
#   julia> sweep_fish([0.5, 1.0, 1.5, 2.0])    # 一键对比多频率下的涡量、时均流场与尾流速度剖面！
# ==============================================================================

const _FOILLAB_FISH = isfile(joinpath(@__DIR__, "FoilLab.jl")) ?
    joinpath(@__DIR__, "FoilLab.jl") : joinpath(@__DIR__, "..", "FoilLab.jl")
isfile(_FOILLAB_FISH) || error("找不到 FoilLab.jl！请将 FoilLab.jl 与本脚本放在同一个文件夹中。")
isdefined(Main, :FoilLab) || include(_FOILLAB_FISH)
using .FoilLab
using Plots

# ---------- 【学生调参函数】单频率仿生鱼游仿真 ----------
"""
    try_fish(; f=1.5, A=0.15, wavelength=1.25, t=0.12, Re=2000.0, L=40,
               t_end=nothing, t_avg=nothing, viz=:live, save_prefix=nothing)

运行 2D 鲹科行波鱼游仿真，测试不同摆尾频率下的阻力/推力转变与尾流结构：
- `f`：无量纲摆尾频率 `f* = f*L/U`（核心调参量！默认 `1.5`；可设 `0.0` 观察静止鱼体纯阻力）
- `A`：尾尖单侧摆幅 / 体长 `A_tail/L`（默认 `0.15`，对应尾尖峰峰值 `0.30L`）
- `wavelength`：鱼体行波波长 / 体长 `λ/L`（默认 `1.25`；行波波速比 `c_wave/U = f * wavelength`）
- `t`：鱼体最大相对厚度（默认 `0.12`，NACA 0012 流线体轮廓）
- `Re`：雷诺数（默认 `2000.0`），`L`：体长网格数（默认 `40`）
- `viz`：`:live`（默认实时显示）、`:gif`（录制动图）、`:snapshots`（4 相位快照）、`:none`
- `save_prefix`：保存图片前缀（默认按频率自动命名，如 `fish_f1p50_summary.png`）
"""
function try_fish(; f=1.5, A=0.15, wavelength=1.25, t=0.12,
                    Re=2000.0, L=40,
                    t_end=nothing, t_avg=nothing,
                    viz=:live, save_prefix=nothing)
    f_tag  = replace(string(round(Float64(f), digits=2)), "." => "p")
    prefix = isnothing(save_prefix) ? "fish_f$(f_tag)" : String(save_prefix)

    foil   = NACA4(0.0, 0.4, t)
    motion = SwimmingMotion(freq=f, A_tail=A, wavelength=wavelength)
    return run_sim(foil; motion=motion, Re=Re, L=L,
                   t_end=t_end, t_avg=t_avg,
                   viz=viz, save_prefix=prefix)
end

# ---------- 【课堂实验】批量扫描鱼游频率，打印指标表 + 保存三列流场对比图 ----------
"""
    sweep_fish(f_list=[0.5, 1.0, 1.5, 2.0]; A=0.15, wavelength=1.25, t=0.12,
               Re=2000.0, L=40, save_path="fish_freq_compare.png", show_plot=true)

一键扫描多个摆尾频率 `f`，打印 `c/U`、`St`、`Ct` 汇总表，并自动生成
“瞬时涡量场 + 时均流场 (ū-U)/U + 尾流速度剖面 ū(y)/U” 三列对比图。
"""
function sweep_fish(f_list=[0.5, 1.0, 1.5, 2.0];
                    A=0.15, wavelength=1.25, t=0.12,
                    Re=2000.0, L=40,
                    save_path="fish_freq_compare.png", show_plot=true)
    foil = NACA4(0.0, 0.4, t)
    x_probe = 4.5

    println("f*(频率)\tc/U(波速比)\tSt(尾尖)\tCt(推力)\tCl(侧力)\t尾流类型")
    plts = Plots.Plot[]
    for f in f_list
        motion = SwimmingMotion(freq=f, A_tail=A, wavelength=wavelength)
        r = run_sim(foil; motion=motion, Re=Re, L=L, viz=:none, verbose=false)
        c_ratio = f * wavelength
        st_tail = 2 * A * f
        wake_tag = r.Ct > 0.05 ? "射流(推力)" : (r.Ct < -0.02 ? "尾流(阻力)" : "临界自航")
        println("$(round(f, digits=2))\t\t$(round(c_ratio, digits=2))\t\t$(round(st_tail, digits=2))\t\t$(round(r.Ct, digits=3))\t\t$(round(r.Cl, digits=3))\t\t$(wake_tag)")

        t1 = "f*=$(round(f, digits=2)) (c/U=$(round(c_ratio, digits=2))) | Ct=$(round(r.Ct, digits=2))"
        t2 = "Mean (ū-U)/U [blue: wake, red: jet]"
        p1 = plot_vorticity_snapshot(r.sim, foil, motion, t1; show_cbar=true)
        p2 = plot_mean_velocity(r, motion, t2; x_probe=x_probe, show_cbar=true)
        p3 = plot_wake_profile(r, motion; x_probe=x_probe)
        push!(plts, p1, p2, p3)
    end

    n = length(f_list)
    lay = grid(n, 3, widths=[0.39, 0.39, 0.22])
    fig = plot(plts...; layout=lay, size=(1360, max(320, 250 * n)), margin=3Plots.mm)
    savefig(fig, save_path)
    show_plot && display(fig)
    println("已保存多频率鱼游瞬时涡量 + 时均流场 + 速度剖面对比图: $(abspath(save_path))")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    sweep_fish()
end
