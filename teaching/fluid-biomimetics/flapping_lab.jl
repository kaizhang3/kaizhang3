# ==============================================================================
# 第 2 讲课堂作业：扑翼如何产生推力（直接复用第 1 讲 FoilLab.jl！）
# 用法（在 REPL 中交互调参，观察不同 St 下的流场尾涡变化）：
#   julia> include("flapping_lab.jl")
#   julia> try_flapping(St=0.10)                  # 低 St：阻力型卡门涡街
#   julia> try_flapping(St=0.30)                  # 中 St：推力型反卡门涡街（高效区间）
#   julia> try_flapping(St=0.50)                  # 高 St：强推力与尾流射流偏折
#   julia> sweep_st([0.10, 0.25, 0.40, 0.55])     # 一键批量对比多个 St 并拼出流场对比图！
# ==============================================================================

const _FOILLAB = isfile(joinpath(@__DIR__, "FoilLab.jl")) ?
    joinpath(@__DIR__, "FoilLab.jl") : joinpath(@__DIR__, "..", "FoilLab.jl")
isfile(_FOILLAB) || error("找不到 FoilLab.jl！请将 FoilLab.jl 与本脚本放在同一个文件夹中。")
isdefined(Main, :FoilLab) || include(_FOILLAB)
using .FoilLab
using Plots

# ---------- 【学生调参函数】切换运动模式为 FlappingMotion ----------
"""
    try_flapping(; St=0.30, h0=0.5, theta0=20.0, phi=90.0,
                   m=0.00, p=0.40, t=0.12, Re=1000.0, L=32,
                   t_end=nothing, t_avg=nothing, viz=:live, save_prefix=nothing)

在 Re=1000 下测试沉浮 + 俯仰扑翼的推力系数 Ct（=-Cd）、效率 η 与尾流涡结构：
- `St`：斯特劳哈尔数（核心调参量！经典自然界游动/飞行高效区间 0.20 ~ 0.40）
- `h0`：沉浮幅值 / 弦长（默认 0.5，即上下峰峰值 1 倍弦长）
- `theta0`：俯仰幅值（度，默认 20.0；兼容旧参数名 `θ0_deg`）
- `phi`：俯仰超前沉浮的相位差（度，默认 90.0；兼容旧参数名 `ϕ_deg`）
- `m, p, t`：复用第 1 讲翼型参数（默认对称 NACA 0012，也可换成弯翼观察升推耦合）
- `save_prefix`：保存图片前缀（默认按 St 自动命名，如 `flap_St0p30_summary.png`，不会互相覆盖）
"""
function try_flapping(; St=0.30, h0=0.5,
                        theta0=nothing, phi=nothing,
                        θ0_deg=20.0, ϕ_deg=90.0,
                        m=0.00, p=0.40, t=0.12, Re=1000.0, L=32,
                        t_end=nothing, t_avg=nothing,
                        viz=:live, save_prefix=nothing)
    θ0_val = isnothing(theta0) ? Float64(θ0_deg) : Float64(theta0)
    ϕ_val  = isnothing(phi)    ? Float64(ϕ_deg)  : Float64(phi)
    st_tag = replace(string(round(Float64(St), digits=2)), "." => "p")
    prefix = isnothing(save_prefix) ? "flap_St$(st_tag)" : String(save_prefix)

    foil   = NACA4(m, p, t)
    motion = FlappingMotion(St=St, h0=h0, θ0_deg=θ0_val, ϕ_deg=ϕ_val)
    return run_sim(foil; motion=motion, Re=Re, L=L,
                   t_end=t_end, t_avg=t_avg,
                   viz=viz, save_prefix=prefix)
end

# ---------- 【课堂实验】批量扫描不同 St，打印指标表 + 保存多 St 尾流流场对比图 ----------
"""
    sweep_st(St_list=[0.10, 0.25, 0.40, 0.55]; h0=0.5, theta0=20.0, phi=90.0,
             L=32, save_path="flap_St_compare.png", show_plot=true)

一键对比多个斯特劳哈尔数 St 下的推力/效率与最终尾涡流场，自动保存对比图 `flap_St_compare.png`。
"""
function sweep_st(St_list=[0.10, 0.25, 0.40, 0.55];
                  h0=0.5, theta0=nothing, phi=nothing,
                  θ0_deg=20.0, ϕ_deg=90.0,
                  Re=1000.0, L=32,
                  save_path="flap_St_compare.png", show_plot=true)
    θ0_val = isnothing(theta0) ? Float64(θ0_deg) : Float64(theta0)
    ϕ_val  = isnothing(phi)    ? Float64(ϕ_deg)  : Float64(phi)
    foil   = NACA4(0.0, 0.4, 0.12)

    println("St\tCt(推力)\tCl(升力)\tCp(功率)\tη(效率)\t尾流类型")
    plts = Plots.Plot[]
    for St in St_list
        motion = FlappingMotion(St=St, h0=h0, θ0_deg=θ0_val, ϕ_deg=ϕ_val)
        r = run_sim(foil; motion=motion, Re=Re, L=L, viz=:none, verbose=false)
        wake_tag = r.Ct > 0.02 ? "射流(推力)" : (r.Ct < -0.02 ? "尾流(阻力)" : "临界中性")
        println("$(round(St, digits=2))\t$(round(r.Ct, digits=3))\t\t$(round(r.Cl, digits=3))\t\t$(round(r.Cp_heave, digits=3))\t\t$(round(r.η_heave, digits=3))\t$(wake_tag)")
        t1 = "St=$(round(St, digits=2)) Vorticity | Ct=$(round(r.Ct, digits=2)), eta=$(round(r.η_heave, digits=2))"
        t2 = "Mean (ū-U)/U [blue: wake, red: jet]"
        p1 = plot_vorticity_snapshot(r.sim, foil, motion, t1; show_cbar=true)
        p2 = plot_mean_velocity(r, motion, t2; x_probe=5.5, show_cbar=true)
        p3 = plot_wake_profile(r, motion; x_probe=5.5)
        push!(plts, p1, p2, p3)
    end

    n = length(St_list)
    lay = grid(n, 3, widths=[0.39, 0.39, 0.22])
    fig = plot(plts...; layout=lay, size=(1360, max(320, 250 * n)), margin=3Plots.mm)
    savefig(fig, save_path)
    show_plot && display(fig)
    println("已保存多 St 瞬时涡量 + 时均流场 + 速度剖面对比图: $(abspath(save_path))")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    sweep_st()
end
