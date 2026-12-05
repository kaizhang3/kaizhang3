# ==============================================================================
# 第 3 讲课堂作业：用优化算法自动寻找最优翼型（复用第 1 讲 FoilLab.jl！）
# 核心策略（多保真优化）：
#   1. 搜索阶段用 L=24、t_end=6 快速评估（每次约 2~4 秒，25 次评估约 1 分钟）
#   2. 找到最优参数后，自动切回第 1 讲标准工况 L=32（或 64）精算复核，
#      与第 1 讲“人工手动调参”的最好结果直接 PK！
# ==============================================================================

const _FOILLAB = isfile(joinpath(@__DIR__, "FoilLab.jl")) ?
    joinpath(@__DIR__, "FoilLab.jl") : joinpath(@__DIR__, "..", "FoilLab.jl")
isfile(_FOILLAB) || error("找不到 FoilLab.jl！请将 FoilLab.jl 与本脚本放在同一个文件夹中。")
isdefined(Main, :FoilLab) || include(_FOILLAB)
using .FoilLab
using Statistics, Random

# ---------- 1. 目标函数（学生只需切换 metric 或改为第 2 讲扑翼目标） ----------
# x = [m, p, t]；优化器默认最小化 f(x)，因此对升阻比取负号
objective(x; L=24) = -evaluate_airfoil(x; metric=:LD, Re=1000.0, α_deg=15.0, L=L)

# ---------- 2. 算法 A：随机搜索（基准对照） ----------
function random_search(f; n_eval=15, seed=42,
                       lo=[0.00, 0.20, 0.08], hi=[0.12, 0.70, 0.18])
    rng = MersenneTwister(seed)
    best_x, best_y = nothing, Inf
    for k in 1:n_eval
        x = lo .+ rand(rng, length(lo)) .* (hi .- lo)
        y = f(x)
        if y < best_y
            best_x, best_y = x, y
            println("[Random #$k] 新最优 Cl/Cd = $(round(-best_y, digits=3)) | x = $(round.(best_x, digits=3))")
        end
    end
    return best_x, -best_y
end

# ---------- 3. 算法 B：Nelder-Mead 单纯形法（无梯度黑盒优化，纯 Julia 免装包） ----------
function nelder_mead(f, x0; step=[0.03, 0.12, 0.03], max_eval=25)
    n = length(x0)
    # 构造初始单纯形（n+1 个顶点）
    simplex = [copy(Float64.(x0))]
    for i in 1:n
        v = copy(Float64.(x0))
        v[i] += step[i]
        push!(simplex, v)
    end
    vals = [f(v) for v in simplex]
    evals = n + 1

    println("[NM 初始化] 最优 Cl/Cd = $(round(-minimum(vals), digits=3))")

    while evals < max_eval
        order = sortperm(vals)
        simplex = simplex[order]
        vals    = vals[order]

        centroid = sum(simplex[1:n]) ./ n
        # 反射 (Reflection)
        xr = centroid .+ (centroid .- simplex[end])
        yr = f(xr); evals += 1

        if yr < vals[1]
            # 扩张 (Expansion)
            xe = centroid .+ 2.0 .* (xr .- centroid)
            ye = f(xe); evals += 1
            if ye < yr
                simplex[end], vals[end] = xe, ye
            else
                simplex[end], vals[end] = xr, yr
            end
            println("[NM eval=$evals] 新最优 Cl/Cd = $(round(-vals[end], digits=3)) | x = $(round.(simplex[end], digits=3))")
        elseif yr < vals[n]
            simplex[end], vals[end] = xr, yr
        else
            # 收缩 (Contraction)
            xc = centroid .+ 0.5 .* (simplex[end] .- centroid)
            yc = f(xc); evals += 1
            if yc < vals[end]
                simplex[end], vals[end] = xc, yc
            else
                # 整体缩小 (Shrink)
                for i in 2:(n+1)
                    simplex[i] = simplex[1] .+ 0.5 .* (simplex[i] .- simplex[1])
                    vals[i] = f(simplex[i]); evals += 1
                    evals >= max_eval && break
                end
            end
        end
    end

    best_i = argmin(vals)
    return simplex[best_i], -vals[best_i]
end

# ---------- 4. 一键运行：快速优化 + 高分辨率复核 ----------
function run_opt_demo(; method=:nelder_mead, max_eval=25, L_search=24, L_verify=32, viz=:live)
    f = x -> objective(x; L=L_search)
    if method == :random
        best_x, _ = random_search(f; n_eval=max_eval)
    else
        # 从第 1 讲的基准对称翼附近出发：m=0.04, p=0.40, t=0.12
        best_x, _ = nelder_mead(f, [0.04, 0.40, 0.12]; max_eval=max_eval)
    end

    println("\n=== 用第 1 讲标准分辨率 (L=$L_verify) 复核并展示最优翼型流场 ===")
    println("最优参数: m=$(round(best_x[1], digits=3)), p=$(round(best_x[2], digits=3)), t=$(round(best_x[3], digits=3))")
    return run_sim(NACA4(best_x[1], best_x[2], best_x[3]);
                   motion=StaticMotion(15.0), Re=1000.0, L=L_verify,
                   viz=viz, save_prefix="lec03_best")
end

# ------------------------------------------------------------------------------
# 【拓展思考题】：把下面这行取消注释，用同一个优化器去优化第 2 讲扑翼的 (St, θ0, ϕ)！
# flapping_obj(u) = -run_sim(NACA4(0.0, 0.4, 0.12);
#     motion=FlappingMotion(St=u[1], h0=0.5, θ0_deg=u[2], ϕ_deg=u[3]),
#     Re=1000.0, L=24, verbose=false).Ct
# ------------------------------------------------------------------------------

if abspath(PROGRAM_FILE) == @__FILE__
    run_opt_demo()
end
