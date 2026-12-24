# ==============================================================================
# 《仿生与优化算法》课堂一键编程实验：4 参数翼型形状 + 攻角联合寻优大比拼
#
# 优化设计变量（4 维连续空间）：
#   x = [m, p, t, α_deg]
#     1. m     ∈ [0.00, 0.15]  最大相对弯度（0 为对称翼）
#     2. p     ∈ [0.15, 0.80]  最大弯度弦向位置
#     3. t     ∈ [0.08, 0.22]  最大相对厚度（≥ 0.08 保证网格解析与结构梁高）
#     4. α_deg ∈ [2.0°, 20.0°] 来流攻角（过小升力不足，过大前缘失速脱涡）
#
# 优化目标：在 Re = 1000 黏性不可压流中，寻找时间平均升阻比 Cl/Cd 最大的方案
# 硬性算力预算：每种优化算法最多只允许调用 BUDGET = 50 次 WaterLily CFD 仿真！
#
# 一键运行方式（终端或 VS Code REPL，默认开启实时动态曲线与翼型演化画面 viz=:live）：
#   JULIA_NUM_THREADS=auto julia student_airfoil_opt.jl
# 或在 Julia REPL 中：
#   include("student_airfoil_opt.jl")
#   run_classroom_pk(budget=50, seed=2026)              # 实时观看 6 类算法收敛曲线攀升与翼型变形！
#   run_classroom_pk(budget=50, seed=2026, viz=:gif)    # 同时录制动态演化动图 class_4param_live.gif
# ==============================================================================

using Random, Statistics, LinearAlgebra, Printf, Plots

const _FOILLAB = isfile(joinpath(@__DIR__, "FoilLab.jl")) ?
    joinpath(@__DIR__, "FoilLab.jl") : joinpath(@__DIR__, "..", "FoilLab.jl")
isfile(_FOILLAB) || error("找不到 FoilLab.jl！请将 FoilLab.jl 与本脚本放在同一个文件夹中。")
isdefined(Main, :FoilLab) || include(_FOILLAB)
using .FoilLab

# ==================== 学生可自由调整的实验区 ====================
const DEFAULT_BUDGET = 50     # 每种算法的硬上限：最多跑 50 次 WaterLily 流场评估
const DEFAULT_SEED   = 2026   # 课堂互动：改成你的学号后四位，和邻座对比随机初值影响！
# ================================================================

# 4 参数物理上下界：[m, p, t, α_deg]
const LO = [0.00, 0.15, 0.08,  2.0]
const HI = [0.15, 0.80, 0.22, 20.0]
const SHAPE_BOUNDS = ((LO[1], HI[1]), (LO[2], HI[2]), (LO[3], HI[3]))

to_phys(u) = LO .+ clamp.(u, 0.0, 1.0) .* (HI .- LO)
to_norm(x) = clamp.((x .- LO) ./ (HI .- LO), 0.0, 1.0)

# 单次快速 WaterLily 流场评估（L=24, t*=6.0，取后半段 t*∈[3,6] 平均升阻比 Cl/Cd）
function cfd_score_norm(u::AbstractVector; L::Int=24, t_end::Real=6.0, t_avg::Real=3.0)
    x = to_phys(u)
    return evaluate_airfoil(x[1:3]; metric=:LD, Re=1000.0, α_deg=x[4],
                            L=L, t_end=t_end, t_avg=t_avg, bounds=SHAPE_BOUNDS)
end

# 严格预算锁追踪器：记录每次 CFD 评估、历史里程碑翼型与实时绘图回调
mutable struct BudgetTracker
    max_eval::Int
    n_eval::Int
    best_val::Float64
    best_u::Vector{Float64}
    hist_best::Vector{Float64}
    hist_trial::Vector{Float64}
    milestones::Vector{Vector{Float64}}   # 记录历次刷新纪录时的归一化参数 u，用于绘制翼型演化残影
    on_step::Union{Nothing,Function}      # 实时刷新画面回调 on_step(tr)
end
BudgetTracker(max_eval::Int; on_step=nothing) =
    BudgetTracker(max_eval, 0, -Inf, fill(0.5, 4), Float64[], Float64[], Vector{Float64}[], on_step)

# 批量并行评估候选解（随机数在外部顺序生成，确保多线程加速与单线程结果 100% 一致，并触发实时动态刷新）
function eval_batch!(tr::BudgetTracker, cands::Vector{Vector{Float64}})
    rem = tr.max_eval - tr.n_eval
    rem <= 0 && return Float64[]
    k = min(length(cands), rem)
    sub = [clamp.(cands[i], 0.0, 1.0) for i in 1:k]
    vals = Vector{Float64}(undef, k)
    Threads.@threads for i in 1:k
        vals[i] = cfd_score_norm(sub[i])
    end
    shown_in_batch = false
    for i in 1:k
        tr.n_eval += 1
        push!(tr.hist_trial, vals[i])
        improved = vals[i] > tr.best_val
        if improved
            tr.best_val = vals[i]
            tr.best_u = copy(sub[i])
            push!(tr.milestones, copy(sub[i]))
        end
        push!(tr.hist_best, tr.best_val)
        # 每当发现更优翼型（外形变形 + 曲线跃升）或当前批次结束（曲线向前推进）时实时刷新画面
        if !isnothing(tr.on_step) && (improved || i == k)
            if !(shown_in_batch && !improved && i < k)
                tr.on_step(tr)
                shown_in_batch = true
            end
        end
    end
    return vals
end

function pad_history!(tr::BudgetTracker)
    while length(tr.hist_best) < tr.max_eval
        push!(tr.hist_best, tr.best_val)
        push!(tr.hist_trial, tr.best_val)
    end
    !isnothing(tr.on_step) && tr.on_step(tr)
    return tr
end

# ---------- 算法 1：纯随机搜索（4D 空间盲目撒点基线） ----------
function opt_random(; budget::Int=DEFAULT_BUDGET, seed::Int=DEFAULT_SEED, on_step=nothing)
    rng = MersenneTwister(seed + 101)
    tr = BudgetTracker(budget; on_step=on_step)
    cands = [rand(rng, 4) for _ in 1:budget]
    # 分小批并行评估以便实时观察曲线逐步推进（预生成随机数序列完全不变）
    chunk = 5
    for s in 1:chunk:budget
        eval_batch!(tr, cands[s:min(s + chunk - 1, budget)])
    end
    return pad_history!(tr)
end

# ---------- 算法 2：传统有限差分梯度上升（4D 每步差分需 1+4=5 次 CFD！） ----------
function opt_fd_gradient(; budget::Int=DEFAULT_BUDGET, seed::Int=DEFAULT_SEED, h::Float64=0.012, lr::Float64=0.20, on_step=nothing)
    rng = MersenneTwister(seed + 202)
    tr = BudgetTracker(budget; on_step=on_step)
    # 从中等偏大攻角随机初值起步（模拟人工经验初猜，极易遇上失速分离区非定常毛刺）
    u = [0.05 + 0.35 * rand(rng), 0.25 + 0.50 * rand(rng), 0.25 + 0.55 * rand(rng), 0.55 + 0.35 * rand(rng)]
    f0 = eval_batch!(tr, [u])[1]

    while tr.n_eval < budget
        perturbs = Vector{Vector{Float64}}(undef, 4)
        steps = zeros(4)
        for d in 1:4
            up = copy(u)
            sd = (u[d] + h <= 1.0) ? h : -h
            up[d] += sd
            perturbs[d] = up
            steps[d] = sd
        end
        fps = eval_batch!(tr, perturbs)
        length(fps) < 4 && break

        g = [(fps[d] - f0) / steps[d] for d in 1:4]
        gn = sqrt(sum(abs2, g))
        gn < 1e-8 && break

        tr.n_eval >= budget && break
        u_new = clamp.(u .+ lr .* (g ./ gn), 0.0, 1.0)
        f_new = eval_batch!(tr, [u_new])[1]
        if f_new > f0
            u, f0 = u_new, f_new
        else
            lr *= 0.5
            lr < 0.02 && break
        end
    end
    return pad_history!(tr)
end

# ---------- 算法 3：连续域蚁群算法 ACO_R（精英解归档信息素 + 自适应高斯核采样） ----------
function opt_aco_r(; budget::Int=DEFAULT_BUDGET, seed::Int=DEFAULT_SEED, k_archive::Int=10, n_ants::Int=8, q::Float64=0.35, xi::Float64=0.85, on_step=nothing)
    rng = MersenneTwister(seed + 303)
    tr = BudgetTracker(budget; on_step=on_step)
    init_cands = [rand(rng, 4) for _ in 1:k_archive]
    init_vals = Float64[]
    for s in 1:5:k_archive
        append!(init_vals, eval_batch!(tr, init_cands[s:min(s + 4, k_archive)]))
    end

    archive_u = [copy(init_cands[i]) for i in 1:length(init_vals)]
    archive_v = copy(init_vals)
    ord = sortperm(archive_v, rev=true)
    archive_u, archive_v = archive_u[ord], archive_v[ord]

    # 按排名分配高斯信息素权重
    k_eff = length(archive_u)
    weights = [exp(-(r - 1)^2 / (2 * (q * k_eff)^2)) for r in 1:k_eff]
    probs = weights ./ sum(weights)
    cdf_w = cumsum(probs)

    while tr.n_eval < budget
        m_batch = min(n_ants, budget - tr.n_eval)
        ants = Vector{Vector{Float64}}(undef, m_batch)
        for a in 1:m_batch
            rv = rand(rng)
            idx = something(findfirst(>=(rv), cdf_w), k_eff)
            leader = archive_u[idx]
            child = zeros(4)
            for d in 1:4
                # 以归档解之间的平均距离自适应估计当前信息素扩散宽度
                sigma_d = xi * sum(abs(archive_u[e][d] - leader[d]) for e in 1:k_eff) / max(1, k_eff - 1)
                sigma_d = max(sigma_d, 0.025)
                child[d] = clamp(leader[d] + sigma_d * randn(rng), 0.0, 1.0)
            end
            ants[a] = child
        end
        vals = eval_batch!(tr, ants)
        append!(archive_u, ants[1:length(vals)])
        append!(archive_v, vals)
        ord = sortperm(archive_v, rev=true)[1:k_eff]
        archive_u, archive_v = archive_u[ord], archive_v[ord]
    end
    return pad_history!(tr)
end

# ---------- 算法 4：粒子群优化 PSO（个体最优 + 全局最优双记忆协同） ----------
function opt_pso(; budget::Int=DEFAULT_BUDGET, seed::Int=DEFAULT_SEED, n_p::Int=8, c1::Float64=1.55, c2::Float64=1.65, on_step=nothing)
    rng = MersenneTwister(seed + 404)
    tr = BudgetTracker(budget; on_step=on_step)
    X = [rand(rng, 4) for _ in 1:n_p]
    V = [(rand(rng, 4) .- 0.5) .* 0.28 for _ in 1:n_p]
    Pv = eval_batch!(tr, X)
    P = [copy(X[i]) for i in 1:length(Pv)]

    gi = argmax(Pv)
    G = copy(P[gi]); Gv = Pv[gi]
    n_iters = cld(max(1, budget - n_p), n_p)
    iter = 0

    while tr.n_eval < budget
        iter += 1
        w = 0.74 - 0.36 * min(1.0, iter / n_iters)
        m_batch = min(n_p, budget - tr.n_eval)
        next_X = Vector{Vector{Float64}}(undef, m_batch)
        for i in 1:m_batch
            r1, r2 = rand(rng, 4), rand(rng, 4)
            V[i] = clamp.(w .* V[i] .+ c1 .* r1 .* (P[i] .- X[i]) .+ c2 .* r2 .* (G .- X[i]), -0.32, 0.32)
            X[i] = clamp.(X[i] .+ V[i], 0.0, 1.0)
            next_X[i] = copy(X[i])
        end
        vals = eval_batch!(tr, next_X)
        for i in 1:length(vals)
            if vals[i] > Pv[i]
                Pv[i] = vals[i]; P[i] = copy(next_X[i])
                if vals[i] > Gv
                    Gv = vals[i]; G = copy(next_X[i])
                end
            end
        end
    end
    return pad_history!(tr)
end

# ---------- 算法 5：实数编码遗传算法 GA（锦标赛选择 + BLX 交叉 + 高斯变异 + 精英保留） ----------
function opt_ga(; budget::Int=DEFAULT_BUDGET, seed::Int=DEFAULT_SEED, n_pop::Int=8, pm::Float64=0.28, sigma::Float64=0.12, on_step=nothing)
    rng = MersenneTwister(seed + 505)
    tr = BudgetTracker(budget; on_step=on_step)
    pop = [rand(rng, 4) for _ in 1:n_pop]
    fit = eval_batch!(tr, pop)

    while tr.n_eval < budget
        bi = argmax(fit)
        elite_u, elite_v = copy(pop[bi]), fit[bi]
        n_off = min(n_pop - 1, budget - tr.n_eval)
        offspring = Vector{Vector{Float64}}(undef, n_off)

        for k in 1:n_off
            i1, j1 = rand(rng, 1:length(pop), 2); p1 = fit[i1] >= fit[j1] ? pop[i1] : pop[j1]
            i2, j2 = rand(rng, 1:length(pop), 2); p2 = fit[i2] >= fit[j2] ? pop[i2] : pop[j2]
            blend = -0.20 .+ 1.40 .* rand(rng, 4)
            child = clamp.(blend .* p1 .+ (1.0 .- blend) .* p2, 0.0, 1.0)
            for d in 1:4
                if rand(rng) < pm
                    child[d] = clamp(child[d] + sigma * randn(rng), 0.0, 1.0)
                end
            end
            offspring[k] = child
        end
        off_vals = eval_batch!(tr, offspring)
        if length(off_vals) == n_pop - 1
            pop = vcat([elite_u], offspring)
            fit = vcat([elite_v], off_vals)
        end
    end
    return pad_history!(tr)
end

# ---------- 算法 6：高斯过程代理 / 贝叶斯优化 GP-BO（Kriging + 期望提升 EI，纯标准库零额外依赖） ----------
# 标准正态分布 PDF 与 CDF（Abramowitz & Stegun 7.1.26 高精度有理逼近，无需安装 SpecialFunctions）
@inline _norm_pdf(z::Float64) = 0.3989422804014327 * exp(-0.5 * z * z)
@inline function _norm_cdf(z::Float64)
    az = abs(z)
    t = 1.0 / (1.0 + 0.2316419 * az)
    poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + 1.330274429 * t))))
    p = 1.0 - _norm_pdf(az) * poly
    return z >= 0.0 ? p : 1.0 - p
end

# Matérn 5/2 各向同性协方差核（比高斯核更贴合含局部气动转捩/分离梯度的工程物理响应面）
@inline function _matern52(u::Vector{Float64}, v::Vector{Float64}, ell::Float64)
    d2 = 0.0
    @inbounds for k in 1:4
        dk = (u[k] - v[k]) / ell
        d2 += dk * dk
    end
    r = sqrt(5.0 * d2)
    return (1.0 + r + (5.0 / 3.0) * d2) * exp(-r)
end

# 四维拉丁超立方空间均匀初始布点（LHS）
function _lhs_design(rng::AbstractRNG, n_pts::Int, dim::Int=4)
    pts = [zeros(dim) for _ in 1:n_pts]
    for d in 1:dim
        perm = randperm(rng, n_pts)
        for i in 1:n_pts
            pts[i][d] = (perm[i] - rand(rng)) / n_pts
        end
    end
    return pts
end

function opt_gp_bo(; budget::Int=DEFAULT_BUDGET, seed::Int=DEFAULT_SEED, n_init::Int=12, batch_size::Int=4, on_step=nothing)
    rng = MersenneTwister(seed + 606)
    tr = BudgetTracker(budget; on_step=on_step)
    n0 = min(n_init, budget)

    # 第 1 步：用拉丁超立方采样（LHS）铺设少量初始 CFD 样本库（分 4 个一批评估以便实时展示铺网过程）
    X_obs = _lhs_design(rng, n0, 4)
    Y_obs = Float64[]
    for s in 1:4:n0
        append!(Y_obs, eval_batch!(tr, X_obs[s:min(s + 3, n0)]))
    end

    # 第 2 步：代理建模 -> 毫秒级扫数千候选点的期望提升 EI -> 批量调用真实 CFD 更新代理
    ell_grid = (0.18, 0.28, 0.42, 0.62)
    nugget   = 0.03^2   # 噪声项吸收粗网格 cut-cell 数值毛刺，防止过拟合

    while tr.n_eval < budget
        m_batch = min(batch_size, budget - tr.n_eval)
        X_work = [copy(x) for x in X_obs]
        Y_work = copy(Y_obs)

        # 通过最大化对数边际似然自动挑选当前最适配的核函数相关长度 ell
        ym = mean(Y_work)
        ys = max(std(Y_work), 1e-4)
        yn = (Y_work .- ym) ./ ys
        n_cur = length(X_work)
        best_ell, best_lml = 0.30, -Inf
        for ell_c in ell_grid
            K = Matrix{Float64}(undef, n_cur, n_cur)
            for j in 1:n_cur, i in 1:n_cur
                K[i, j] = _matern52(X_work[i], X_work[j], ell_c) + (i == j ? nugget : 0.0)
            end
            C = cholesky(Symmetric(K); check=false)
            issuccess(C) || continue
            alpha = C \ yn
            logdetK = 2.0 * sum(log, diag(C.U))
            lml = -0.5 * dot(yn, alpha) - 0.5 * logdetK
            if lml > best_lml
                best_lml, best_ell = lml, ell_c
            end
        end

        # 采用 Kriging-Believer 并行加点：每挑出一个高 EI 点，先用代理均值临时占位以压低周围不确定度，确保同批点分散探索
        chosen = Vector{Vector{Float64}}(undef, m_batch)
        for b in 1:m_batch
            nw = length(X_work)
            ym_w = mean(Y_work)
            ys_w = max(std(Y_work), 1e-4)
            yn_w = (Y_work .- ym_w) ./ ys_w
            ymax_n = maximum(yn_w)

            K = Matrix{Float64}(undef, nw, nw)
            for j in 1:nw, i in 1:nw
                K[i, j] = _matern52(X_work[i], X_work[j], best_ell) + (i == j ? nugget : 0.0)
            end
            C = cholesky(Symmetric(K))
            alpha = C \ yn_w

            # 在代理面上零成本生成 2400 个全局+局部加密候选点（耗时 < 2 毫秒！）
            n_glob, n_loc = 1800, 600
            top_idx = sortperm(Y_work, rev=true)[1:min(3, nw)]
            best_cand = rand(rng, 4)
            best_ei   = -1.0
            k_star    = Vector{Float64}(undef, nw)

            for c_idx in 1:(n_glob + n_loc)
                cand = if c_idx <= n_glob
                    rand(rng, 4)
                else
                    anchor = X_work[top_idx[mod1(c_idx, length(top_idx))]]
                    clamp.(anchor .+ 0.08 .* randn(rng, 4), 0.0, 1.0)
                end
                @inbounds for i in 1:nw
                    k_star[i] = _matern52(cand, X_work[i], best_ell)
                end
                mu_n = dot(k_star, alpha)
                v_vec = C.L \ k_star
                s2 = max(1.0 - dot(v_vec, v_vec), 1e-9)
                sig_n = sqrt(s2)

                imp = mu_n - ymax_n - 0.01
                z = imp / sig_n
                ei = imp * _norm_cdf(z) + sig_n * _norm_pdf(z)
                if ei > best_ei
                    best_ei = ei
                    best_cand = cand
                end
            end

            chosen[b] = best_cand
            # Kriging-Believer 占位更新，使同批次后续候选点自动避开已选区域
            for i in 1:nw
                k_star[i] = _matern52(best_cand, X_work[i], best_ell)
            end
            pred_y = ym_w + ys_w * dot(k_star, alpha)
            push!(X_work, best_cand)
            push!(Y_work, pred_y)
        end

        new_vals = eval_batch!(tr, chosen)
        append!(X_obs, chosen[1:length(new_vals)])
        append!(Y_obs, new_vals)
    end
    return pad_history!(tr)
end

# 生成带攻角旋转姿态的二维翼型轮廓坐标与中弧线（用于实时变形动画与多算法叠画对比）
function tilted_foil_xy(m::Real, p::Real, t::Real, α_deg::Real; y_offset::Real=0.0)
    foil = NACA4(Float64(m), Float64(p), Float64(t))
    pts, _ = FoilLab.build_polygon(foil, 1.0; pivot=0.25)
    α = deg2rad(Float64(α_deg))
    c, s = cos(α), sin(α)
    n = length(pts)
    xs = Vector{Float64}(undef, n + 1)
    ys = Vector{Float64}(undef, n + 1)
    for i in 1:n
        px, py = Float64(pts[i][1]), Float64(pts[i][2])
        xs[i] = 0.25 + c * px + s * py
        ys[i] = y_offset - s * px + c * py
    end
    xs[n + 1] = xs[1]
    ys[n + 1] = ys[1]
    return xs, ys
end

function tilted_camber_xy(m::Real, p::Real, t::Real, α_deg::Real; y_offset::Real=0.0, n_pts::Int=35)
    foil = NACA4(Float64(m), Float64(p), Float64(t))
    α = deg2rad(Float64(α_deg))
    c, s = cos(α), sin(α)
    xs = Vector{Float64}(undef, n_pts)
    ys = Vector{Float64}(undef, n_pts)
    for (k, sc) in enumerate(range(0.0, 1.0, length=n_pts))
        yc, _, _ = FoilLab.profile_eval(foil, Float64(sc))
        px = Float64(sc) - 0.25
        xs[k] = 0.25 + c * px + s * yc
        ys[k] = y_offset - s * px + c * yc
    end
    return xs, ys
end

# 跨终端/VS Code 实时刷新图窗辅助函数
function _flush_live_plot(plt, pause_s::Real)
    if isinteractive()
        display(plt)
    else
        gui(plt)
    end
    pause_s > 0 && sleep(pause_s)
end

# 构建实时双栏动态监控面板：左栏曲线逐点攀升，右栏翼型弯度/厚度/攻角实时演化
function make_live_dashboard(algos_meta, finished_trackers::Dict{String,BudgetTracker},
                             cur_code::String, cur_col, cur_ls, cur_tr::BudgetTracker,
                             budget::Int, seed::Int, ref_0012_ld::Float64, ref_6408_ld::Float64)
    n_cur = length(cur_tr.hist_best)
    ymax_plot = max(5.25, (isfinite(cur_tr.best_val) ? cur_tr.best_val + 0.25 : 5.25))

    # (a) 左栏：固定坐标轴范围，已完成算法曲线 + 当前算法实时试探散点与攀升阶梯线
    p_left = plot(; xlabel="WaterLily CFD Evaluations (Budget = $budget)",
                  ylabel="Coarse-Grid Cl / Cd (L=24)",
                  title="(a) Live Optimization Curve  [$cur_code: Eval $n_cur / $budget]",
                  xlims=(0, budget + 1), ylims=(1.65, ymax_plot),
                  titlefontsize=10, guidefontsize=9, legend=:bottomright,
                  framestyle=:box, gridalpha=0.25)

    hline!(p_left, [ref_6408_ld]; color=:black, ls=:dashdot, lw=1.1, label="Manual NACA6408 @ 15 deg")
    hline!(p_left, [ref_0012_ld]; color=:gray70, ls=:dot, lw=1.0, label="Baseline NACA0012 @ 15 deg")

    for (acode, col, ls_style) in algos_meta
        if haskey(finished_trackers, acode)
            htr = finished_trackers[acode]
            plot!(p_left, 1:length(htr.hist_best), htr.hist_best;
                  color=col, ls=ls_style, lw=1.8, alpha=0.78,
                  label="$acode ($(round(htr.best_val, digits=2)))")
        end
    end

    if n_cur >= 1
        # 画出当前算法每一次真实 CFD 试探散点（直观看到随机撒网、差分微扰、群体聚拢或代理跳点）
        n_tr = length(cur_tr.hist_trial)
        if n_tr >= 1
            y_dots = clamp.(cur_tr.hist_trial, 1.70, ymax_plot - 0.04)
            scatter!(p_left, 1:n_tr, y_dots;
                     color=cur_col, markeralpha=0.34, markerstrokewidth=0,
                     markersize=3.4, label="")
        end
        # 当前算法逐步攀升的最优曲线 + 前端高亮圆点
        plot!(p_left, 1:n_cur, clamp.(cur_tr.hist_best, 1.70, ymax_plot);
              color=cur_col, ls=cur_ls, lw=2.8,
              label=">> $cur_code ($(round(cur_tr.best_val, digits=2)))")
        scatter!(p_left, [n_cur], [clamp(cur_tr.best_val, 1.70, ymax_plot)];
                 color=cur_col, markersize=6.0, markerstrokecolor=:white,
                 markerstrokewidth=1.0, label="")
    end

    # (b) 右栏：1:1 真实比例风洞视窗，实时展示翼型弯度/厚度/攻角演化与历史残影
    p_right = plot(; xlabel="Chordwise x / c  (Freestream U ->)",
                   ylabel="Vertical y / c",
                   title="(b) Live Airfoil Shape & AoA Morphing",
                   xlims=(-0.24, 1.20), ylims=(-0.48, 0.48),
                   aspect_ratio=:equal, titlefontsize=10, guidefontsize=9,
                   framestyle=:box, gridalpha=0.18, legend=false)

    # 来流风向指示箭头与水平弦向基准线
    plot!(p_right, [-0.22, 1.16], [0.0, 0.0]; color=:gray85, ls=:dot, lw=0.9)
    for y_arr in (-0.18, 0.0, 0.18)
        plot!(p_right, [-0.20, -0.08], [y_arr, y_arr]; arrow=true, color=:steelblue, lw=1.3, alpha=0.65)
    end
    annotate!(p_right, -0.14, 0.25, text("U ->", 8, :steelblue, :center))

    # 灰色虚线背景参照：初始对称翼 NACA 0012 @ 15° 大攻角失速姿态
    bx, by = tilted_foil_xy(0.00, 0.40, 0.12, 15.0)
    plot!(p_right, bx, by; color=:gray65, ls=:dash, lw=1.25)

    if n_cur >= 1 && isfinite(cur_tr.best_val)
        # 叠画最近 3 次刷新纪录时的历史翼型残影（清晰呈现弯度拱起、变薄与攻角下调轨迹）
        n_ms = length(cur_tr.milestones)
        if n_ms >= 2
            ghost_indices = max(1, n_ms - 3):(n_ms - 1)
            for (g_ord, g_idx) in enumerate(ghost_indices)
                gx_p = to_phys(cur_tr.milestones[g_idx])
                gxs, gys = tilted_foil_xy(gx_p[1], gx_p[2], gx_p[3], gx_p[4])
                a_line = 0.16 + 0.10 * g_ord
                plot!(p_right, Shape(gxs, gys);
                      fillcolor=cur_col, fillalpha=0.04 * g_ord,
                      linecolor=cur_col, linealpha=a_line, ls=:dot, lw=1.1)
            end
        end

        # 当前最优翼型实体 + 内部中弧线（弯度脊线）+ 1/4 弦长转轴锚点
        xp = to_phys(cur_tr.best_u)
        fxs, fys = tilted_foil_xy(xp[1], xp[2], xp[3], xp[4])
        cxs, cys = tilted_camber_xy(xp[1], xp[2], xp[3], xp[4])
        plot!(p_right, Shape(fxs, fys); fillcolor=cur_col, fillalpha=0.34, linecolor=cur_col, lw=2.5)
        plot!(p_right, cxs, cys; color=cur_col, ls=:dash, lw=1.3, alpha=0.85)
        scatter!(p_right, [0.25], [0.0]; color=:black, markersize=3.5)

        # 上下安全留白区实时参数仪表盘（严格避开翼型几何包络 [-0.27, +0.26]）
        hud_top = @sprintf("[%s]  Eval %2d / %d   |   Best Cl/Cd = %.3f",
                           cur_code, n_cur, budget, cur_tr.best_val)
        hud_b1  = @sprintf("Camber m = %.3f (%.1f%%)    Peak pos p = %.2f    Thick t = %.3f (%.1f%%)",
                           xp[1], 100 * xp[1], xp[2], xp[3], 100 * xp[3])
        hud_b2  = @sprintf("AoA = %5.2f deg    (gray dashed: baseline NACA0012 @ 15.0 deg)", xp[4])
        annotate!(p_right, 0.48,  0.40, text(hud_top, 8, cur_col, :center))
        annotate!(p_right, 0.48, -0.34, text(hud_b1,  7, :black,  :center))
        annotate!(p_right, 0.48, -0.42, text(hud_b2,  7, :gray40, :center))
    end

    return plot(p_left, p_right; layout=@layout([a{0.52w} b{0.48w}]), size=(1060, 440), margin=3.5Plots.mm)
end

# ==================== 课堂一键擂台主入口 ====================
"""
    run_classroom_pk(; budget=50, seed=2026, L_verify=32, viz=:live, frame_pause=0.05)

一键运行 6 类优化算法同预算擂台赛：
- `viz = :live`（默认）：实时动态显示优化收敛曲线逐步攀升 + 翼型几何/攻角平滑变形演化
- `viz = :gif` ：除保存终局三合一对比图外，同步导出动态演化过程动图 `class_4param_live.gif`
- `viz = :none`：关闭实时刷新，全速静默计算并仅保存终局对比图 `class_4param_pk.png`
"""
function run_classroom_pk(; budget::Int=DEFAULT_BUDGET, seed::Int=DEFAULT_SEED,
                          L_verify::Int=32, viz::Symbol=:live, frame_pause::Real=0.05)
    t0 = time()
    println("==========================================================================")
    println("《仿生与优化算法》课堂实验：4 参数翼型 + 攻角联合寻优 (WaterLily CFD)")
    println("设计空间：m ∈ [0, 0.15], p ∈ [0.15, 0.80], t ∈ [0.08, 0.22], α ∈ [2°, 20°]")
    println("工况与预算：Re = 1000 | 每种算法最多 $budget 次 CFD 评估 | 随机种子 = $seed | 实时可视化 = $viz")
    println("==========================================================================\n")

    algos = [
        ("Random", "纯随机搜索  ", :gray55,     :dot,   cb -> opt_random(budget=budget, seed=seed, on_step=cb)),
        ("FD-GD",  "有限差分梯度", :royalblue,  :dash,  cb -> opt_fd_gradient(budget=budget, seed=seed, on_step=cb)),
        ("ACO-R",  "连续域蚁群  ", :darkorange, :solid, cb -> opt_aco_r(budget=budget, seed=seed, on_step=cb)),
        ("PSO",    "粒子群优化  ", :firebrick,  :solid, cb -> opt_pso(budget=budget, seed=seed, on_step=cb)),
        ("GA",     "实数遗传算法", :seagreen,   :solid, cb -> opt_ga(budget=budget, seed=seed, on_step=cb)),
        ("GP-BO",  "贝叶斯代理  ", :purple4,    :solid, cb -> opt_gp_bo(budget=budget, seed=seed, on_step=cb)),
    ]
    algos_meta = [(a[1], a[3], a[4]) for a in algos]

    # 先测第 1 讲固定 15° 攻角基线（NACA 0012 与人工调参 NACA 6408）作参照
    ref_0012 = run_sim(NACA4(0.00, 0.40, 0.12); motion=StaticMotion(15.0), Re=1000.0, L=L_verify, t_end=24.0, t_avg=12.0, viz=:none, verbose=false)
    ref_6408 = run_sim(NACA4(0.06, 0.40, 0.08); motion=StaticMotion(15.0), Re=1000.0, L=L_verify, t_end=24.0, t_avg=12.0, viz=:none, verbose=false)
    @printf("【参照基线 L=%d】对称翼 NACA 0012 (α=15°): Cl/Cd = %.3f | 第1讲手工 NACA 6408 (α=15°): Cl/Cd = %.3f\n\n",
            L_verify, ref_0012.LD, ref_6408.LD)

    trackers = Dict{String,BudgetTracker}()
    best_phys = Dict{String,Vector{Float64}}()
    hires_res = Dict{String,SimResult}()
    anim = (viz == :gif) ? Animation() : nothing

    for (code, cname, col, ls_style, runner) in algos
        ta = time()
        step_cb = if viz == :none
            nothing
        else
            tr_now -> begin
                plt_live = make_live_dashboard(algos_meta, trackers, code, col, ls_style, tr_now,
                                               budget, seed, ref_0012.LD, ref_6408.LD)
                if viz == :live
                    _flush_live_plot(plt_live, frame_pause)
                elseif viz == :gif
                    frame(anim, plt_live)
                end
            end
        end

        tr = runner(step_cb)
        trackers[code] = tr
        xp = to_phys(tr.best_u)
        best_phys[code] = xp
        @printf("  %-6s (%s) 搜索完成 (%2d 次评估, %4.1fs) -> 快速网格 Cl/Cd = %.3f | [m=%.3f, p=%.2f, t=%.3f, α=%5.2f°]\n",
                code, cname, tr.n_eval, time() - ta, tr.best_val, xp[1], xp[2], xp[3], xp[4])
    end

    if viz == :gif && !isnothing(anim)
        gif_path = joinpath(@__DIR__, "class_4param_live.gif")
        gif(anim, gif_path; fps=8, show_msg=false)
        println("\n  已保存实时寻优演化动图：$gif_path")
    end

    println("\n>>> 正在使用标准分辨率 (L=$L_verify, t*=24, 统计后半段时均) 统一复核 $(length(algos)) 种算法最优方案 ...")
    codes = [a[1] for a in algos]
    verify_out = Vector{SimResult}(undef, length(algos))
    Threads.@threads for i in eachindex(algos)
        xp = best_phys[codes[i]]
        verify_out[i] = run_sim(NACA4(xp[1], xp[2], xp[3]); motion=StaticMotion(xp[4]),
                                Re=1000.0, L=L_verify, t_end=24.0, t_avg=12.0, viz=:none, verbose=false)
    end
    for i in eachindex(algos)
        hires_res[codes[i]] = verify_out[i]
    end

    # 按高分辨率复核真实升阻比排序放榜
    ranking = sort(collect(1:length(algos)), by = i -> hires_res[algos[i][1]].LD, rev=true)
    println("\n==================== 终局裁判排行榜 (L=$L_verify 高清流场复核) ====================")
    println("名次 | 算法           | 复核 Cl/Cd |   Cl   |   Cd   | 最优形状与攻角 [m, p, t, α]")
    println("-----+----------------+------------+--------+--------+-----------------------------------")
    for (rk, idx) in enumerate(ranking)
        code, cname, _, _, _ = algos[idx]
        r = hires_res[code]
        xp = best_phys[code]
        tag = rk == 1 ? "★" : " "
        @printf(" %s#%d | %-6s %s |   %6.3f   | %6.3f | %6.3f | m=%.3f, p=%.2f, t=%.3f, α=%5.2f°\n",
                tag, rk, code, cname, r.LD, r.Cl, r.Cd, xp[1], xp[2], xp[3], xp[4])
    end
    println("===================================================================================")

    champ_idx = ranking[1]
    champ_code = algos[champ_idx][1]
    champ_res  = hires_res[champ_code]
    champ_x    = best_phys[champ_code]

    # ---------- 自动绘制三合一科研对比汇总图 (英文/数学轴标签确保跨平台 0 乱码) ----------
    # (a) 左上：50 步评估预算收敛曲线
    p_conv = plot(; xlabel="WaterLily CFD Evaluations (Budget = $budget)",
                  ylabel="Best Coarse-Grid Cl / Cd (L=24)",
                  title="(a) 4-Param Convergence History (Seed=$seed)",
                  titlefontsize=10, guidefontsize=9, legend=:bottomright, framestyle=:box, gridalpha=0.25)
    for (code, _, col, ls_style, _) in algos
        tr = trackers[code]
        lw_val = (code == champ_code) ? 2.6 : 1.9
        plot!(p_conv, 1:length(tr.hist_best), tr.hist_best;
              label="$code (L32=$(round(hires_res[code].LD, digits=2)))",
              color=col, ls=ls_style, lw=lw_val)
    end
    hline!(p_conv, [ref_6408.LD]; color=:black, ls=:dashdot, lw=1.2, label="Manual NACA6408 @ 15 deg")

    # (b) 右上：6 种算法找出的最优翼型截面 + 真实攻角倾角对比
    p_foils = plot(; xlabel="Chordwise x / c (Freestream U ->)",
                   ylabel="Ranked Attitude",
                   title="(b) Optimal Airfoil Shapes & AoA Attitude",
                   titlefontsize=10, guidefontsize=9, framestyle=:box,
                   xlims=(-0.08, 2.30), ylims=(-0.22, 1.72), aspect_ratio=:equal, yticks=false, legend=false)
    for (slot, idx) in enumerate(reverse(ranking))
        code, _, col, _, _ = algos[idx]
        xp = best_phys[code]
        y0 = (slot - 1) * 0.285
        plot!(p_foils, [-0.05, 1.02], [y0, y0]; color=:gray85, ls=:dot, lw=0.8)
        fxs, fys = tilted_foil_xy(xp[1], xp[2], xp[3], xp[4]; y_offset=y0)
        plot!(p_foils, Shape(fxs, fys); fillcolor=col, fillalpha=0.28, linecolor=col, lw=1.8)
        lbl = @sprintf("%s: L/D=%.2f (AoA=%.1f deg)", code, hires_res[code].LD, xp[4])
        annotate!(p_foils, 1.04, y0, text(lbl, 7, col, :left))
    end

    # (c) 下方通栏：全场总冠军 L=32 涡量场快照
    champ_foil = NACA4(champ_x[1], champ_x[2], champ_x[3])
    champ_mot  = StaticMotion(champ_x[4])
    nx, ny = FoilLab.domain_dims(L_verify, champ_mot)
    center = (Float32(1.8 * L_verify), Float32(ny / 2))
    pts, _ = FoilLab.build_polygon(champ_foil, L_verify; pivot=champ_mot.pivot)
    ω_field = FoilLab.compute_vorticity(champ_res.sim)
    t_raw = champ_res.ts[end] * L_verify
    foil_sh = FoilLab.body_world_polygon(pts, champ_mot, L_verify, 1.0, center, t_raw)
    xs_g = ((1:nx) .- 0.5) ./ L_verify
    ys_g = ((1:ny) .- 0.5) ./ L_verify
    vort_title = @sprintf("(c) Champion [%s] Vorticity (L=%d): m=%.3f, p=%.2f, t=%.3f, AoA=%.1f deg => Mean Cl/Cd = %.3f",
                          champ_code, L_verify, champ_x[1], champ_x[2], champ_x[3], champ_x[4], champ_res.LD)
    p_vort = FoilLab.make_vorticity_plot(ω_field, xs_g, ys_g, foil_sh, vort_title; clims=(-8.0, 8.0), show_cbar=false)

    l_grid = @layout [a{0.52w} b{0.48w}; c{0.48h}]
    fig_all = plot(p_conv, p_foils, p_vort; layout=l_grid, size=(1060, 760), margin=3.5Plots.mm)
    out_png = joinpath(@__DIR__, "class_4param_pk.png")
    savefig(fig_all, out_png)
    viz == :live && _flush_live_plot(fig_all, 0.0)

    @printf("\n总耗时 %.1f 秒！终局三合一对比汇总图已自动保存至：%s\n", time() - t0, out_png)
    return (ranking=ranking, hires=hires_res, best_phys=best_phys, figure=out_png)
end

# 单独慢速放大观看某一种算法的逐代寻优与翼型演化（课堂单算法特写演示推荐！）
# 用法示例：watch_single_algo(:pso; budget=50, seed=2026)  （可选 :random, :fd, :aco, :pso, :ga, :bo）
function watch_single_algo(which::Symbol=:pso; budget::Int=DEFAULT_BUDGET, seed::Int=DEFAULT_SEED, frame_pause::Real=0.12)
    table = Dict(
        :random => ("Random", :gray55,     :dot,   cb -> opt_random(budget=budget, seed=seed, on_step=cb)),
        :fd     => ("FD-GD",  :royalblue,  :dash,  cb -> opt_fd_gradient(budget=budget, seed=seed, on_step=cb)),
        :aco    => ("ACO-R",  :darkorange, :solid, cb -> opt_aco_r(budget=budget, seed=seed, on_step=cb)),
        :pso    => ("PSO",    :firebrick,  :solid, cb -> opt_pso(budget=budget, seed=seed, on_step=cb)),
        :ga     => ("GA",     :seagreen,   :solid, cb -> opt_ga(budget=budget, seed=seed, on_step=cb)),
        :bo     => ("GP-BO",  :purple4,    :solid, cb -> opt_gp_bo(budget=budget, seed=seed, on_step=cb)),
    )
    haskey(table, which) || error("未知算法代号 $(which)，请从 :random, :fd, :aco, :pso, :ga, :bo 中选择。")
    code, col, ls_style, runner = table[which]
    empty_done = Dict{String,BudgetTracker}()
    meta = [(code, col, ls_style)]
    cb = tr_now -> begin
        plt_live = make_live_dashboard(meta, empty_done, code, col, ls_style, tr_now, budget, seed, 2.518, 3.931)
        _flush_live_plot(plt_live, frame_pause)
    end
    tr = runner(cb)
    xp = to_phys(tr.best_u)
    @printf("[%s] 实时寻优结束 -> 快速网格最优 Cl/Cd = %.3f | [m=%.3f, p=%.2f, t=%.3f, α=%.2f°]\n",
            code, tr.best_val, xp[1], xp[2], xp[3], xp[4])
    return tr
end

# 【课后拓展挑战】：将目标函数切换为第 2 讲扑翼推力或推进效率最大化！
# flapping_score(x) = run_sim(NACA4(0.0, 0.4, 0.12);
#     motion=FlappingMotion(St=x[1], h0=x[2], θ0_deg=x[3], ϕ_deg=x[4]),
#     Re=1000.0, L=24, viz=:none, verbose=false).Ct

if abspath(PROGRAM_FILE) == @__FILE__
    run_classroom_pk()
end
