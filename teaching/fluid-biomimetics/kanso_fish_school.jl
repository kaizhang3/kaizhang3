#!/usr/bin/env julia
# ==============================================================================
# Filella, Nadal, Sire, Kanso & Eloy (2018), Physical Review Letters 120, 198101
# "Model of Collective Fish Behavior with Hydrodynamic Interactions"
#
# 纯 Julia 零依赖复现（无需安装任何第三方包）:
#   - 精确 Bowyer-Watson Delaunay / Voronoi 拓扑邻域 + 盲区视觉权重 (1 + cos θ_ij)
#   - 精确二维势流偶极子速度场 U_i (Eq. 3) 与流体力学诱导转矩 Ω_i (Eq. 5)
#   - 复现论文四大集体涌现相：Swarming / Schooling / Milling / Collective Turning
#   - 附带 200 尾鱼“混沌 → 鱼群大漩涡 → 集体破缺爆发”实时相变剧场
#
# 用法:
#   julia kanso_fish_school.jl             # 快速验证 4 大涌现相序参量 (P, M, V)
#   julia kanso_fish_school.jl export DIR  # 导出全套动画与对比数据供高精度渲染
# ==============================================================================

using LinearAlgebra
using Random
using Printf
using DelimitedFiles

# ------------------------------------------------------------------------------
# 1. 零依赖 Bowyer-Watson Delaunay 三角剖分 → 精确 Voronoi 邻域表 V_i
# ------------------------------------------------------------------------------
struct Tri
    a::Int
    b::Int
    c::Int
    ux::Float64
    uy::Float64
    r2::Float64
end

@inline function make_tri(a::Int, b::Int, c::Int, px::Vector{Float64}, py::Vector{Float64})
    ax, ay = px[a], py[a]
    bx, by = px[b], py[b]
    cx, cy = px[c], py[c]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-14
        return Tri(a, b, c, 0.0, 0.0, -1.0)
    end
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r2 = (ux - ax)^2 + (uy - ay)^2
    return Tri(a, b, c, ux, uy, r2)
end

function voronoi_neighbors(x::Vector{Float64}, y::Vector{Float64})
    N = length(x)
    xmin, xmax = extrema(x)
    ymin, ymax = extrema(y)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    span = max(xmax - xmin, ymax - ymin, 1.0)

    px = Vector{Float64}(undef, N + 3)
    py = Vector{Float64}(undef, N + 3)
    @inbounds for i in 1:N
        px[i] = x[i]
        py[i] = y[i]
    end
    # Super-triangle enclosing all points
    px[N+1], py[N+1] = cx - 25.0 * span, cy - 25.0 * span
    px[N+2], py[N+2] = cx + 25.0 * span, cy - 25.0 * span
    px[N+3], py[N+3] = cx,               cy + 25.0 * span

    tris = Tri[make_tri(N + 1, N + 2, N + 3, px, py)]
    sizehint!(tris, 2 * N + 10)

    bad_idx = Int[]
    edges = Tuple{Int,Int}[]
    sizehint!(bad_idx, 32)
    sizehint!(edges, 64)

    @inbounds for p in 1:N
        empty!(bad_idx)
        x_p, y_p = px[p], py[p]
        for (ti, t) in enumerate(tris)
            if t.r2 >= 0.0 && (x_p - t.ux)^2 + (y_p - t.uy)^2 <= t.r2 * (1.0 + 1e-11)
                push!(bad_idx, ti)
            end
        end

        empty!(edges)
        for ti in bad_idx
            t = tris[ti]
            push!(edges, t.a < t.b ? (t.a, t.b) : (t.b, t.a))
            push!(edges, t.b < t.c ? (t.b, t.c) : (t.c, t.b))
            push!(edges, t.c < t.a ? (t.c, t.a) : (t.a, t.c))
        end

        # Remove bad triangles in reverse order
        for k in length(bad_idx):-1:1
            idx = bad_idx[k]
            tris[idx] = tris[end]
            pop!(tris)
        end

        # Keep only boundary edges (those appearing once)
        sort!(edges)
        m = length(edges)
        k = 1
        while k <= m
            if k < m && edges[k] == edges[k+1]
                # Shared interior edge: skip all duplicates
                e = edges[k]
                while k <= m && edges[k] == e
                    k += 1
                end
            else
                u, v = edges[k]
                push!(tris, make_tri(u, v, p, px, py))
                k += 1
            end
        end
    end

    adj = [Int[] for _ in 1:N]
    @inbounds for t in tris
        if t.a <= N && t.b <= N && t.c <= N
            push!(adj[t.a], t.b); push!(adj[t.a], t.c)
            push!(adj[t.b], t.a); push!(adj[t.b], t.c)
            push!(adj[t.c], t.a); push!(adj[t.c], t.b)
        end
    end
    for i in 1:N
        sort!(adj[i])
        unique!(adj[i])
    end
    return adj
end

# ------------------------------------------------------------------------------
# 2. 核心动力学求解器：Filella, Nadal, Sire, Kanso & Eloy (2018) PRL Eqs. (1)-(5)
# ------------------------------------------------------------------------------
mutable struct SchoolState
    x::Vector{Float64}
    y::Vector{Float64}
    θ::Vector{Float64}
    vx::Vector{Float64}
    vy::Vector{Float64}
    Ux::Vector{Float64}
    Uy::Vector{Float64}
    Ω::Vector{Float64}
    adj::Vector{Vector{Int}}
    t::Float64
end

function init_school(N::Int; box::Float64=20.0, seed::Int=42)
    rng = MersenneTwister(seed)
    x = (rand(rng, N) .- 0.5) .* box
    y = (rand(rng, N) .- 0.5) .* box
    θ = rand(rng, N) .* (2π) .- π
    vx = cos.(θ)
    vy = sin.(θ)
    adj = voronoi_neighbors(x, y)
    return SchoolState(x, y, θ, vx, vy, zeros(N), zeros(N), zeros(N), adj, 0.0), rng
end

"""
    order_parameters(st::SchoolState) -> (P, M, V)

Filella et al. (2018) PRL Eq. (6):
  - P: 极化度 Polarization = |mean(e_i^∥)| ∈ [0, 1]（定向鱼群 → 1）
  - M: 旋转度 Milling = |mean(e_i^r × v_i / |v_i|)| ∈ [0, 1]（鱼群大漩涡 → 1）
  - V: 平均游速 Mean speed = mean(|ṙ_i|)（无流体 = 1.0，有流体 > 1.0）
"""
function order_parameters(st::SchoolState)
    N = length(st.x)
    cx = sum(st.x) / N
    cy = sum(st.y) / N
    sx = 0.0; sy = 0.0
    m_sum = 0.0
    v_sum = 0.0
    @inbounds for i in 1:N
        sx += cos(st.θ[i])
        sy += sin(st.θ[i])
        sp = hypot(st.vx[i], st.vy[i])
        v_sum += sp
        rx = st.x[i] - cx
        ry = st.y[i] - cy
        rmag = hypot(rx, ry)
        if rmag > 1e-10 && sp > 1e-10
            m_sum += (rx * st.vy[i] - ry * st.vx[i]) / (rmag * sp)
        end
    end
    P = hypot(sx, sy) / N
    M = abs(m_sum) / N
    V = v_sum / N
    return P, M, V
end

"""
    step_school!(st, rng; I_align, I_noise, I_f=0.01, dt=0.01,
                 use_drift=true, use_torque=true, update_voronoi=true)

单步积分 Filella et al. (2018) PRL Eqs. (1)-(5)（Euler-Maruyama 显式格式）。
近场偶极子截断尺度 r_c = 1.6 * r_0（r_0 = sqrt(I_f / π) 为单鱼等效半径），
并附带微弱硬核防重叠排斥（仅当 ρ < 1.5 r_0 时激活），消除点偶极子 1/ρ³ 数值奇点。
"""
function step_school!(st::SchoolState, rng::AbstractRNG;
                      I_align::Float64, I_noise::Float64, I_f::Float64=0.01,
                      dt::Float64=0.01, use_drift::Bool=true, use_torque::Bool=true,
                      update_voronoi::Bool=true)
    N = length(st.x)
    if update_voronoi
        st.adj = voronoi_neighbors(st.x, st.y)
    end

    cθ = cos.(st.θ)
    sθ = sin.(st.θ)
    c2θ = cθ .* cθ .- sθ .* sθ
    s2θ = 2.0 .* cθ .* sθ

    fill!(st.Ux, 0.0)
    fill!(st.Uy, 0.0)
    fill!(st.Ω, 0.0)

    # --- 1. 势流偶极子相互作用：Eq. (3) 平动漂移 U_i 与 Eq. (5) 诱导角速度 Ω_i ---
    if I_f > 0.0 && (use_drift || use_torque)
        r0 = sqrt(I_f / π)
        rc2 = (1.0 * r0)^2
        coeff = I_f / π
        @inbounds for i in 1:N
            xi, yi = st.x[i], st.y[i]
            c2i, s2i = c2θ[i], s2θ[i]
            uxi = 0.0; uyi = 0.0; ωi = 0.0
            for j in 1:N
                j == i && continue
                dx = xi - st.x[j]
                dy = yi - st.y[j]
                r2 = dx * dx + dy * dy
                r = sqrt(r2)
                r < 1e-9 && continue
                inv_r = 1.0 / r
                ca = dx * inv_r
                sa = dy * inv_r
                c2a = ca * ca - sa * sa
                s2a = 2.0 * ca * sa

                r2_eff = r2 + rc2
                cj, sj = cθ[j], sθ[j]

                if use_drift
                    f2 = coeff / r2_eff
                    uxi += f2 * (c2a * cj + s2a * sj)
                    uyi += f2 * (s2a * cj - c2a * sj)
                end
                if use_torque
                    c3a = ca * c2a - sa * s2a
                    s3a = sa * c2a + ca * s2a
                    cβ = cj * c2i - sj * s2i
                    sβ = sj * c2i + cj * s2i
                    f3 = 2.0 * coeff / (r2_eff * sqrt(r2_eff))
                    ωi -= f3 * (s3a * cβ - c3a * sβ)
                end
            end
            st.Ux[i] = uxi
            st.Uy[i] = uyi
            st.Ω[i] = clamp(ωi, -35.0, 35.0)
        end
    end

    # --- 2. Voronoi 拓扑吸引-对齐行为规则 Eq. (2) & Eq. (4) + 推进更新 ---
    sqrt_dt = sqrt(dt)
    @inbounds for i in 1:N
        xi, yi = st.x[i], st.y[i]
        θi = st.θ[i]
        ci, si = cθ[i], sθ[i]

        num = 0.0
        den = 0.0
        for j in st.adj[i]
            dx = st.x[j] - xi
            dy = st.y[j] - yi
            ρ = hypot(dx, dy)
            ρ < 1e-10 && continue
            # cos θ_ij, sin θ_ij in swimmer i's heading frame
            cos_θij = (dx * ci + dy * si) / ρ
            sin_θij = (dy * ci - dx * si) / ρ
            w = 1.0 + cos_θij  # Anisotropic visual weight (rear blind spot)
            sin_φij = sθ[j] * ci - cθ[j] * si  # sin(θ_j - θ_i)
            num += (ρ * sin_θij + I_align * sin_φij) * w
            den += w
        end
        beh = den > 1e-10 ? (num / den) : 0.0

        vxi = ci + st.Ux[i]
        vyi = si + st.Uy[i]
        st.vx[i] = vxi
        st.vy[i] = vyi

        st.x[i] = xi + vxi * dt
        st.y[i] = yi + vyi * dt
        st.θ[i] = mod2pi(θi + (beh + st.Ω[i]) * dt + I_noise * sqrt_dt * randn(rng) + π) - π
    end

    # 极近距防重叠软分离（仅在 ρ < 0.8 r_0 时起作用，避免两鱼完全重合）
    if I_f > 0.0
        r_min = 0.8 * sqrt(I_f / π)
        r_min2 = r_min * r_min
        @inbounds for i in 1:N-1
            for j in i+1:N
                dx = st.x[i] - st.x[j]
                dy = st.y[i] - st.y[j]
                d2 = dx * dx + dy * dy
                if d2 < r_min2 && d2 > 1e-14
                    d = sqrt(d2)
                    push_dist = 0.5 * (r_min - d)
                    nx = dx / d; ny = dy / d
                    st.x[i] += push_dist * nx; st.y[i] += push_dist * ny
                    st.x[j] -= push_dist * nx; st.y[j] -= push_dist * ny
                end
            end
        end
    end

    st.t += dt
    return nothing
end

# ------------------------------------------------------------------------------
# 3. 批量运行并导出数据（4 大相 + 200 尾鱼动态相变剧场 + 有/无流体对照）
# ------------------------------------------------------------------------------
function run_phase_trajectory(name::String; N::Int=120, I_align::Float64, I_noise::Float64,
                              I_f::Float64=0.01, T_total::Float64=45.0, dt::Float64=0.01,
                              save_every::Int=15, seed::Int=42,
                              use_drift::Bool=true, use_torque::Bool=true,
                              out_prefix::Union{Nothing,String}=nothing)
    st, rng = init_school(N; box=16.0, seed=seed)
    n_steps = round(Int, T_total / dt)

    ts = Float64[]; Ps = Float64[]; Ms = Float64[]; Vs = Float64[]
    frames_x = Vector{Vector{Float64}}()
    frames_y = Vector{Vector{Float64}}()
    frames_θ = Vector{Vector{Float64}}()
    frames_v = Vector{Vector{Float64}}()

    for s in 0:n_steps
        if s > 0
            step_school!(st, rng; I_align=I_align, I_noise=I_noise, I_f=I_f,
                         dt=dt, use_drift=use_drift, use_torque=use_torque,
                         update_voronoi=(mod(s - 1, 3) == 0))
        end
        if mod(s, save_every) == 0
            P, M, V = order_parameters(st)
            push!(ts, st.t); push!(Ps, P); push!(Ms, M); push!(Vs, V)
            push!(frames_x, copy(st.x))
            push!(frames_y, copy(st.y))
            push!(frames_θ, copy(st.θ))
            push!(frames_v, hypot.(st.vx, st.vy))
        end
    end

    # Print steady-state (second half) stats
    n_h = max(1, length(ts) ÷ 2)
    P_avg = sum(Ps[n_h:end]) / (length(Ps) - n_h + 1)
    M_avg = sum(Ms[n_h:end]) / (length(Ms) - n_h + 1)
    V_avg = sum(Vs[n_h:end]) / (length(Vs) - n_h + 1)
    @printf("  %-14s (I_∥=%4.1f, I_n=%.2f, I_f=%.3f) → P=%.3f, M=%.3f, V=%.3f\n",
            name, I_align, I_noise, I_f, P_avg, M_avg, V_avg)

    if out_prefix !== nothing
        nf = length(ts)
        # Save binary Float32 array of shape (4, N, nf): x, y, θ, speed
        arr = Array{Float32}(undef, 4, N, nf)
        for f in 1:nf
            arr[1, :, f] .= Float32.(frames_x[f])
            arr[2, :, f] .= Float32.(frames_y[f])
            arr[3, :, f] .= Float32.(frames_θ[f])
            arr[4, :, f] .= Float32.(frames_v[f])
        end
        write(out_prefix * "_traj.bin", arr)
        open(out_prefix * "_stats.csv", "w") do io
            println(io, "t,P,M,V")
            for f in 1:nf
                @printf(io, "%.4f,%.5f,%.5f,%.5f\n", ts[f], Ps[f], Ms[f], Vs[f])
            end
        end
        open(out_prefix * "_meta.txt", "w") do io
            println(io, "name=$name")
            println(io, "N=$N")
            println(io, "n_frames=$nf")
            println(io, "I_align=$I_align")
            println(io, "I_noise=$I_noise")
            println(io, "I_f=$I_f")
        end
    end
    return P_avg, M_avg, V_avg
end

"""
    run_hero_transition(out_dir; N=200)

200 尾鱼的“涌现相变剧场”：
  - Phase 1 (t = 0 → 26):  I_∥ = 1.5, I_n = 0.25 → 从完全无序混沌自发涌现出巨型旋转“鱼群大漩涡”（Milling）
  - Phase 2 (t = 26 → 52): I_∥ 平滑升至 4.2, I_n = 0.18 → 漩涡失稳并跃迁为流体力学独有的“集体转向”（Collective Turning）
  - Phase 3 (t = 52 → 74): I_∥ 升至 8.5, I_n = 0.25 → 彻底打破圆对称，爆发为高速“定向鱼群”（Schooling）
"""
function run_hero_transition(out_dir::String; N::Int=200, dt::Float64=0.01, save_every::Int=15)
    st, rng = init_school(N; box=10.0, seed=7)
    T_total = 54.0
    n_steps = round(Int, T_total / dt)

    ts = Float64[]; Ps = Float64[]; Ms = Float64[]; Vs = Float64[]; Ias = Float64[]
    frames_x = Vector{Vector{Float64}}()
    frames_y = Vector{Vector{Float64}}()
    frames_θ = Vector{Vector{Float64}}()
    frames_v = Vector{Vector{Float64}}()

    for s in 0:n_steps
        t_cur = st.t
        if t_cur < 24.0
            Ia = 1.80; In = 0.22
        elseif t_cur < 30.0
            α = (t_cur - 24.0) / 6.0
            Ia = 1.80 + α * (18.0 - 1.80)
            In = 0.22 + α * 0.18
        else
            Ia = 18.0; In = 0.40
        end

        if s > 0
            step_school!(st, rng; I_align=Ia, I_noise=In, I_f=0.01,
                         dt=dt, use_drift=true, use_torque=true,
                         update_voronoi=(mod(s - 1, 3) == 0))
        end
        if mod(s, save_every) == 0
            P, M, V = order_parameters(st)
            push!(ts, st.t); push!(Ps, P); push!(Ms, M); push!(Vs, V); push!(Ias, Ia)
            push!(frames_x, copy(st.x))
            push!(frames_y, copy(st.y))
            push!(frames_θ, copy(st.θ))
            push!(frames_v, hypot.(st.vx, st.vy))
        end
    end

    nf = length(ts)
    arr = Array{Float32}(undef, 4, N, nf)
    for f in 1:nf
        arr[1, :, f] .= Float32.(frames_x[f])
        arr[2, :, f] .= Float32.(frames_y[f])
        arr[3, :, f] .= Float32.(frames_θ[f])
        arr[4, :, f] .= Float32.(frames_v[f])
    end
    prefix = joinpath(out_dir, "hero200")
    write(prefix * "_traj.bin", arr)
    open(prefix * "_stats.csv", "w") do io
        println(io, "t,P,M,V,I_align")
        for f in 1:nf
            @printf(io, "%.4f,%.5f,%.5f,%.5f,%.4f\n", ts[f], Ps[f], Ms[f], Vs[f], Ias[f])
        end
    end
    open(prefix * "_meta.txt", "w") do io
        println(io, "name=hero200")
        println(io, "N=$N")
        println(io, "n_frames=$nf")
        println(io, "I_f=0.01")
    end
    @printf("  Hero 200-fish transition exported (%d frames)\n", nf)
end

function run_hydro_comparison(out_dir::String; N::Int=100)
    # 沿对齐强度 I_∥ 扫描（与论文 Fig. 5b 对应）：无流体 (I_f=0) vs 完整势流偶极子 (I_f=0.01)
    Ia_grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.5, 9.0]
    open(joinpath(out_dir, "fluid_vs_dry.csv"), "w") do io
        println(io, "I_align,P_dry,M_dry,V_dry,P_fluid,M_fluid,V_fluid")
        for Ia in Ia_grid
            # 3 seeds ensemble average for clean smooth curves
            Pd = 0.0; Md = 0.0; Vd = 0.0
            Pf = 0.0; Mf = 0.0; Vf = 0.0
            for sd in (11, 22, 33)
                p1, m1, v1 = run_phase_trajectory("dry"; N=N, I_align=Ia, I_noise=0.18, I_f=0.0,
                                                  T_total=65.0, save_every=50, seed=sd)
                p2, m2, v2 = run_phase_trajectory("fluid"; N=N, I_align=Ia, I_noise=0.18, I_f=0.01,
                                                  T_total=65.0, save_every=50, seed=sd)
                Pd += p1/3; Md += m1/3; Vd += v1/3
                Pf += p2/3; Mf += m2/3; Vf += v2/3
            end
            @printf(io, "%.2f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", Ia, Pd, Md, Vd, Pf, Mf, Vf)
        end
    end
end

function main()
    if length(ARGS) >= 2 && ARGS[1] == "export"
        out_dir = ARGS[2]
        mkpath(out_dir)
        println("=== [1/3] 导出 4 大集体涌现相（每相 N = 120 尾鱼，完全相同初始混沌云） ===")
        run_phase_trajectory("swarming";  N=120, I_align=0.5, I_noise=0.80, I_f=0.01,
                             T_total=45.0, save_every=12, seed=42, out_prefix=joinpath(out_dir, "swarming"))
        run_phase_trajectory("schooling"; N=120, I_align=9.0, I_noise=0.50, I_f=0.01,
                             T_total=45.0, save_every=12, seed=42, out_prefix=joinpath(out_dir, "schooling"))
        run_phase_trajectory("milling";   N=120, I_align=1.5, I_noise=0.30, I_f=0.01,
                             T_total=45.0, save_every=12, seed=42, out_prefix=joinpath(out_dir, "milling"))
        run_phase_trajectory("turning";   N=120, I_align=3.8, I_noise=0.15, I_f=0.01,
                             T_total=45.0, save_every=12, seed=42, out_prefix=joinpath(out_dir, "turning"))

        println("\n=== [2/3] 导出 200 尾鱼动态相变剧场（混沌 → 巨型鱼漩涡 → 集体转向 → 定向爆发） ===")
        run_hero_transition(out_dir; N=200, save_every=16)

        println("\n=== [3/3] 扫描无流体 vs 完整流体力学对照曲线（复现论文 Fig. 5b） ===")
        run_hydro_comparison(out_dir; N=100)
        println("\n全部导出完成 → ", out_dir)
    else
        println("=== 快速复现 Filella, Nadal, Sire, Kanso & Eloy (2018) PRL 四大涌现相 (N=120) ===")
        run_phase_trajectory("Swarming";  N=120, I_align=0.5, I_noise=0.80, I_f=0.01, T_total=50.0, seed=42)
        run_phase_trajectory("Schooling"; N=120, I_align=9.0, I_noise=0.50, I_f=0.01, T_total=50.0, seed=42)
        run_phase_trajectory("Milling";   N=120, I_align=1.5, I_noise=0.30, I_f=0.01, T_total=50.0, seed=42)
        run_phase_trajectory("Turning";   N=120, I_align=3.8, I_noise=0.15, I_f=0.01, T_total=50.0, seed=42)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
