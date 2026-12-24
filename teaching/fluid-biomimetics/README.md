# 《流体与仿生》前三讲教学与代码复用路线图

三讲共用同一个底层求解模块 [FoilLab.jl](./FoilLab.jl)，所有脚本与 `FoilLab.jl` 位于同一目录下，直接运行即可。

| 讲次 | 主题 | 学生脚本 | 复用了什么 | 课堂核心任务 |
| :--- | :--- | :--- | :--- | :--- |
| 第 1 讲 | 机翼升力原理 | [airfoil_lab.jl](./airfoil_lab.jl) | `NACA4` / `CustomFoil` + `StaticMotion(15.0)` | 固定 `Re=1000, α=15°`，手动调 `(m, p, t)` 或自定义轮廓，理解弯度/厚度/层流分离，找高 `Cl/Cd` |
| 第 2 讲 | 扑翼推力机制 | [flapping_lab.jl](./flapping_lab.jl) | 同一套 `NACA4` 与 `run_sim`，切换 `FlappingMotion` | 通过 `try_flapping(St=...)` 与 `sweep_st([0.10, 0.25, 0.40, 0.55])` 对比不同 `St` 下的卡门/反卡门涡街、时均射流与效率 `η` |
| 第 2 讲拓展 | 仿生鱼游推进 | [fish_lab.jl](./fish_lab.jl) | 同一套 `NACA4` 与 `run_sim`，切换 `SwimmingMotion` | 通过 `try_fish(f=...)` 与 `sweep_fish([0.5, 1.0, 1.5, 2.0])` 改变摆尾频率，观察从阻力尾流到推力射流的转变 |
| 第 3 讲 | 优化算法实战（4 参数多算法擂台） | [student_airfoil_opt.jl](./student_airfoil_opt.jl) | 同一套 `evaluate_airfoil(x)` 黑盒接口 | 在 `[m, p, t, α]` 四维空间、统一 `L=32` 标准网格与 100 次 CFD 预算下实时动态展示 `Random / FD-GD / ACO-R / PSO / GA / GP-BO（贝叶斯代理）` 收敛曲线攀升与翼型变形 |
| 第 3 讲基础 | 三参数单纯形入门 | [optimize_lab.jl](./optimize_lab.jl) | 同一套 `evaluate_airfoil(x)` 黑盒打分接口 | 固定 `α=15°`，用随机搜索 / Nelder-Mead 在 `L=24` 下自动搜索最优翼型并与第 1 讲人工成绩 PK |

## 流场可视化模式（所有讲次通用）
`run_sim` / `try_foil` / `try_flapping` / `try_fish` 均支持 `viz` 参数：
- `viz = :live`（默认）：边计算边实时刷新涡量场与翼型轮廓，算完自动保存 `*_summary.png`（流场 + 升阻力/推力曲线）。
- `viz = :gif`：离线录制动图 `*.gif` 并保存汇总图，适合实时刷新偏慢或放进 PPT 播放。
- `viz = :snapshots`：只在 4 个关键时刻抓帧拼成 `2×2` 演进静图 `*_snapshots.png`（速度最快，适合写报告）。
- `viz = :none`：关闭绘图全速计算（第 3 讲优化搜索阶段默认）。

## 文件分发建议
- **第 1 讲前**：发 [setup_checklist.md](./setup_checklist.md)、[FoilLab.jl](./FoilLab.jl)、[airfoil_lab.jl](./airfoil_lab.jl)。
- **第 2 讲**：只需增发 [flapping_lab.jl](./flapping_lab.jl) 与 [fish_lab.jl](./fish_lab.jl)（与 `FoilLab.jl` 放同一文件夹即可）。
- **第 3 讲**：增发 [student_airfoil_opt.jl](./student_airfoil_opt.jl)（课堂 4 参数仿生与代理优化一键擂台）与 [optimize_lab.jl](./optimize_lab.jl)。
