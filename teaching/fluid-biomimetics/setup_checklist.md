# 《流体与仿生》课前环境配置清单（WaterLily.jl）

> **请务必在第一次课前完成并跑通“第 5 步验收测试”**（预计耗时 10–15 分钟）。  
> Julia 首次安装包和预编译需要几分钟，请勿留到课堂上现场安装。

---

## 1. 安装 Julia（推荐 1.10 及以上版本）

### Windows
- **方式 A（推荐，命令行交互安装）**：打开 PowerShell，运行（弹出安装向导时**勾选 “Add Julia to PATH”**）：
  ```powershell
  winget install --id Julialang.Julia -e --source winget --interactive
  ```
- **方式 B（官网安装器）**：前往 [julialang.org/downloads](https://julialang.org/downloads/) 下载 Windows 64-bit 安装包，安装时**勾选 “Add Julia to PATH”**。

### macOS
- 官网下载对应芯片（Apple Silicon / Intel）的安装包，或终端运行：
  ```bash
  brew install --cask julia
  ```

### 验证安装
**重新打开**一个终端 / PowerShell，输入：
```bash
julia --version
```
能打印出版本号（如 `julia version 1.11.x`）即安装成功。

---

## 2. 准备纯英文工作目录

新建一个**不含中文、不含空格**的文件夹存放课程代码（避免部分绘图后端在 Windows 中文路径下报错），例如：
- Windows：`D:\fluid_lab\`
- macOS：`~/fluid_lab/`

把老师下发的共享核心文件 `FoilLab.jl` 和各讲脚本（如 `airfoil_lab.jl`）都放入该目录。

---

## 3. 配置国内镜像（强制 IPv4）并安装依赖包

打开终端 / PowerShell，输入 `julia` 进入交互环境（看到 `julia>` 提示符），**整段复制粘贴运行**（前两行强制通过 IPv4 下载，避免校园网 IPv6 环境下下载失败）：

```julia
# 1. 强制通过 IPv4 下载，并设置南大镜像源（备用：清华 mirrors.tuna.tsinghua.edu.cn/julia 或中科大 mirrors.ustc.edu.cn/julia）
using Downloads, Pkg
Downloads.EASY_HOOK[] = (easy, info) -> Downloads.Curl.setopt(easy, Downloads.Curl.CURLOPT_IPRESOLVE, 1)
ENV["JULIA_PKG_SERVER"] = "https://mirror.nju.edu.cn/julia"

# 2. 安装课程必需包（首次下载与预编译约需 2–5 分钟，请耐心等待）
Pkg.add(["WaterLily", "StaticArrays", "Plots"])
```

---

## 4. 推荐编辑器与多线程设置

- **推荐：VS Code + Julia 插件**
  1. 在 VS Code 扩展商店搜索安装官方 **Julia** 插件。
  2. 打开设置搜索 `julia.NumThreads`，改为 `auto`（开启多核加速）。
  3. 课上在同一个 Julia REPL 里反复修改参数、运行函数，**无需重启 Julia**，可避开重复编译耗时。
- **备选：直接用终端启动**
  每次启动时加上 `-t auto` 开启多线程：
  ```bash
  julia -t auto
  ```

---

## 5. 课前验收测试（必做）

在终端运行 `julia -t auto` 进入 `julia>` 后，整段复制粘贴运行以下测试代码：

```julia
using WaterLily, StaticArrays

println("Julia: ", VERSION, " | 线程数: ", Threads.nthreads())
body = AutoBody((x, t) -> √sum(abs2, x .- SA[32f0, 32f0]) - 8f0)
sim = Simulation((96, 64), (1.0, 0.0), 16; ν=16/1000, body=body)
sim_step!(sim, 1.0; remeasure=false)
println("验收成功！total_force = ", WaterLily.total_force(sim))
```

### 验收通过标准
- 正常打印 `Julia` 版本号、`线程数`（通常 > 1）以及 `验收成功！total_force = ...`（无红色报错）。
- 如果已下载 `FoilLab.jl` 和 `airfoil_lab.jl`，可继续输入 `include("airfoil_lab.jl"); try_foil()`，确认能输出 `Cl`、`Cd` 和 `Cl/Cd`。

---

## 常见问题速查

| 现象 | 解决办法 |
| :--- | :--- |
| Windows 提示 `julia 不是内部或外部命令` | 安装完后**关闭并重开** PowerShell；若仍无效，重新运行安装器并勾选 `Add Julia to PATH`。 |
| `Pkg.add` 卡住 / 下载超时 | 确认已运行强制 IPv4 钩子与南大镜像源（也可改用清华/中科大源）；如开了 VPN/系统代理，尝试关闭后再试。 |
| 第一次运行停在那里 1–3 分钟没输出 | **正常现象**（Julia 首次编译），不要关窗口；同一会话第二次运行只需几秒。 |
| `Plots` 画图报错（尤其 Windows 中文用户名） | 把脚本移到纯英文路径（如 `D:\fluid_lab\`）；课上作业核心只需数值输出，画图异常不影响交作业。 |
| 电脑实在装不上 | 提前联系老师/助教，课上可与同学组队共用环境。 |
