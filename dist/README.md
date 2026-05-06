# click_to_rotate · 部署分发

明天分两台机器跑这个项目。这个目录告诉你**哪些文件去哪台机器**。

## 整体架构

```
┌─────────────────────────────┐         SSH tunnel              ┌──────────────────────────────┐
│  你的 Mac (M2)               │  ssh -L 8001:localhost:8001    │  学校 GPU 电脑 (Windows/Linux)│
│  ─────────────              │  ─────────────────────────────► │  ────────────────────────    │
│  • Frontend (浏览器)         │                                 │  • InstantMesh 推理服务       │
│  • SD-1.5 stylize           │                                 │    (跑在 CUDA GPU 上)         │
│  • Depth Anything V2        │                                 │                              │
│  • SAM 2                    │                                 │  唯一职责：监听 8001 端口     │
│  • TripoSR (本地 fallback)   │                                 │  接收一张 RGBA 图，返回 mesh  │
│  • LaMa erase + SD inpaint  │                                 │                              │
└─────────────────────────────┘                                 └──────────────────────────────┘
   主入口：python server.py                                       入口：python instantmesh_server.py
```

**Mac 跑大部分流水线**，**学校 GPU 只跑 InstantMesh**（因为 nvdiffrast / texture_baker / kaolin 这些扩展是 CUDA-only，Mac MPS 跑不动）。

如果学校 GPU 没启动，Mac 会**自动 fallback 到本地 TripoSR**——所以你随时可以单 Mac 跑，只是 3D-lift 质量会差一档（cushioned 物体出空壳）。详细原因见论文 §5.44 / §5.48。

---

## 两个 bundle

### 📁 `for-your-mac/` → 留在 Mac 上

实际上 **你的 Mac 上现有的整个 `click_to_rotate/` 项目就是 Mac 端**。`for-your-mac/README.md` 列出了应该在 Mac 上的文件清单 + 启动命令，主要是给你做核对用的（确认你 Mac 上文件齐全）。

你**不需要从这个 bundle 复制任何文件**——Mac 上现有的项目就是它。

### 📁 `for-school-gpu-box/` → 拷到学校 GPU 电脑

这个 bundle **拷贝整个文件夹**到学校电脑（U 盘 / scp / git push pull 都行）。包含：

- `instantmesh_server.py` —— FastAPI 服务，监听 8001 端口
- `requirements-remote.txt` —— 学校机器装的最小 Python 依赖
- `start-linux.sh` —— Linux/Mac 启动脚本（一键启）
- `start-windows.bat` —— Windows CMD 启动脚本
- `start-windows.ps1` —— Windows PowerShell 启动脚本
- `README.md` —— 学校端完整 setup 说明（首次安装 + 每天启动）

---

## 明天的操作流程（最简版本）

### Step 1 — 学校 GPU 电脑上（一次性 setup，~30 分钟）

```bash
# 装好 conda 环境 + InstantMesh weights
conda create -n imesh python=3.11 -y
conda activate imesh

cd path/to/for-school-gpu-box/
pip install -r requirements-remote.txt

# 顺便 clone InstantMesh 的官方仓库装它的依赖
git clone https://github.com/TencentARC/InstantMesh.git
cd InstantMesh
pip install -r requirements.txt
cd ..

# 第一次启动 + warmup（下载 ~5GB 权重，挂着等）
python instantmesh_server.py --port 8001 --warmup
```

或者直接：
- Linux/Mac：`bash start-linux.sh`
- Windows：双击 `start-windows.bat` 或在 PowerShell 跑 `./start-windows.ps1`

### Step 2 — Mac 上（每次开机用一次）

```bash
# 终端 1：开 SSH tunnel（保持窗口开着）
ssh -L 8001:localhost:8001 你的学校账号@学校机器

# 终端 2：启动主服务
cd /Users/test/Desktop/click_to_rotate
export ANTHROPIC_API_KEY='<your-anthropic-api-key>'  # 见 1Password / 本地笔记，不要提交到 git
python server.py

# 浏览器开 http://localhost:8000
```

---

## 验证 InstantMesh 真的连上了

跑一次 lift。Mac 端 server log 应该出现：
```
INFO: Lifted via remote InstantMesh: 50000 points, mesh=...
```
如果出现：
```
WARNING: Remote InstantMesh failed (...); falling back to local TripoSR.
```
说明 SSH tunnel 没起作用——回 Step 2 检查。

浏览器里也会显示**琥珀色警告 banner**："⚠ Best Quality fell back to triposr."——这是论文 §5.48 设计的提示，专门防止 silent fallback。

---

## 远程 InstantMesh 也救不回沙发的话

那就是论文 §5.44 留的实证空位。你跑完看截图，要是 InstantMesh 出来仍然是空壳，跟我说一声，我把"两个 backend 都失败"作为 honest engineering 的证据写进论文最后定稿。
