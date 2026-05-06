# 学校 GPU 电脑端 · InstantMesh 远程服务（Linux）

这台电脑只跑一件事：**InstantMesh 推理服务**。监听 8001 端口，接收 RGBA 图，返回 3D mesh。

---

## 一次性 setup（~30 分钟，第一次装好就不用再装）

### 0. 系统要求

- **GPU**：NVIDIA + CUDA ≥ 11.8（建议 ≥ 16 GB 显存；少于这个也能跑，但容易 OOM）
- **OS**：Linux
- **Python**：3.11（不要用 3.13，太新）
- **磁盘**：~10 GB（InstantMesh 权重本身 ~5 GB + 依赖）

### 1. 装 Miniconda + 创建环境

```bash
# 如果机器上没装 Miniconda 先装：
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc

# 创建环境
conda create -n imesh python=3.11 -y
conda activate imesh
```

### 2. 装依赖

```bash
# 把这个 bundle 文件夹拷到学校机器（用 scp / 优盘 / git 都行）
# 假设拷到 ~/click-to-rotate-remote/

cd ~/click-to-rotate-remote/

# 装本服务的最小依赖
pip install -r requirements-remote.txt

# 装 PyTorch CUDA 版本（按你的 CUDA 版本选 cu118 / cu121 / cu124）
# 先 nvidia-smi 看一下 driver 报的 CUDA Version，匹配安装：
nvidia-smi | head -3
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 克隆 InstantMesh 官方仓库 + 装它的依赖（CUDA 扩展会在这一步编译）
git clone https://github.com/TencentARC/InstantMesh.git
cd InstantMesh
pip install -r requirements.txt

# nvdiffrast（Mac 上跑不动的元凶之一，Linux + CUDA 上能装）
pip install nvdiffrast

cd ..   # 回到 click-to-rotate-remote/
```

### 3. 第一次启动 + warmup（下载 5 GB 权重）

```bash
chmod +x start-linux.sh
./start-linux.sh
```

或者手动：
```bash
conda activate imesh
python instantmesh_server.py --port 8001 --warmup
```

第一次会从 HuggingFace 下载 InstantMesh 权重（~5 GB），挂着等。终端最后一行打印：
```
INFO:     Uvicorn running on http://0.0.0.0:8001
```
就是 ready。

---

## 每天启动

### 推荐：用 tmux 让它在后台跑

```bash
# 进入持久会话
tmux new -s imesh

# 启动服务
cd ~/click-to-rotate-remote
./start-linux.sh

# 让 tmux 在后台运行：按 Ctrl+B 然后按 D，脱离会话
# 之后从 Mac SSH 进来重连：
tmux attach -t imesh
```

这样你 SSH 断了 / 关了笔记本盖子，服务还在跑。

### 不用 tmux

```bash
conda activate imesh
cd ~/click-to-rotate-remote
./start-linux.sh
```
**保持终端打开**——关了服务就停了。

---

## 验证服务跑通

学校机器本地（这台机器自己）：
```bash
curl http://localhost:8001/health
# 期望：{"status":"ok","service":"instantmesh-remote","model_loaded":true}
```

Mac 端从 SSH tunnel 访问：
```bash
# 在 Mac 上一个新终端开 tunnel：
ssh -L 8001:localhost:8001 你的学校账号@这台机器

# 然后在 Mac 另一个终端：
curl http://localhost:8001/health
# 同样应该返回 {"status":"ok",...}
```

---

## 可选：加 API 密钥（防其他人扫描到端口）

学校机器：
```bash
export INSTANTMESH_REMOTE_KEY="任意一段随机字符串"
./start-linux.sh
```

Mac 端必须设同一个值：
```bash
export INSTANTMESH_REMOTE_KEY="同一段随机字符串"
python server.py
```

不设也行——SSH tunnel 已经把端口绑死在 localhost，外网访问不到。

---

## 故障排查

### 启动时报 `CUDA out of memory`
显存不够。试：
```bash
python instantmesh_server.py --port 8001 --warmup --low-vram
```
或重启机器清显存：`nvidia-smi` 看一下别的进程在不在用 GPU。

### `nvdiffrast` 装不上
通常是 CUDA toolchain 没配好。检查：
```bash
nvcc --version       # 应该跟 PyTorch 装的 cu*** 版本一致
nvidia-smi           # 看 driver 和 GPU 状态
```
如果 `nvcc` 命令找不到，说明 CUDA toolkit 没装完整，找 IT 装一下 `cuda-toolkit-12-1` 或类似包。

### 启动后 Mac 还是连不上
确认服务在 0.0.0.0:8001 上 listen：
```bash
ss -tlnp | grep 8001
# 应该看到 python 进程在 listen 0.0.0.0:8001 或 *:8001
```
如果只在 127.0.0.1:8001，可能是 instantmesh_server.py 默认 bind localhost。SSH tunnel 默认转发到学校机器的 localhost，所以这没问题——但如果是别的进程占了 8001，本服务会启动失败。换端口：
```bash
./start-linux.sh    # 默认 8001
IMESH_PORT=9001 ./start-linux.sh
# Mac 端 tunnel 也要换：ssh -L 9001:localhost:9001 ...
# Mac 端 server.py 也要 export INSTANTMESH_REMOTE_URL=http://localhost:9001
```

### 第一次 lift 超时
第一次 inference 模型从磁盘 load 进 GPU 显存，可能 ~30 秒。Mac 端默认超时 300 秒，应该够。如果还是超时：
```bash
# Mac 端：
export INSTANTMESH_REMOTE_TIMEOUT=900
python server.py
```

### 出来的 mesh 还是空壳
跟 TripoSR 一个症状的话，可能输入 mask 太烂或物体本身太软（cushion / blanket / sofa），见论文 §5.44。这种情况是架构性极限，换 backend 也救不回来。

---

## 这台机器 fail 时怎么办

如果学校机器突然连不上（你忘了启动、网络断、GPU 故障），Mac 端会**自动 fallback 到本地 TripoSR**——浏览器里会出现琥珀色警告 banner 提醒你 fallback 发生了（论文 §5.48）。

所以你随时可以单独用 Mac 跑，不会卡死，只是 3D-lift 质量降一档。
