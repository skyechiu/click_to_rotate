# Hand-off message for fresh Claude conversation on school Linux box

**复制下方整个 ⬇️ 到学校电脑 Claude 新对话第一条消息发出去**，新 Claude 即可无缝接手。

---

⬇️ **从这里开始复制** ⬇️

---

# 接管会话：click_to_rotate 项目，学校 Linux GPU 端 setup

我现在在学校的 Linux GPU 电脑前。这是 NCCA Bournemouth MSc Generative AI for Media 的最终项目 (deadline 15/05/2026)，叫 **click_to_rotate** —— 单图室内场景编辑器（depth + stylize + click-to-3D）。

之前在 Mac 上跟另一个 Claude 实例做了大量改动，现在需要在这台学校 Linux GPU 电脑上完成 InstantMesh 远程服务部署。请承担接管，我会一边跑命令一边截图给你。

## 项目架构

```
[ 我的 Mac M2 ]                            ssh -L 8001:localhost:8001
   主入口 server.py (port 8000)            ────────────────────────►   [ 学校 Linux GPU ] ← 我现在这台
   • 浏览器 / SAM / Stylize / Depth / TripoSR fallback                    instantmesh_server.py (port 8001)
   • 一旦用户选 "Best Quality" → HTTP POST 给学校机器                     • 唯一职责：FastAPI 监听 8001，
                                                                            收 RGBA → 跑 InstantMesh → 返 mesh
```

## GitHub repo

- URL: https://github.com/skyechiu/click_to_rotate（**Private**）
- 学校机器需要 PAT 才能 clone（GitHub username `skyechiu` + Personal Access Token，不是登录密码）
- PAT 在 https://github.com/settings/tokens 建：Generate new token (classic) → 勾 `repo` scope → 复制 `ghp_xxx`

## 学校 Linux 这台机器要做的事

1. **clone repo**：`git clone https://github.com/skyechiu/click_to_rotate.git`
2. **进 school bundle**：`cd click_to_rotate/dist/for-school-gpu-box`
3. **跟着里面 README.md 走 30 分钟 setup**（conda env + InstantMesh weights 5GB + 启动 FastAPI）
4. **启动后保持终端开着**（推荐 tmux 后台跑）
5. **回 Mac 那边开 SSH tunnel + 启动主服务**

## 预期遇到的坑（请按这个顺序排查）

1. **CUDA 版本对不上**：先 `nvidia-smi` 看 driver 报的 CUDA Version，然后装匹配的 PyTorch
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   # cu118 / cu121 / cu124 选一个匹配 driver 的
   ```

2. **nvdiffrast 装不上**：通常是 nvcc 找不到。`nvcc --version` 检查，缺的话需要 IT 装 cuda-toolkit

3. **权重下载超时**：第一次 `--warmup` 会从 HuggingFace 拉 5 GB。学校网慢的话可能要 10-20 分钟。挂着等。

4. **Mac 那边 SSH tunnel 连不上**：检查这台机器 listen 在 0.0.0.0:8001 还是 127.0.0.1:8001，必要时换端口 (`IMESH_PORT=9001`) 或检查防火墙

5. **OOM**：显存不够时加 `--low-vram` 标志

## 已完成的 Mac 端工作（不用碰，仅作上下文）

整个 Mac 端这次会话做了大量 v6 升级，你不需要重做：

**论文** (critical_reflective_paper_draft.md, 17,708 词, 74 个 ### 章节)：
- §5.32 Compel 长 prompt + 真实 (()) 加权（之前 diffusers 默认忽略）
- §5.33 Caption sanitiser（regex 剥离 caption 中材质/颜色/光照词）
- §5.34 Named-IP recall threshold + v4.17 删除 3 个 cinematic 风格
- §5.35 Pre-lift AI super-resolution（小 mask 自动 ×4）
- §5.36 为什么 "上传 4K 全图" 是糟糕设计（4 个原因）
- §5.37 Mask overlay 颜色 bug（蓝色物体看不见 → 改橙色）
- §5.38 Replace 面板 UX 重构（隐式触发 → 显式 Generate 按钮）
- §5.39 多层手动 override 架构
- §5.40 Stack pill 论文 popover
- §5.41 Heat-ramp 视觉语言
- §5.42 笔刷 mask 编辑（Shift/Cmd + drag paint）
- §5.43 Pre-lift preview thumbnail（客户端合成 mask+RGB）
- §5.44 TripoSR 软物体空心壳失败模式
- §5.45 Diffusion-based SR with semantic prompt
- §5.46 Self-documenting headline statistics
- §5.47 Multi-layer manual override stack
- §5.48 Silent fallback as UX failure

**前端** (static/app.js + style.css + index.html v6 主题)：
- v6 mono+orange 主题（之前是粉+紫+青三色彩虹，被诟病"土"）
- 强制深色模式（之前 light mode 下 layout 崩坏）
- Hero 区 typewriter + counter + 3D tilt cards + 渐变标题
- Stack pill paper popover（点击弹论文+GitHub 链接）
- Hero stat info popover（53 STYLES 等可点开看 breakdown）
- Wizard stepper 6 步 yellow→red heat ramp
- 笔刷 mask 编辑（Shift+drag add / Cmd+drag erase）+ cursor 可视化
- Pre-lift preview thumbnail（200×200 显示 TripoSR 实际输入）
- Manual stretch slider X/Y/Z 0.5×–2×（透视压缩手动修正）
- Silent-fallback warning banner（Best Quality → TripoSR fallback 时琥珀色提示）
- Replace 面板 3 步骤显式流程 + Generate 按钮

**后端** (server.py + pipeline/)：
- compel 长 prompt 集成（解决 77 token 截断）
- caption sanitiser（防 caption 材质词污染 stylize）
- manual_label 字段（"台灯灯罩" 这种用户自定义物体名）
- pipeline/object_isolate.py 加 AI SR pre-pass（小 mask 自动 ×4 SR）
- diffusion-based SR with semantic prompt
- styles.json v4.17（删了 blade_runner / space_station / steampunk_workshop）

**dist/** 是这次会话新加的分发目录：
- `dist/README.md` —— 整体架构说明
- `dist/for-school-gpu-box/` —— 学校机器要的 4 个文件
- `dist/for-your-mac/README.md` —— Mac 端核对清单
- `dist/HANDOFF_TO_SCHOOL_CLAUDE.md` —— 你正在读的这份

## 我的 GitHub

skyechiu

## 回复约定

请用中文，技术内容可以中英混合。代码命令优先，少说废话。如果我截图发你，按截图里的具体内容指导我下一步。

我现在已经在学校 Linux 机器前了，准备开始 clone。请给我第一条命令。

---

⬆️ **复制到此为止** ⬆️
