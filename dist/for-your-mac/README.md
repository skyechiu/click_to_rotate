# Mac 端 · 主项目

**这个 bundle 是核对清单，不是新文件。** 你的 Mac 上现有的 `/Users/test/Desktop/click_to_rotate/` 整个目录就是 Mac 端，**不需要从这里拷贝任何东西**。下面列出 Mac 上应该有什么、怎么启动、出问题怎么排查。

---

## Mac 端文件清单（核对用）

```
/Users/test/Desktop/click_to_rotate/
├── server.py                              ← 主 FastAPI 服务（http://localhost:8000）
├── requirements.txt                       ← Python 依赖（已装过）
├── README.md
├── critical_reflective_paper_draft.md     ← 论文草稿（17,708 词）
├── critical_reflective_paper_draft.docx
├── critical_reflective_paper_draft.pdf
├── 演讲稿_v2.md                           ← 演讲稿
├── 演讲稿_中英双语.docx
├── 项目报告_v1.md
├── click_to_rotate_progress.pptx
├── click_to_rotate_progress_v2.pptx
│
├── pipeline/                              ← 8 个 ML 模块
│   ├── caption.py                        BLIP-Large
│   ├── depth_adapter.py                  Depth Anything V2
│   ├── stylize.py                        SD-1.5 + ControlNet (含 compel + caption sanitiser)
│   ├── classify.py                       CLIP ViT-B/32 (routing table)
│   ├── matte_refine.py                   Soft alpha matting
│   ├── object_isolate.py                 Crop + AI SR (含 diffusion-SR with manual_label prompt)
│   ├── triposr_lift.py                   TripoSR 本地 fallback
│   ├── instantmesh_remote_lift.py        InstantMesh 远程 client
│   ├── upscale.py                        SD x4 latent + Lanczos
│   ├── erase.py / replace.py             LaMa + SD inpaint
│   └── ... (其他工具)
│
├── presets/
│   └── styles.json                       53 个风格（cinematic 删了 3 个 v4.17）
│
├── static/
│   ├── index.html                        前端 HTML
│   ├── app.js                            ~2400 行 JS（v6 popover + 笔刷 + 预览缩略图）
│   ├── style.css                         ~3500 行 CSS（v6 Mono+Orange + 强制深色）
│   ├── viewer.js                         Three.js 3D 查看器（含 setMeshScale）
│   ├── paper-figures/                    论文图片目录（README.md 在里面）
│   └── hero/                             示例场景图片
│
├── remote/                                ← 这个 bundle 的源版本（不用拷过去）
│   ├── instantmesh_server.py             已经拷到 dist/for-school-gpu-box/
│   └── README.md
│
├── examples/                              测试图片
├── experiments/                           实验脚本（可选）
└── cache/                                 模型权重缓存（巨大，不要拷）
```

---

## Mac 端启动（每次开机一次）

```bash
# 终端 1：开 SSH tunnel 到学校 GPU（如果今天要跑 Best Quality InstantMesh）
ssh -L 8001:localhost:8001 你的学校账号@学校机器名
# 这个窗口保持开着别关

# 终端 2：启动主服务
cd /Users/test/Desktop/click_to_rotate
export ANTHROPIC_API_KEY='<your-anthropic-api-key>'  # 见 1Password / 本地笔记，不要提交到 git
python server.py

# 浏览器开 http://localhost:8000
```

如果不需要 InstantMesh（只用 TripoSR / 其他模式），跳过 SSH tunnel 那一步即可。

---

## 重启 server 的常用情形

server 不会自动 reload Python 代码改动，下面这些情况必须 kill + 重启：

| 改了什么 | 需要重启 server 吗？ |
|---|---|
| `static/*.{html,js,css}` | 不用，浏览器硬刷新（⌘+Shift+R）即可 |
| `pipeline/*.py` | **要重启** |
| `server.py` | **要重启** |
| `presets/styles.json` | **要重启**（`@lru_cache`） |
| 装了新的 pip 包 | **要重启** |

重启命令：
```bash
pkill -f "python server.py"
cd /Users/test/Desktop/click_to_rotate
export ANTHROPIC_API_KEY='sk-ant-api03-...'
python server.py
```

---

## Mac 端关键依赖（已装）

如果换台 Mac 或重置环境要重新装：

```bash
# 用 conda base env 或 venv 都行
pip install -r requirements.txt

# 额外的（之前装的）：
pip install compel              # 长 prompt + (())加权
pip install rembg               # 背景移除
pip install scikit-image        # marching cubes
pip install httpx               # InstantMesh remote client
```

---

## Bundle 之间的对应关系

```
Mac 端 server.py      <--HTTP-->     学校 instantmesh_server.py
   ↓ 调用                                ↑ FastAPI 监听 :8001
pipeline/instantmesh_remote_lift.py  --> ssh -L 8001 tunnel
   ↓ POST /lift
   等回 splat + mesh
```

学校端的 `instantmesh_server.py` 文件**就是**从 `/Users/test/Desktop/click_to_rotate/remote/instantmesh_server.py` 拷过去的，两边是同一份代码（除非你后续在哪边改了再 sync）。

---

## 论文 / 演讲稿在哪

| 文件 | 内容 |
|---|---|
| `critical_reflective_paper_draft.md` | 论文 markdown 源（74 个 ### 章节，17,708 词） |
| `critical_reflective_paper_draft.docx` | pandoc 自动生成的 docx |
| `critical_reflective_paper_draft.pdf` | 早期 pdf 版本 |
| `演讲稿_v2.md` | 演讲稿（中文） |
| `演讲稿_中英双语.docx` | 演讲稿（双语版） |
| `项目报告_v1.md` | 项目报告 |
| `click_to_rotate_progress_v2.pptx` | PPT |

要重新生成 docx：
```bash
cd /Users/test/Desktop/click_to_rotate
pandoc critical_reflective_paper_draft.md -o critical_reflective_paper_draft.docx --standalone
```
