# Remote InstantMesh deployment

Mac M2 can't run InstantMesh locally (nvdiffrast / texture_baker /
kaolin / etc. are CUDA-only).  This sub-folder hosts a minimal
FastAPI service that wraps `pipeline.instantmesh_lift` so a Linux
GPU box (e.g. your school computer) can do the heavy lifting while
your Mac runs everything else.

## Architecture

```
[ Mac ]                          ssh -L 8001:localhost:8001 user@school
click_to_rotate                                |
http://localhost:8000                          v
       |                              [ Linux + NVIDIA ]
       |  /api/lift                   instantmesh_server
       |  quality=best-quality        http://localhost:8001
       |
       +-> pipeline/instantmesh_remote_lift  --HTTP-->  POST /lift
```

Mac talks to `localhost:8001`, which the SSH tunnel forwards to the
school box's `localhost:8001`.  No other network setup needed.

## On the school box (one-time)

1. **SSH in** and clone this project + InstantMesh:
   ```bash
   ssh user@school.box
   cd ~
   git clone <your click_to_rotate remote> click_to_rotate
   git clone https://github.com/TencentARC/InstantMesh.git
   ```

2. **Make a fresh conda env** with Python 3.11 (3.13 is too new for the ML
   ecosystem):
   ```bash
   conda create -n imesh python=3.11 -y
   conda activate imesh
   ```

3. **Install deps** (works on Linux + CUDA, the things that fail on Mac
   compile fine here):
   ```bash
   cd ~/click_to_rotate
   pip install -r requirements.txt
   pip install fastapi uvicorn requests pillow

   cd ~/InstantMesh
   pip install -r requirements.txt
   ```

4. **Start the service** (warm up = pre-load weights at startup so the
   first lift isn't a 5 GB download wait):
   ```bash
   cd ~/click_to_rotate
   python remote/instantmesh_server.py --port 8001 --warmup
   ```
   Leave this running.  Use `tmux` / `screen` to detach if you want it
   to survive logout.

   Optional: set a shared secret to prevent randos from finding your
   endpoint:
   ```bash
   INSTANTMESH_REMOTE_KEY="any-random-string" \
       python remote/instantmesh_server.py --port 8001 --warmup
   ```

## On your Mac (every session)

1. **Start the SSH tunnel** in a terminal and leave it open:
   ```bash
   ssh -L 8001:localhost:8001 user@school.box
   ```
   This forwards `localhost:8001` on your Mac to `localhost:8001` on
   the school box.  If you set an API key on the school side, also:
   ```bash
   export INSTANTMESH_REMOTE_KEY="any-random-string"
   ```

2. **Verify reachability**:
   ```bash
   curl http://localhost:8001/health
   # → {"status":"ok","service":"instantmesh-remote","model_loaded":true}
   ```

3. **Run click_to_rotate as usual**:
   ```bash
   python server.py
   ```

4. In the browser, pick **Quality = "Best Quality — InstantMesh"** in
   Step 6 and click `Use this mask → Confirm Run`.  ~30-60 s later the
   splat + multi-view debug grid should be visibly cleaner than
   TripoSR's: no halo, no gray panel, back-side colours grounded in
   Zero123++'s diffusion-generated views.

## Fallback

If the remote service is unreachable (tunnel down, school box off,
…), the Mac side automatically falls back to local TripoSR after
logging a warning, so the workflow doesn't break — you just get
TripoSR-quality output until you re-establish the tunnel.

## Troubleshooting

* **"Cannot reach remote InstantMesh at http://localhost:8001"**
  The SSH tunnel isn't up.  Re-run `ssh -L 8001:localhost:8001 …`.

* **"Remote InstantMesh timed out after 300s"**
  First lift of a session triggers a one-time weight download
  (~5 GB).  Increase `INSTANTMESH_REMOTE_TIMEOUT=900` on Mac, or
  warm up the school box first via `curl -X POST http://localhost:8001/warmup`.

* **HTTP 401 from the remote**
  Mac's `INSTANTMESH_REMOTE_KEY` doesn't match the school's.
  Re-export the env var with the right value before `python server.py`.

* **Lift returns black / empty splat**
  The school box hit a CUDA OOM, or the InstantMesh extract_mesh
  returned no faces.  Check the school server's log; usually means
  the input mask was bad.  Try a tighter mask in Step 6.
