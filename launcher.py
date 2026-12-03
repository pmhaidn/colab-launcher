import asyncio
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Colab CLI Launcher for Coolify", version="1.0.0")

LAUNCHER_SECRET = os.environ.get("LAUNCHER_SECRET", "")
CF_WORKER_URL = os.environ.get("CF_WORKER_URL", "").rstrip("/")
WORKER_SECRET = os.environ.get("WORKER_SECRET", "")
GPU_TIERS = ["T4", "L4", "A100"]
KARAOKE_REPO = os.environ.get("KARAOKE_REPO", "https://github.com/pmhaidn/karaoke-maker.git")
IDLE_TIMEOUT_SECONDS = int(os.environ.get("IDLE_TIMEOUT_SECONDS", "900"))  # 15 minutes

# Application Default Credentials (authorized_user JSON from `gcloud auth application-default login`)
ADC_JSON = os.environ.get("GOOGLE_ADC_JSON", "").strip()
ADC_PATH = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
if ADC_JSON:
    ADC_PATH.parent.mkdir(parents=True, exist_ok=True)
    ADC_PATH.write_text(ADC_JSON, encoding="utf-8")
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(ADC_PATH)

# Persist colab-cli OAuth token if provided via env var
COLAB_TOKEN_JSON = os.environ.get("COLAB_TOKEN_JSON", "").strip()
if COLAB_TOKEN_JSON:
    cfg_dir = Path.home() / ".config" / "colab-cli"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "token.json").write_text(COLAB_TOKEN_JSON, encoding="utf-8")

COLAB_BOOTSTRAP_SH = r'''#!/usr/bin/env bash
set -euo pipefail

COMFY_DIR="/content/ComfyUI"
APP_DIR="/content/karaoke_worker"

echo "[1/5] Checking GPU..."
nvidia-smi || true

if [ ! -d "$COMFY_DIR" ]; then
  echo "[2/5] Installing ComfyUI..."
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY_DIR"
  pip install -q -r "$COMFY_DIR/requirements.txt"
fi

echo "[3/5] Installing rgthree-comfy & YuE2 models..."
mkdir -p "$COMFY_DIR/custom_nodes" "$COMFY_DIR/models/checkpoints" "$COMFY_DIR/models/audio_encoders" "$COMFY_DIR/models/loras"
if [ ! -d "$COMFY_DIR/custom_nodes/rgthree-comfy" ]; then
  git clone --depth 1 https://github.com/rgthree/rgthree-comfy.git "$COMFY_DIR/custom_nodes/rgthree-comfy"
fi

if [ ! -f "$COMFY_DIR/models/checkpoints/yue2_3b_int8_convrot.safetensors" ]; then
  wget -q -O "$COMFY_DIR/models/checkpoints/yue2_3b_int8_convrot.safetensors" \
    "https://huggingface.co/Comfy-Org/YuE2/resolve/main/checkpoints/yue2_3b_int8_convrot.safetensors"
fi

if [ ! -f "$COMFY_DIR/models/audio_encoders/sheetsage2_bf16.safetensors" ]; then
  wget -q -O "$COMFY_DIR/models/audio_encoders/sheetsage2_bf16.safetensors" \
    "https://huggingface.co/Comfy-Org/YuE2/resolve/main/audio_encoders/sheetsage2_bf16.safetensors"
fi

echo "[4/5] Installing app (FFmpeg, fonts, backend) & LoRA..."
apt-get update -qq && apt-get install -y -qq ffmpeg fonts-liberation fonts-dejavu-core >/dev/null 2>&1 || true
if [ -d "$APP_DIR/.git" ]; then git -C "$APP_DIR" pull -q || true; else git clone -q --depth 1 __REPO__ "$APP_DIR"; fi
pip install -q -r "$APP_DIR/requirements.txt"
LORA="$COMFY_DIR/models/loras/ar_lora_inst_v3abc_comfyui.safetensors"
if [ ! -s "$LORA" ]; then
  curl -fsSL -H "X-Worker-Secret: __WORKER_SECRET__" -o "$LORA" "__WORKER_URL__/api/worker/lora" || echo "WARN: LoRA download failed"
fi
ls -la "$LORA" || true
pkill -f "main.py --listen" || true
pkill -f "uvicorn backend.app" || true
nohup python "$COMFY_DIR/main.py" --listen 127.0.0.1 --port 8188 > /tmp/comfyui.log 2>&1 &
sleep 8
cd "$APP_DIR"
nohup bash -c 'while true; do COMFYUI_URL=http://127.0.0.1:8188 python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 >> /tmp/app.log 2>&1; sleep 2; done' >/dev/null 2>&1 &
sleep 4

echo "[5/5] Starting HTTPS Tunnel (cloudflared -> localhost.run -> pinggy)..."
if ! command -v cloudflared >/dev/null 2>&1; then
  wget -q -O /usr/local/bin/cloudflared \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
  chmod +x /usr/local/bin/cloudflared
fi

pkill -f "cloudflared tunnel" || true
pkill -f "localhost.run" || true
pkill -f "pinggy.io" || true

# 1. Try cloudflared quick tunnel (fail fast if 429)
nohup cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate > /tmp/cloudflared.log 2>&1 &
for i in $(seq 1 12); do
  if grep -q "status 429" /tmp/cloudflared.log 2>/dev/null; then
    echo "cloudflared returned 429, switching to SSH tunnel..."
    pkill -f "cloudflared tunnel" || true
    break
  fi
  URL=$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' /tmp/cloudflared.log | grep -v 'https://api\.trycloudflare\.com' | head -n 1 || true)
  if [ -n "$URL" ]; then
    echo "COMFYUI_READY_URL=$URL"
    exit 0
  fi
  sleep 2
done

# 2. Fallback: localhost.run (free HTTPS, no account needed)
nohup ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 nokey@localhost.run > /tmp/lhr.log 2>&1 &
for i in $(seq 1 15); do
  URL=$(grep -oE 'https://[a-zA-Z0-9.-]+\.lhr\.life' /tmp/lhr.log | head -n 1 || true)
  if [ -n "$URL" ]; then
    echo "COMFYUI_READY_URL=$URL"
    exit 0
  fi
  sleep 2
done
cat /tmp/lhr.log || true

# 3. Fallback: pinggy.io
nohup ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 -p 443 -R0:127.0.0.1:8000 a.pinggy.io > /tmp/pinggy.log 2>&1 &
for i in $(seq 1 15); do
  URL=$(grep -oE 'https://[a-zA-Z0-9.-]+\.(free\.pinggy\.net|pinggy-free\.link|a\.free\.pinggy\.link)' /tmp/pinggy.log | head -n 1 || true)
  if [ -n "$URL" ]; then
    echo "COMFYUI_READY_URL=$URL"
    exit 0
  fi
  sleep 2
done
cat /tmp/pinggy.log || true

echo "Failed to get any HTTPS tunnel URL" >&2
exit 1
'''


@dataclass
class LauncherState:
    status: str = "idle"
    ready: bool = False
    progress: int = 0
    gpu_type: Optional[str] = None
    tunnel_url: Optional[str] = None
    message: str = "Colab Launcher sẵn sàng nhận lệnh."
    error: Optional[str] = None
    logs: List[str] = field(default_factory=list)
    last_activity: float = field(default_factory=time.time)

    def log(self, line: str) -> None:
        self.logs.append(line)
        if len(self.logs) > 150:
            self.logs = self.logs[-150:]

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "ready": self.ready,
            "progress": self.progress,
            "gpu_type": self.gpu_type,
            "comfyui_url": self.tunnel_url,
            "message": self.message,
            "error": self.error,
            "idle_seconds": int(max(0, time.time() - self.last_activity)),
            "idle_timeout_seconds": IDLE_TIMEOUT_SECONDS,
            "logs": self.logs[-40:],
        }


state = LauncherState()
_lock = asyncio.Lock()
_task: Optional[asyncio.Task] = None


def _verify_secret(x_launcher_secret: Optional[str]) -> None:
    if LAUNCHER_SECRET and x_launcher_secret != LAUNCHER_SECRET:
        raise HTTPException(status_code=401, detail="Invalid X-Launcher-Secret")


async def _run_cmd(cmd: List[str], timeout: int = 120, stream: bool = False) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT if stream else asyncio.subprocess.PIPE,
    )
    if not stream:
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            return 124, "", "Timed out"
        return (
            proc.returncode or 0,
            out_b.decode("utf-8", errors="replace"),
            err_b.decode("utf-8", errors="replace"),
        )

    lines: List[str] = []
    async def _read():
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                lines.append(line)
                state.log(line)
        await proc.wait()

    try:
        await asyncio.wait_for(_read(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        return 124, "\n".join(lines), "Timed out"
    return proc.returncode or 0, "\n".join(lines), ""


async def _check_tunnel_alive(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.get(f"{url.rstrip('/')}/api/colab/status")
            return r.status_code == 200 and bool(r.json().get("ready"))
    except Exception:
        return False


async def _cleanup_orphan_sessions() -> None:
    try:
        import google.auth
        import google.auth.transport.requests
        import colab_cli.client as cl

        creds, _ = google.auth.default(
            scopes=[
                "https://www.googleapis.com/auth/colaboratory",
                "https://www.googleapis.com/auth/cloud-platform",
            ]
        )
        sess = google.auth.transport.requests.AuthorizedSession(creds)
        c = cl.Client(cl.Prod, sess)
        for a in c.list_assignments():
            state.log(f"Dọn phiên Colab cũ: {a.endpoint} ({a.accelerator.value})")
            c.unassign(a.endpoint)
    except Exception as exc:
        state.log(f"Bỏ qua dọn phiên cũ: {exc}")


async def _provision_job() -> None:
    state.ready = False
    state.error = None
    state.status = "searching_gpu"
    state.progress = 20
    state.message = "Đang tìm GPU tối thiểu trên Google Colab (T4 -> L4 -> A100)..."
    state.log("[1/3] Tìm & cấp phát GPU trên Colab qua `colab` CLI...")
    await _cleanup_orphan_sessions()

    session_name = "karaoke_yue2"
    allocated_gpu = None

    for gpu in GPU_TIERS:
        state.log(f"Thử `colab new -s {session_name} --gpu {gpu}`...")
        code, out, err = await _run_cmd(
            ["colab", "--auth", "adc", "new", "-s", session_name, "--gpu", gpu], timeout=120
        )
        if out.strip():
            state.log(out.strip())
        if code == 0 or "already exists" in (out + err).lower():
            allocated_gpu = gpu
            state.gpu_type = gpu
            break
        state.log(f"GPU {gpu} thất bại: {err.strip() or 'unknown error'}")

    if not allocated_gpu:
        state.status = "error"
        state.progress = 0
        state.error = "Không cấp phát được GPU Colab. Kiểm tra `colab auth` hoặc token trong container."
        state.message = state.error
        return

    state.status = "installing_comfyui"
    state.progress = 55
    state.message = f"Đã bật GPU {allocated_gpu}. Đang cài ComfyUI & tải model YuE2..."
    state.log(f"[2/3] Chạy bootstrap ComfyUI + YuE2 trên {allocated_gpu}...")

    script_path = Path("/tmp/bootstrap_colab.py")
    bash_script = (
        COLAB_BOOTSTRAP_SH.replace("__REPO__", KARAOKE_REPO)
        .replace("__WORKER_URL__", CF_WORKER_URL)
        .replace("__WORKER_SECRET__", WORKER_SECRET)
    )
    # `colab exec` runs PYTHON and times out if kernel is silent >30s, so stream stdout live
    wrapper = (
        "import subprocess, pathlib\n"
        f"pathlib.Path('/tmp/bootstrap.sh').write_text({bash_script!r})\n"
        "p = subprocess.Popen(['bash', '/tmp/bootstrap.sh'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "for line in p.stdout:\n"
        "    print(line, end='', flush=True)\n"
        "rc = p.wait()\n"
        "if rc != 0:\n"
        "    raise RuntimeError(f'bootstrap exited with {rc}')\n"
    )
    script_path.write_text(wrapper, encoding="utf-8")

    code, out, err = await _run_cmd(
        ["colab", "--auth", "adc", "exec", "--timeout", "600", "-s", session_name, "-f", str(script_path)],
        timeout=1500,
        stream=True,
    )
    combined = out + "\n" + err

    m = re.search(r"COMFYUI_READY_URL=(https://(?!api\.)[^\s]+)", combined)
    if not m:
        state.status = "error"
        state.error = "Không lấy được Tunnel URL từ Colab."
        state.message = state.error
        return

    tunnel_url = m.group(1).strip().rstrip("/")
    state.tunnel_url = tunnel_url
    state.progress = 90
    state.message = "Đang xác nhận ComfyUI & đăng ký với Cloudflare Worker..."
    state.log(f"[3/3] Tunnel URL: {tunnel_url}")

    if CF_WORKER_URL:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                await client.post(
                    f"{CF_WORKER_URL}/api/worker/register",
                    json={"tunnel_url": tunnel_url, "gpu_type": allocated_gpu},
                    headers={"X-Worker-Secret": WORKER_SECRET},
                )
        except Exception as exc:
            state.log(f"Cảnh báo: không tự đăng ký được vào CF Worker: {exc}")

    for _ in range(10):
        if await _check_tunnel_alive(tunnel_url):
            state.ready = True
            state.status = "ready"
            state.progress = 100
            state.last_activity = time.time()
            state.message = f"Colab GPU ({allocated_gpu}) & ComfyUI đã sẵn sàng!"
            return
        await asyncio.sleep(3)

    state.status = "error"
    state.error = "Đã mở Tunnel nhưng ComfyUI chưa phản hồi."
    state.message = state.error


@app.get("/health")
async def health():
    token_exists = ADC_PATH.exists() or (Path.home() / ".config" / "colab-cli" / "token.json").exists()
    return {
        "ok": True,
        "service": "colab-cli-launcher",
        "colab_token_configured": token_exists,
        "ready": state.ready,
        "tunnel_url": state.tunnel_url,
    }


@app.get("/status")
async def get_status(x_launcher_secret: Optional[str] = Header(default=None)):
    _verify_secret(x_launcher_secret)
    if state.tunnel_url:
        alive = await _check_tunnel_alive(state.tunnel_url)
        if alive and not state.ready:
            state.ready = True
            state.status = "ready"
            state.progress = 100
        elif not alive and state.ready:
            state.ready = False
            state.status = "idle"
            state.progress = 0
            state.message = "Kết nối Colab vừa bị ngắt. Bấm Bật lại Colab để kết nối lại."
    return state.to_dict()


@app.post("/provision")
async def provision(x_launcher_secret: Optional[str] = Header(default=None)):
    _verify_secret(x_launcher_secret)
    async with _lock:
        if state.tunnel_url and await _check_tunnel_alive(state.tunnel_url):
            state.ready = True
            state.status = "ready"
            state.progress = 100
            return state.to_dict()
        global _task
        if _task is None or _task.done():
            _task = asyncio.create_task(_provision_job())
    return state.to_dict()


@app.on_event("startup")
async def _start_watchdog():
    asyncio.create_task(_idle_watchdog())


async def _idle_watchdog() -> None:
    while True:
        await asyncio.sleep(60)
        try:
            if not state.ready:
                continue
            idle_for = time.time() - state.last_activity
            if idle_for < IDLE_TIMEOUT_SECONDS:
                continue

            state.log(f"Không có hoạt động trong {int(idle_for)}s (>= {IDLE_TIMEOUT_SECONDS}s). Tự động tắt Colab...")
            await _cleanup_orphan_sessions()
            state.ready = False
            state.status = "idle"
            state.progress = 0
            state.tunnel_url = None
            state.gpu_type = None
            state.message = "Đã tự tắt Colab sau 15 phút không sử dụng để tiết kiệm compute unit."

            if CF_WORKER_URL:
                try:
                    async with httpx.AsyncClient(timeout=10.0) as client:
                        await client.post(
                            f"{CF_WORKER_URL}/api/worker/register",
                            json={"tunnel_url": ""},
                            headers={"X-Worker-Secret": WORKER_SECRET},
                        )
                except Exception as exc:
                    state.log(f"Cảnh báo khi xóa URL trên CF Worker: {exc}")
        except Exception as exc:
            state.log(f"Watchdog error: {exc}")


@app.post("/touch")
async def touch_activity(x_launcher_secret: Optional[str] = Header(default=None)):
    _verify_secret(x_launcher_secret)
    state.last_activity = time.time()
    return {"ok": True, "last_activity": state.last_activity}


@app.post("/refresh-backend")
async def refresh_backend(x_launcher_secret: Optional[str] = Header(default=None)):
    _verify_secret(x_launcher_secret)
    py_cmd = (
        "import subprocess, os\n"
        "subprocess.run(['git','-C','/content/karaoke_worker','pull'], check=True)\n"
        "subprocess.run(['pkill','-f','uvicorn backend.app'])\n"
        "env = {**os.environ, 'COMFYUI_URL': 'http://127.0.0.1:8188'}\n"
        "subprocess.Popen(['python','-m','uvicorn','backend.app:app','--host','127.0.0.1','--port','8000'], "
        "cwd='/content/karaoke_worker', env=env, stdout=open('/tmp/app.log','w'), stderr=subprocess.STDOUT)\n"
        "print('BACKEND_REFRESHED')\n"
    )
    p = Path("/tmp/refresh_backend.py")
    p.write_text(py_cmd, encoding="utf-8")
    code, out, err = await _run_cmd(
        ["colab", "--auth", "adc", "exec", "--timeout", "120", "-s", "karaoke_yue2", "-f", str(p)],
        timeout=150,
    )
    return {"ok": code == 0, "out": out[-1000:], "err": err[-1000:]}
