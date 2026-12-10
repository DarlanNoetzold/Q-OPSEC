import asyncio
import json
import os
import shutil
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Body, Query
from pydantic import BaseModel, Field
import subprocess

APP = FastAPI(title="Q-OPSEC Orchestrator", version="0.5.0")

BASE_DIR = Path(__file__).parent.resolve()
CONFIG_PATH = BASE_DIR / "services.yaml"
STATE: Dict[str, Dict[str, Any]] = {}
CONFIG: Dict[str, Any] = {}

from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.middleware.cors import CORSMiddleware

APP.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@APP.get("/", response_class=HTMLResponse)
async def dashboard():
    html_path = BASE_DIR / "dashboard.html"
    return html_path.read_text(encoding="utf-8")

def load_config():
    global CONFIG
    if not CONFIG_PATH.exists():
        raise RuntimeError(f"Config not found: {CONFIG_PATH}")
    CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    Path(CONFIG["paths"]["logs_dir"]).mkdir(parents=True, exist_ok=True)

def service_cfg(name: str) -> Dict[str, Any]:
    services = CONFIG.get("services", {})
    if name not in services:
        raise HTTPException(status_code=404, detail=f"Unknown service: {name}")
    return services[name]

def env_for_service(cfg: Dict[str, Any]) -> Dict[str, str]:
    env = os.environ.copy()
    for k, v in (cfg.get("env") or {}).items():
        env[str(k)] = str(v)
    return env

# ------------------------------------------------------------------ docker (type: docker)
MANAGED_LABEL = "com.qopsec.managed-by=orchestrator"

def _docker_run(args: List[str], timeout: int = 300) -> "subprocess.CompletedProcess":
    # O CLI do docker e o mesmo no Windows e no Linux; no Windows apenas
    # escondemos a janela de console para nao piscar terminal a cada comando.
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
    return subprocess.run(["docker", *args], capture_output=True, timeout=timeout, creationflags=creationflags)

def _docker_out(args: List[str], timeout: int = 30) -> str:
    try:
        p = _docker_run(args, timeout=timeout)
        if p.returncode != 0:
            return ""
        return p.stdout.decode(errors="ignore").strip()
    except Exception:
        return ""

def docker_available() -> bool:
    return shutil.which("docker") is not None

def docker_running() -> bool:
    if not docker_available():
        return False
    try:
        return _docker_run(["info"], timeout=15).returncode == 0
    except Exception:
        return False

def docker_container_exists(name: str) -> bool:
    return name in _docker_out(["ps", "-a", "--filter", f"name=^{name}$", "--format", "{{.Names}}"]).splitlines()

def docker_container_running(name: str) -> bool:
    return name in _docker_out(["ps", "--filter", f"name=^{name}$", "--format", "{{.Names}}"]).splitlines()

def docker_container_labels(name: str) -> List[str]:
    return _docker_out(["inspect", "--format", "{{range $k, $v := .Config.Labels}}{{$k}}={{$v}} {{end}}", name]).split()

def docker_get_container_id(name: str) -> Optional[str]:
    return _docker_out(["ps", "-a", "--filter", f"name=^{name}$", "--format", "{{.ID}}"]) or None

def docker_pull_image(image: str) -> Dict[str, Any]:
    try:
        p = _docker_run(["pull", image], timeout=900)
        if p.returncode == 0:
            return {"status": "pulled", "image": image}
        return {"status": "error", "error": p.stderr.decode(errors="ignore")[:500]}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def _substitute_env(value: Any) -> Any:
    # ${VAR} -> valor do ambiente; None se a variavel nao existir
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        return os.environ.get(value[2:-1])
    return value

async def docker_start_container(cfg: Dict[str, Any]) -> Dict[str, Any]:
    name = cfg.get("container_name", cfg.get("name"))
    image = cfg.get("image")

    if not name or not str(name).replace("-", "").replace("_", "").isalnum():
        return {"status": "error", "error": "Invalid Docker container name"}
    if not image:
        return {"status": "error", "error": "No image specified"}
    # So gerencia containers nossos (label de propriedade)
    if MANAGED_LABEL not in (cfg.get("labels") or []):
        return {"status": "error", "error": "Refusing to manage an unowned container"}
    # Redis/RabbitMQ so podem publicar em localhost
    is_middleware = name.startswith(("qopsec-redis", "qopsec-rabbitmq"))
    if is_middleware:
        for port in (cfg.get("ports") or []):
            host = port.split(":", 1)[0] if port.count(":") == 2 else "127.0.0.1"
            if host not in {"127.0.0.1", "localhost"}:
                return {"status": "error", "error": "Redis/RabbitMQ ports must bind to localhost only"}

    if docker_container_exists(name):
        if MANAGED_LABEL not in docker_container_labels(name):
            return {"status": "error", "error": "Refusing to manage an unowned container"}
        if docker_container_running(name):
            return {"status": "running", "container_id": docker_get_container_id(name), "container_name": name}
        try:
            p = _docker_run(["start", name], timeout=60)
            if p.returncode != 0:
                return {"status": "error", "error": p.stderr.decode(errors="ignore")[:500]}
            return {"status": "started", "container_id": docker_get_container_id(name), "container_name": name}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    if not _docker_out(["images", "-q", image]):
        pull = await asyncio.to_thread(docker_pull_image, image)
        if pull.get("status") != "pulled":
            return pull

    run_args: List[str] = ["run", "--name", name]

    for key, value in (cfg.get("env") or {}).items():
        value = _substitute_env(value)
        if value is None:
            return {"status": "error", "error": f"Required environment variable is not set ({key})"}
        run_args.extend(["--env", f"{key}={value}"])

    for volume in (cfg.get("volumes") or []):
        if ":" not in volume:
            return {"status": "error", "error": f"Invalid Docker volume mapping: {volume}"}
        read_only = volume.endswith(":ro")
        body = volume[:-3] if read_only else volume
        source, target = body.rsplit(":", 1)
        resolved = (BASE_DIR / source).resolve()
        base = str(BASE_DIR)
        if not str(resolved).startswith(base + os.sep):
            return {"status": "error", "error": f"Docker volume source outside project root: {source}"}
        if not resolved.exists():
            resolved.mkdir(parents=True, exist_ok=True)
        mount = f"{resolved}:{target}" + (":ro" if read_only else "")
        run_args.extend(["--volume", mount])

    for port in (cfg.get("ports") or []):
        parts = port.split(":")
        if len(parts) == 3:
            host_ip, published, container_port = parts
        elif len(parts) == 2:
            host_ip, published, container_port = "127.0.0.1", parts[0], parts[1]
        else:
            host_ip, published, container_port = "127.0.0.1", port, port
        if is_middleware and host_ip == "localhost":
            host_ip = "127.0.0.1"
        run_args.extend(["-p", f"{host_ip}:{published}:{container_port}"])

    if cfg.get("network"):
        run_args.extend(["--network", cfg["network"]])

    run_args.extend(["--restart", cfg.get("restart", "no")])

    for label in (cfg.get("labels") or []):
        run_args.extend(["--label", label])

    run_args.append("-d")
    run_args.append(image)

    command = cfg.get("command")
    if command:
        raw = command if isinstance(command, list) else [command]
        for arg in raw:
            arg = _substitute_env(arg)
            if arg is None:
                return {"status": "error", "error": "Required environment variable is not set (command)"}
            run_args.append(arg)

    try:
        p = _docker_run(run_args, timeout=180)
        if p.returncode == 0:
            return {
                "status": "started",
                "container_id": p.stdout.decode(errors="ignore").strip(),
                "container_name": name,
                "image": image,
            }
        return {"status": "error", "error": p.stderr.decode(errors="ignore")[:500]}
    except Exception as e:
        return {"status": "error", "error": str(e)}

async def docker_stop_container(name: str, timeout: int = 10) -> Dict[str, Any]:
    if not docker_container_exists(name):
        return {"status": "not_found"}
    if MANAGED_LABEL not in docker_container_labels(name):
        return {"status": "error", "error": "Refusing to manage an unowned container"}
    if not docker_container_running(name):
        return {"status": "not_running"}
    try:
        p = _docker_run(["stop", "-t", str(timeout), name], timeout=timeout + 30)
        if p.returncode == 0:
            return {"status": "stopped", "container_name": name}
        return {"status": "error", "error": p.stderr.decode(errors="ignore")[:500]}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def pidfile_path(name: str) -> Path:
    custom = service_cfg(name).get("pid_file")
    if custom:
        return (BASE_DIR / custom).resolve()
    logs_dir = Path(CONFIG["paths"]["logs_dir"]).resolve()
    return logs_dir / f"{name}.pid"

def write_pidfile(name: str, pid: int):
    p = pidfile_path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(pid), encoding="utf-8")

def read_pidfile(name: str) -> Optional[int]:
    p = pidfile_path(name)
    if p.exists():
        try:
            return int(p.read_text(encoding="utf-8").strip())
        except Exception:
            return None
    return None

def is_pid_running(pid: int) -> bool:
    if pid is None:
        return False
    try:
        if sys.platform.startswith("win"):
            out = subprocess.check_output(
                ["tasklist", "/FI", f"PID eq {pid}"],
                creationflags=subprocess.CREATE_NO_WINDOW
            )
            return str(pid) in out.decode(errors="ignore")
        else:
            os.kill(pid, 0)
            # zumbi responde ao sinal 0 mas nao esta rodando; sem isso o pidfile
            # travado impede o restart do servico
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="ignore") as fh:
                    state = fh.read().rsplit(")", 1)[1].split()[0]
                if state == "Z":
                    return False
            except (OSError, IndexError):
                pass
            return True
    except Exception:
        return False

def kill_pid_windows(pid: int) -> bool:
    try:
        subprocess.check_call(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            creationflags=subprocess.CREATE_NO_WINDOW
        )
        return True
    except Exception:
        return False

def find_pid_by_port_windows(port: int) -> Optional[int]:
    try:
        cmd = f'netstat -ano | findstr :{port}'
        out = subprocess.check_output(
            cmd, shell=True, creationflags=subprocess.CREATE_NO_WINDOW
        )
        lines = out.decode(errors="ignore").splitlines()
        for line in lines:
            parts = line.split()
            if len(parts) >= 5 and parts[-1].isdigit():
                return int(parts[-1])
    except Exception:
        return None
    return None

def find_pid_by_port_unix(port: int) -> Optional[int]:
    try:
        out = subprocess.check_output(["lsof", f"-i:{port}", "-sTCP:LISTEN", "-Pn"])
        lines = out.decode(errors="ignore").splitlines()
        for ln in lines[1:]:
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    except Exception:
        pass
    try:
        out = subprocess.check_output(["fuser", "-n", "tcp", str(port)])
        txt = out.decode(errors="ignore").strip()
        for token in txt.split():
            if token.isdigit():
                return int(token)
    except Exception:
        pass
    return None

def tail_log(path: str, lines: int = 200) -> List[str]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("rb") as f:
        try:
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            block_size = 1024
            data = b""
            while len(data.splitlines()) <= lines and file_size > 0:
                read_size = min(block_size, file_size)
                file_size -= read_size
                f.seek(file_size)
                data = f.read(read_size) + data
            return data.decode(errors="replace").splitlines()[-lines:]
        except Exception:
            return p.read_text(errors="replace").splitlines()[-lines:]

class RequestSpec(BaseModel):
    method: str = Field(..., pattern="(?i)^(GET|POST|PUT|DELETE|PATCH)$")
    url: str
    headers: Dict[str, str] = Field(default_factory=dict)
    json: Optional[Dict[str, Any]] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    timeout: float = 15.0

async def start_service(name: str) -> Dict[str, Any]:
    cfg = service_cfg(name)

    if cfg.get("type") == "docker":
        if not docker_running():
            return {"status": "error", "error": "Docker daemon not running"}
        return await docker_start_container(cfg)

    if name in STATE and STATE[name].get("proc") and getattr(STATE[name]["proc"], "poll", lambda: None)() is None:
        return {"status": "running", "pid": STATE[name]["proc"].pid}

    exist_pid = read_pidfile(name)
    if exist_pid and is_pid_running(exist_pid):
        STATE[name] = {
            "proc": None,
            "pid": exist_pid,
            "started_at": None,
            "log_file": cfg.get("log_file"),
            "health": cfg.get("health"),
            "popen": True
        }
        return {"status": "running", "pid": exist_pid}

    cwd = (BASE_DIR / cfg["cwd"]).resolve() if cfg.get("cwd") else BASE_DIR
    cmd = cfg["start"]
    logs_dir = Path(CONFIG["paths"]["logs_dir"]).resolve()
    log_file = (BASE_DIR / (cfg.get("log_file") or (logs_dir / f"{name}.log"))).as_posix()

    Path(logs_dir).mkdir(parents=True, exist_ok=True)
    # No Windows, 'buffering=0' é inválido em texto — abre em binário para safe append
    stdout = open(log_file, "ab")
    stderr = stdout
    env = env_for_service(cfg)

    if sys.platform.startswith("win"):
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd.as_posix(),
                env=env,
                stdout=stdout,
                stderr=stderr,
                creationflags=creationflags,
                shell=False
            )
        except FileNotFoundError:
            # Para comandos .cmd/.bat no PATH
            proc = subprocess.Popen(
                " ".join(cmd),
                cwd=cwd.as_posix(),
                env=env,
                stdout=stdout,
                stderr=stderr,
                creationflags=creationflags,
                shell=True
            )
        write_pidfile(name, proc.pid)
        STATE[name] = {
            "proc": proc,
            "pid": proc.pid,
            "started_at": time.time(),
            "log_file": log_file,
            "health": cfg.get("health"),
            "popen": True
        }
        return {"status": "started", "pid": proc.pid, "log_file": log_file}

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd.as_posix(),
            env=env,
            stdout=stdout,
            stderr=stderr,
        )
        write_pidfile(name, proc.pid)
        STATE[name] = {
            "proc": proc,
            "pid": proc.pid,
            "started_at": time.time(),
            "log_file": log_file,
            "health": cfg.get("health"),
            "popen": False
        }
        return {"status": "started", "pid": proc.pid, "log_file": log_file}
    except NotImplementedError:
        # fallback raro
        proc = subprocess.Popen(
            cmd,
            cwd=cwd.as_posix(),
            env=env,
            stdout=stdout,
            stderr=stderr,
            shell=False
        )
        write_pidfile(name, proc.pid)
        STATE[name] = {
            "proc": proc,
            "pid": proc.pid,
            "started_at": time.time(),
            "log_file": log_file,
            "health": cfg.get("health"),
            "popen": True
        }
        return {"status": "started", "pid": proc.pid, "log_file": log_file}

async def graceful_shutdown_if_possible(cfg: Dict[str, Any]) -> None:
    shutdown_url = None
    if cfg.get("health") and "actuator/health" in cfg["health"]:
        shutdown_url = cfg["health"].replace("/actuator/health", "/actuator/shutdown")
    if not shutdown_url:
        return
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            await client.post(shutdown_url)
        await asyncio.sleep(1.5)
    except Exception:
        pass

async def stop_service(name: str, timeout: float = 12.0) -> Dict[str, Any]:
    cfg = service_cfg(name)

    if cfg.get("type") == "docker":
        return await docker_stop_container(cfg.get("container_name", name), int(timeout))

    state = STATE.get(name, {})
    proc = state.get("proc")
    pid = state.get("pid")
    port = cfg.get("port")

    await graceful_shutdown_if_possible(cfg)

    if not pid:
        pid = read_pidfile(name)

    if not pid and port:
        if sys.platform.startswith("win"):
            pid = find_pid_by_port_windows(int(port))
        else:
            pid = find_pid_by_port_unix(int(port))

    if not pid and not port:
        return {"status": "not_running"}

    if proc is not None:
        if hasattr(proc, "terminate"):
            try:
                proc.terminate()
            except Exception:
                pass
            start_t = time.time()
            while (time.time() - start_t) < timeout:
                try:
                    if proc.poll() is not None:
                        break
                except AttributeError:
                    if proc.returncode is not None:
                        break
                await asyncio.sleep(0.2)
            try:
                proc.kill()
            except Exception:
                pass

    if pid and is_pid_running(pid):
        if sys.platform.startswith("win"):
            kill_pid_windows(pid)
        else:
            try:
                os.kill(pid, signal.SIGTERM)
                start_t = time.time()
                while (time.time() - start_t) < timeout and is_pid_running(pid):
                    await asyncio.sleep(0.2)
                if is_pid_running(pid):
                    os.kill(pid, signal.SIGKILL)
            except Exception:
                pass

    if port:
        end_time = time.time() + timeout
        while time.time() < end_time:
            port_pid = None
            if sys.platform.startswith("win"):
                port_pid = find_pid_by_port_windows(int(port))
            else:
                port_pid = find_pid_by_port_unix(int(port))
            if port_pid is None:
                break
            if pid is None or port_pid != pid:
                # Kill do processo real que está na porta
                if sys.platform.startswith("win"):
                    kill_pid_windows(port_pid)
                else:
                    try:
                        os.kill(port_pid, signal.SIGTERM)
                        await asyncio.sleep(0.5)
                        if find_pid_by_port_unix(int(port)) is not None:
                            os.kill(port_pid, signal.SIGKILL)
                    except Exception:
                        pass
            await asyncio.sleep(0.5)

    try:
        pf = pidfile_path(name)
        if not pid or not is_pid_running(pid):
            pf.unlink(missing_ok=True)
    except Exception:
        pass

    still_running = bool(pid and is_pid_running(pid))
    still_on_port = False
    if port:
        if sys.platform.startswith("win"):
            still_on_port = find_pid_by_port_windows(int(port)) is not None
        else:
            still_on_port = find_pid_by_port_unix(int(port)) is not None

    if not still_running and not still_on_port:
        return {"status": "stopped", "pid": pid}
    if not still_running and still_on_port:
        return {"status": "killed", "pid": pid}
    return {"status": "not_running", "pid": pid}

async def restart_service(name: str) -> Dict[str, Any]:
    await stop_service(name)
    return await start_service(name)

async def check_health(url: str, timeout: float = 6.0) -> Tuple[bool, Optional[int], Optional[str]]:
    if not url:
        return (False, None, "no health url")
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(url)
        return (r.status_code == 200, r.status_code, r.text[:200])
    except Exception as e:
        return (False, None, str(e))

@APP.on_event("startup")
def _startup():
    load_config()
    for name, cfg in CONFIG.get("services", {}).items():
        pid = read_pidfile(name)
        if pid and is_pid_running(pid):
            STATE[name] = {
                "proc": None,      
                "pid": pid,
                "started_at": None,
                "log_file": cfg.get("log_file"),
                "health": cfg.get("health"),
                "popen": True
            }

@APP.get("/services")
def list_services():
    out = []
    for name, cfg in CONFIG.get("services", {}).items():
        state = STATE.get(name, {})
        pid = None
        if cfg.get("type") == "docker":
            running = docker_container_running(cfg.get("container_name", name))
        else:
            pid = state.get("pid") or read_pidfile(name)
            running = bool(state.get("proc") and getattr(state["proc"], "poll", lambda: None)() is None) or (pid and is_pid_running(pid))
        out.append({
            "name": name,
            "pid": pid,
            "running": running,
            "started_at": state.get("started_at"),
            "health": cfg.get("health"),
            "log_file": state.get("log_file") or cfg.get("log_file"),
            "type": cfg.get("type"),
            "port": cfg.get("port"),
            "start": cfg.get("start"),
            "cwd": cfg.get("cwd"),    
        })
    return out

@APP.post("/services/{name}/start")
async def api_start(name: str):
    return await start_service(name)

@APP.post("/services/{name}/stop")
async def api_stop(name: str):
    return await stop_service(name)

@APP.post("/services/{name}/restart")
async def api_restart(name: str):
    return await restart_service(name)

@APP.get("/services/{name}/status")
async def api_status(name: str):
    state = STATE.get(name, {})
    cfg = service_cfg(name)
    pid = state.get("pid") or read_pidfile(name)
    if cfg.get("type") == "docker":
        running = docker_container_running(cfg.get("container_name", name))
    else:
        running = bool(state.get("proc") and getattr(state["proc"], "poll", lambda: None)() is None) or (pid and is_pid_running(pid))
    health_url = cfg.get("health")
    ok, code, text = await check_health(health_url) if health_url else (False, None, None)
    return {
        "name": name,
        "running": running,
        "pid": pid,
        "health_ok": ok,
        "health_code": code,
        "health_sample": text,
    }

@APP.get("/architecture/status")
async def architecture_status():
    services_out: Dict[str, Any] = {}
    healthy = 0
    for name, cfg in CONFIG.get("services", {}).items():
        if cfg.get("type") == "docker":
            running = docker_container_running(cfg.get("container_name", name))
        else:
            pid = STATE.get(name, {}).get("pid") or read_pidfile(name)
            running = bool(pid and is_pid_running(pid))
        if running:
            healthy += 1
        services_out[name] = {"running": running, "type": cfg.get("type", "process")}
    total = len(services_out)
    return {
        "status": "healthy" if total and healthy == total else ("degraded" if healthy else "down"),
        "services_healthy": healthy,
        "services_total": total,
        "services": services_out,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

@APP.get("/services/{name}/logs")
def api_logs(name: str, lines: int = Query(200, ge=1, le=2000)):
    cfg = service_cfg(name)
    log_file = (STATE.get(name, {}).get("log_file")
                or cfg.get("log_file")
                or (Path(CONFIG["paths"]["logs_dir"]) / f"{name}.log").as_posix())
    return {"name": name, "log_file": log_file, "tail": tail_log(log_file, lines)}

class RequestSpec(BaseModel):
    method: str = Field(..., pattern="(?i)^(GET|POST|PUT|DELETE|PATCH)$")
    url: str
    headers: Dict[str, str] = Field(default_factory=dict)
    json: Optional[Dict[str, Any]] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    timeout: float = 15.0

@APP.post("/request")
async def api_request(spec: RequestSpec):
    try:
        async with httpx.AsyncClient(timeout=spec.timeout) as client:
            r = await client.request(spec.method.upper(), spec.url, headers=spec.headers, json=spec.json, params=spec.params)
        return {"status_code": r.status_code, "headers": dict(r.headers), "body": r.text[:4000]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@APP.post("/start/all")
async def start_all():
    order = CONFIG.get("startup_order", list(CONFIG.get("services", {}).keys()))
    results = []
    for name in order:
        results.append({name: await start_service(name)})
        await asyncio.sleep(1.0)
    return results

@APP.post("/stop/all")
async def stop_all():
    names = list(CONFIG.get("services", {}).keys())
    results = []
    for name in reversed(names):
        results.append({name: await stop_service(name)})
    return results

@APP.post("/demo/predict")
async def demo_predict(api_key: Optional[str] = None):
    payload = {
        "send_to_rl": True,
        "data": {
            "request_id_resolved": "req_123",
            "created_at": "2025-09-24T09:44:40.438788",
            "risk_score": 0.11,
            "conf_score": 0.085,
            "combined_score": 0.117,
            "risk_level": "Low",
            "conf_classification": "confidential",
            "src_geo": "EU",
            "src_device_type": "iot",
            "dst_service_type": "web",
            "dst_security_policy": "high",
            "src_mfa_status_norm": "disabled"
        }
    }
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": api_key or os.environ.get("CLASSIFY_API_KEY", service_cfg("classification_agent").get("env", {}).get("CLASSIFY_API_KEY", "your-api-key-for-authentication")),
    }
    url = "http://127.0.0.1:8088/api/v1/predict"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(url, headers=headers, json=payload)
        return {"status_code": r.status_code, "body": r.text[:4000]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

import re
from datetime import datetime
from collections import defaultdict

def search_in_log(log_path: str, request_id: str, context_lines: int = 2) -> List[Dict[str, Any]]:
    p = Path(log_path)
    if not p.exists():
        return []
    
    matches = []
    try:
        lines = p.read_text(errors="replace").splitlines()
        for i, line in enumerate(lines):
            if request_id in line:
                start = max(0, i - context_lines)
                end = min(len(lines), i + context_lines + 1)
                matches.append({
                    "line_number": i + 1,
                    "line": line,
                    "context": lines[start:end],
                    "timestamp": extract_timestamp(line)
                })
    except Exception as e:
        return [{"error": str(e)}]
    return matches

def extract_timestamp(line: str) -> Optional[str]:
    patterns = [
        r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?', 
        r'\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}',              
        r'\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]',          
    ]
    for pattern in patterns:
        match = re.search(pattern, line)
        if match:
            return match.group(0)
    return None

@APP.get("/trace/{request_id}")
async def trace_request(request_id: str, context_lines: int = Query(2, ge=0, le=10)):
    results = {}
    for name, cfg in CONFIG.get("services", {}).items():
        log_file = cfg.get("log_file") or (Path(CONFIG["paths"]["logs_dir"]) / f"{name}.log").as_posix()
        matches = search_in_log(log_file, request_id, context_lines)
        if matches:
            results[name] = {
                "service": name,
                "log_file": log_file,
                "matches": matches,
                "count": len(matches)
            }
    
    if not results:
        return {"request_id": request_id, "status": "not_found", "services": {}}
    
    return {
        "request_id": request_id,
        "status": "found",
        "total_matches": sum(r["count"] for r in results.values()),
        "services": results
    }

@APP.get("/flow/{request_id}")
async def flow_status(request_id: str):
    pipeline = [
        {"service": "interceptor_api", "endpoint": "/intercept", "port": 8080},
        {"service": "context_api", "endpoint": "/context/assemble", "port": 8081},
        {"service": "risk_service", "endpoint": "/assess", "port": 8082},
        {"service": "confiability_service", "endpoint": "/classify", "port": 8083},
        {"service": "classification_agent", "endpoint": "/api/v1/predict", "port": 8088},
        {"service": "rl_engine", "endpoint": "/act", "port": 9009},
        {"service": "handshake_negotiator", "endpoint": "/handshake", "port": 8001},
        {"service": "kms_service", "endpoint": "/keys", "port": 8002},
        {"service": "key_destination_engine", "endpoint": "/deliver", "port": 8003},
        {"service": "crypto_module", "endpoint": "/encrypt", "port": 8004},
        {"service": "validation_send_api", "endpoint": "/validation/send", "port": 8005},
    ]
    
    flow_state = []
    for step in pipeline:
        name = step["service"]
        cfg = CONFIG.get("services", {}).get(name)
        if not cfg:
            continue
        
        log_file = cfg.get("log_file") or (Path(CONFIG["paths"]["logs_dir"]) / f"{name}.log").as_posix()
        matches = search_in_log(log_file, request_id, context_lines=0)
        
        status = "pending"
        last_seen = None
        error = None
        
        if matches:
            status = "processed"
            last_seen = matches[-1].get("timestamp")
            for m in matches:
                if any(kw in m["line"].lower() for kw in ["error", "exception", "failed", "400", "500"]):
                    status = "error"
                    error = m["line"][:200]
                    break
        
        flow_state.append({
            "step": len(flow_state) + 1,
            "service": name,
            "endpoint": step["endpoint"],
            "status": status,
            "last_seen": last_seen,
            "error": error,
            "matches_count": len(matches)
        })
    
    current_step = None
    for i, step in enumerate(flow_state):
        if step["status"] == "error":
            current_step = i + 1
            break
        if step["status"] == "pending":
            current_step = i + 1
            break
    if current_step is None and flow_state:
        current_step = len(flow_state)  # completou
    
    return {
        "request_id": request_id,
        "current_step": current_step,
        "total_steps": len(flow_state),
        "flow": flow_state
    }

@APP.get("/timeline/{request_id}")
async def timeline(request_id: str):
    events = []
    
    for name, cfg in CONFIG.get("services", {}).items():
        log_file = cfg.get("log_file") or (Path(CONFIG["paths"]["logs_dir"]) / f"{name}.log").as_posix()
        matches = search_in_log(log_file, request_id, context_lines=0)
        
        for m in matches:
            ts = m.get("timestamp")
            events.append({
                "timestamp": ts,
                "service": name,
                "line": m["line"],
                "line_number": m["line_number"]
            })
    
    events_sorted = sorted(
        [e for e in events if e["timestamp"]],
        key=lambda x: x["timestamp"]
    )
    
    return {
        "request_id": request_id,
        "total_events": len(events_sorted),
        "timeline": events_sorted
    }

@APP.get("/requests/active")
async def active_requests():
    request_ids = set()
    pattern = re.compile(r'req[_-][\w\d]+')
    
    for name, cfg in CONFIG.get("services", {}).items():
        log_file = cfg.get("log_file") or (Path(CONFIG["paths"]["logs_dir"]) / f"{name}.log").as_posix()
        recent = tail_log(log_file, lines=500)
        for line in recent:
            matches = pattern.findall(line)
            request_ids.update(matches)
    
    return {
        "active_request_ids": sorted(list(request_ids)),
        "count": len(request_ids)
    }


class ServiceConfigUpdate(BaseModel):
    start: Optional[List[str]] = None
    cwd: Optional[str] = None        

@APP.put("/services/{name}/config")
async def update_service_config(name: str, config: ServiceConfigUpdate = Body(...)):
    if name not in CONFIG.get("services", {}):
        raise HTTPException(status_code=404, detail="Service not found")
    svc = CONFIG["services"][name]
    updated = False
    if config.start is not None:
        svc["start"] = config.start
        updated = True
    if config.cwd is not None:
        svc["cwd"] = config.cwd
        updated = True
    if updated:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            yaml.safe_dump(CONFIG, f)
        load_config()
    return {"status": "updated", "service": name, "config": svc}


async def proxy_stream(url: str, headers: dict = None):
    async with httpx.AsyncClient() as client:
        resp = await client.get(url, headers=headers)
        resp.raise_for_status()
        return StreamingResponse(resp.aiter_bytes(), media_type=resp.headers.get("content-type"))

def get_api_key_for_service(svc):
    if "env" in svc:
        return svc["env"].get("CLASSIFY_API_KEY") or svc["env"].get("API_KEY")
    return None

async def proxy_get(url, headers=None):
    import httpx
    headers = headers or {}
    async with httpx.AsyncClient() as client:
        resp = await client.get(url, headers=headers)
        resp.raise_for_status()
        return resp.json()

@APP.get("/metrics/{service_name}/sessions")
async def get_metrics_sessions(service_name: str):
    svc = service_cfg(service_name)
    base_url = svc.get("base_url")
    if not base_url:
        raise HTTPException(status_code=400, detail="Service base_url not configured")
    headers = {}

    api_key = None
    if "env" in svc:
        api_key = svc["env"].get("CLASSIFY_API_KEY") or svc["env"].get("API_KEY")
    if api_key:
        headers["X-API-Key"] = api_key

    if service_name == "classification_agent":
        url = f"{base_url}/api/v1/training/sessions"
    elif service_name == "confiability_service":
        url = f"{base_url}/confidentiality/metrics/sessions"
    elif service_name == "risk_service":
        url = f"{base_url}/risk/metrics/sessions"
    else:
        raise HTTPException(status_code=400, detail="Unknown service for metrics")

    return await proxy_get(url, headers=headers)


@APP.get("/metrics/{service_name}/sessions/{session_id}")
async def get_metrics_session_detail(service_name: str, session_id: str):
    if not session_id or session_id == "undefined":
        raise HTTPException(status_code=400, detail="Invalid session_id")
    svc = service_cfg(service_name)
    base_url = svc.get("base_url")
    if not base_url:
        raise HTTPException(status_code=400, detail="Service base_url not configured")
    headers = {}

    api_key = None
    if "env" in svc:
        api_key = svc["env"].get("CLASSIFY_API_KEY") or svc["env"].get("API_KEY")
    if api_key:
        headers["X-API-Key"] = api_key

    if service_name == "classification_agent":
        url = f"{base_url}/api/v1/training/{session_id}/summary"
    elif service_name == "confiability_service":
        url = f"{base_url}/confidentiality/metrics/{session_id}"
    elif service_name == "risk_service":
        url = f"{base_url}/risk/metrics/{session_id}"
    else:
        raise HTTPException(status_code=400, detail="Unknown service for metrics")

    return await proxy_get(url, headers=headers)

from fastapi.responses import FileResponse

@APP.get("/metrics/{service_name}/images")
async def get_metrics_images(service_name: str):
    svc = service_cfg(service_name)
    base_url = svc.get("base_url")
    if not base_url:
        raise HTTPException(status_code=400, detail="Service base_url not configured")

    headers = {}
    api_key = None
    if "env" in svc:
        api_key = svc["env"].get("CLASSIFY_API_KEY") or svc["env"].get("API_KEY")
    if api_key:
        headers["X-API-Key"] = api_key

    if service_name == "classification_agent":
        url = f"{base_url}/api/v1/training/images"
    elif service_name == "confiability_service":
        url = f"{base_url}/confidentiality/metrics/images"
    elif service_name == "risk_service":
        url = f"{base_url}/risk/metrics/images"
    else:
        raise HTTPException(status_code=400, detail="Unknown service for metrics images")

    async with httpx.AsyncClient() as client:
        resp = await client.get(url, headers=headers)
        if resp.status_code == 200:
            return resp.json()
        else:
            raise HTTPException(status_code=resp.status_code, detail="Failed to fetch images list")

from fastapi.responses import StreamingResponse

@APP.get("/metrics/{service_name}/sessions/{session_id}/{image_name}")
async def get_metrics_image(service_name: str, session_id: str, image_name: str):
    svc = service_cfg(service_name)
    base_url = svc.get("base_url")
    if not base_url:
        raise HTTPException(status_code=400, detail="Service base_url not configured")

    local_path = Path(CONFIG["paths"]["logs_dir"]) / "metrics" / service_name / session_id / image_name
    if local_path.exists():
        return FileResponse(local_path)

    headers = {}
    api_key = None
    if "env" in svc:
        api_key = svc["env"].get("CLASSIFY_API_KEY") or svc["env"].get("API_KEY")
    if api_key:
        headers["X-API-Key"] = api_key

    if service_name == "classification_agent":
        url = f"{base_url}/api/v1/training/{session_id}/images/{image_name}"
    elif service_name == "confiability_service":
        url = f"{base_url}/confidentiality/metrics/{session_id}/{image_name}"
    elif service_name == "risk_service":
        url = f"{base_url}/risk/metrics/{session_id}/{image_name}"
    else:
        raise HTTPException(status_code=400, detail="Unknown service for metrics images")

    async with httpx.AsyncClient() as client:
        resp = await client.get(url, headers=headers)
        if resp.status_code == 200:
            return StreamingResponse(resp.aiter_bytes(), media_type=resp.headers.get("content-type"))
        else:
            raise HTTPException(status_code=resp.status_code, detail=f"Image not found: {image_name}")

@APP.get("/datasets/{service_name}")
async def get_datasets(service_name: str):
    svc = service_cfg(service_name)
    base_url = svc.get("base_url")
    if not base_url:
        raise HTTPException(status_code=400, detail="Service base_url not configured")
    headers = {}

    api_key = None
    if "env" in svc:
        api_key = svc["env"].get("CLASSIFY_API_KEY") or svc["env"].get("API_KEY")
    if api_key:
        headers["X-API-Key"] = api_key

    if service_name == "classification_agent":
        url = f"{base_url}/api/v1/datasets"
    elif service_name == "confiability_service":
        url = f"{base_url}/datasets"
    elif service_name == "risk_service":
        url = f"{base_url}/datasets"
    else:
        raise HTTPException(status_code=400, detail="Unknown service for datasets")

    return await proxy_get(url, headers=headers)

@APP.get("/datasets/{service_name}/{dataset_name}/preview")
async def get_dataset_preview(service_name: str, dataset_name: str, file: str, n: int = 20):
    if not file:
        raise HTTPException(status_code=400, detail="File parameter required")
    svc = service_cfg(service_name)
    base_url = svc.get("base_url")
    if not base_url:
        raise HTTPException(status_code=400, detail="Service base_url not configured")
    headers = {}

    api_key = get_api_key_for_service(svc)
    if api_key:
        headers["X-API-Key"] = api_key

    if service_name == "confiability_service":
        url = f"{base_url}/datasets/{dataset_name}/preview?file={file}&n={n}"
    elif service_name == "risk_service":
        url = f"{base_url}/datasets/{dataset_name}/preview?file={file}&n={n}"
    elif service_name == "classification_agent":
        url = f"{base_url}/api/v1/datasets/{dataset_name}/preview?file={file}&n={n}"
    else:
        raise HTTPException(status_code=400, detail="Unknown service for datasets")

    return await proxy_get(url, headers=headers)

@APP.post("/run-pipeline")
async def run_pipeline(payload: Dict[str, Any] = Body(...)):
    """Executa o fluxo sequencial do Q-OPSEC como um middleware."""
    results = []
    request_id = payload.get("request_id") or payload.get("requestId", f"req_{int(time.time())}")
    proposed = payload.get("proposed", ["AES256_GCM"])
    dst_props = payload.get("dst_props", {})
    scenario_level = payload.get("security_level")
    if scenario_level:
        dst_props = {**dst_props, "security_level": scenario_level}
    
    # 1. Handshake (Port 8001)
    results.append({"step": "handshake", "status": "executing"})
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            hs = await client.post("http://127.0.0.1:8001/handshake", json={
                "request_id": request_id,
                "source": payload.get("source", "dashboard-client"),
                "destination": payload.get("destination", "server-backend"),
                "proposed": proposed,
                "dst_props": dst_props,
                "security_level": scenario_level,
                "data": payload.get("data", {}),
                "metadata": payload.get("metadata", {})
            })
            results[-1].update({"code": hs.status_code, "body": hs.json()})
    except Exception as e:
        results[-1].update({"status": "failed", "error": str(e)})
        return {"pipeline_status": "aborted", "steps": results}

    # 2. KMS - Create Key (Port 8002)
    results.append({"step": "kms", "status": "executing"})
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            kms = await client.post("http://127.0.0.1:8002/kms/create_key", json={"requestId": request_id, "algorithm": payload.get("selected_algorithm", proposed[0])})
            results[-1].update({"code": kms.status_code})
    except Exception as e:
        results[-1].update({"status": "failed", "error": str(e)})

    # 3. Crypto - Encrypt (Port 8004)
    results.append({"step": "encrypt", "status": "executing"})
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            crypto = await client.post("http://127.0.0.1:8004/encrypt", json={"request_id": request_id, "algorithm": payload.get("selected_algorithm", proposed[0]), "data": payload.get("data", {})})
            results[-1].update({"code": crypto.status_code})
    except Exception as e:
        results[-1].update({"status": "failed", "error": str(e)})

    # 4. Context - Enrich (Port 65534)
    results.append({"step": "context_enrich", "status": "executing"})
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            ctx = await client.post("http://127.0.0.1:65534/context/enrich", json={"requestId": request_id, "data": {}})
            results[-1].update({"code": ctx.status_code})
    except Exception as e:
        results[-1].update({"status": "failed", "error": str(e)})

    # 5. Validation - Send (Port 8005)
    results.append({"step": "validation_send", "status": "executing"})
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            send = await client.post("http://127.0.0.1:8005/validation/send", json={"requestId": request_id, "data": payload.get("data", {})})
            results[-1].update({"code": send.status_code})
    except Exception as e:
        results[-1].update({"status": "failed", "error": str(e)})

    handshake_body = results[0].get("body", {}) if results else {}
    return {
        "pipeline_status": "completed",
        "security_level": scenario_level or handshake_body.get("security_level"),
        "selected_algorithm": handshake_body.get("selected_algorithm"),
        "steps": results,
    }

if __name__ == "__main__":
    uvicorn.run("orchestrator:APP", host="0.0.0.0", port=8090, reload=False)