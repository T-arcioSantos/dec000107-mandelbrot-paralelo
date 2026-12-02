#!/usr/bin/env python3
"""Coleta reproduzivel da Etapa 3 no Ubuntu/WSL.

Execute da raiz do repositorio:
    python3 projeto-3-cuda/experimentos/coletar_resultados.py --arch sm_75

O script compila os binarios, registra o ambiente, mede e valida os quatro
modos, mede baseline serial, varre resolucoes (4096^2, 8192^2, 16384^2) e grava
CSVs brutos e resumidos. Falhas de execucao, memoria ou validacao NAO abortam a
coleta: cada execucao grava `status` e `exit_code`, e as falhas sao listadas no
fim (e em falhas.txt). Nao gera commit nem push.
"""

import argparse
import csv
import hashlib
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from datetime import datetime
from pathlib import Path
from statistics import median, stdev


CUDA_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CUDA_DIR.parent
EXPERIMENTS_DIR = CUDA_DIR / "experimentos"
MODES = ("basico", "poda", "dinamico", "dinamico_poda")
BLOCKS = ((8, 8), (16, 16), (32, 8), (32, 32))
CASES = {
    "padrao": {
        "width": 4096,
        "height": 4096,
        "max_iter": 1000,
        "args": ("--re-min", "-2", "--re-max", "1", "--im-min", "-1.5", "--im-max", "1.5"),
    },
    "zoom": {
        "width": 4096,
        "height": 4096,
        "max_iter": 5000,
        "args": (
            "--re-min", "-0.745143887", "--re-max", "-0.742143887",
            "--im-min", "0.130325904", "--im-max", "0.133325904",
        ),
    },
}
DEFAULT_SIDES = (4096, 8192, 16384)
# Nucleos CUDA FP32 por SM, por compute capability (valores da arquitetura).
CORES_PER_SM = {
    (6, 0): 64, (6, 1): 128, (7, 0): 64, (7, 5): 64,
    (8, 0): 64, (8, 6): 128, (8, 9): 128, (9, 0): 128,
}
CUDA_CONTEXT_MARGIN_MIB = 300

TIMING_RE = re.compile(
    r"tempo_amostra=(\d+) h2d_ms=([0-9.eE+-]+) kernel_ms=([0-9.eE+-]+) "
    r"d2h_ms=([0-9.eE+-]+) total_ms=([0-9.eE+-]+)"
)
FBC_RE = re.compile(
    r"fbc_amostra=(\d+) blocos=(\d+) ciclos_min=(\d+) ciclos_max=(\d+) "
    r"(?:ciclos_media=([0-9.eE+-]+) )?fbc=([0-9.eE+-]+)"
)
VALIDATION_RE = re.compile(
    r"Validacao: total=(\d+), divergentes=(\d+) \(([0-9.]+)%\), "
    r"max_diff=(-?\d+) \[(APROVADO|REPROVADO)\]"
)
INFO_SMS_RE = re.compile(r"Multiprocessadores\(SMs\): (\d+)")
INFO_CC_RE = re.compile(r"Capacidade de computa\S*: (\d+)\.(\d+)")


# ---------------------------------------------------------------- utilitarios

def ensure_cuda_path():
    current = os.environ.get("PATH", "")
    if shutil.which("nvcc", path=current):
        return
    for candidate in (Path("/usr/local/cuda/bin"), Path("/usr/local/cuda-13.5/bin")):
        if candidate.is_dir():
            os.environ["PATH"] = str(candidate) + os.pathsep + current
            if shutil.which("nvcc", path=os.environ["PATH"]):
                return
    raise RuntimeError("nvcc nao encontrado. Instale/configure o CUDA Toolkit no Ubuntu/WSL.")


def run_logged(label, command, log_path, cwd=REPO_DIR, env=None, check=True):
    command = [str(part) for part in command]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    printable = shlex.join(command)
    print(f"\n[{label}]\n$ {printable}", flush=True)
    output = []
    with log_path.open("w", encoding="utf-8", newline="") as log:
        log.write(f"$ {printable}\n")
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            output.append(line)
        return_code = process.wait()
        log.write(f"\nexit_code={return_code}\n")
    if check and return_code != 0:
        raise RuntimeError(f"Comando falhou ({return_code}): {printable}; log: {log_path}")
    return "".join(output), return_code


def classify(output, return_code, parsed_ok):
    """Status de uma execucao: ok, erro_memoria, erro_timeout_gpu, saida_incompleta, falhou."""
    if return_code == 0 and parsed_ok:
        return "ok"
    low = output.lower()
    if "out of memory" in low or "falha ao alocar" in low:
        return "erro_memoria"
    if "launch timed out" in low or "launch failed" in low:
        return "erro_timeout_gpu"
    if return_code == 0:
        return "saida_incompleta"
    return "falhou"


def git_value(*args):
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_DIR), *args],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "indisponivel"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ratio(numerator, denominator):
    if numerator in ("", None) or not denominator:
        return ""
    return numerator / denominator


def deviation(values):
    return stdev(values) if len(values) > 1 else 0.0


def gpu_free_mib():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        )
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def host_available_mib():
    try:
        with open("/proc/meminfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


# ------------------------------------------------------------------- ambiente

def write_environment(out_dir, arch, factor_sm, reps, warmup, sides, reps_res, reps_serial_big):
    out_file = out_dir / "ambiente.txt"
    source_files = (
        CUDA_DIR / "Makefile",
        CUDA_DIR / "codigo/comum/mandelbrot.c",
        CUDA_DIR / "codigo/comum/mandelbrot.h",
        CUDA_DIR / "codigo/comum/mandelbrot_io.c",
        CUDA_DIR / "codigo/comum/mandelbrot_io.h",
        CUDA_DIR / "codigo/serial/mandelbrot_serial.c",
        CUDA_DIR / "codigo/cuda/mandelbrot_cuda.cu",
        CUDA_DIR / "codigo/cuda/mandelbrot_cuda.h",
        CUDA_DIR / "codigo/cuda/mandelbrot_cuda_main.c",
        Path(__file__).resolve(),
    )
    status = git_value("status", "--porcelain")
    head = git_value("rev-parse", "HEAD")
    branch = git_value("branch", "--show-current")
    with out_file.open("w", encoding="utf-8") as stream:
        stream.write(f"data_local={datetime.now().astimezone().isoformat()}\n")
        stream.write(f"branch={branch}\nhead={head}\n")
        stream.write(f"worktree_sujo={'sim' if status else 'nao'}\n")
        stream.write(f"arch={arch}\nfator_sm={factor_sm}\nwarmup={warmup}\nreps={reps}\n")
        stream.write(f"lados_resolucao={','.join(str(s) for s in sides)}\n")
        stream.write(f"reps_resolucao={reps_res}\nreps_serial_grande={reps_serial_big}\n")
        stream.write("\nSHA-256 dos arquivos usados:\n")
        for path in source_files:
            if path.is_file():
                stream.write(f"{path.relative_to(REPO_DIR)} {sha256(path)}\n")
            else:
                stream.write(f"{path.relative_to(REPO_DIR)} AUSENTE\n")
    print(f"\nAmbiente e identificacao do codigo: {out_file}", flush=True)
    for command, name in (
        (["nvidia-smi"], "nvidia-smi.log"),
        (["nvcc", "--version"], "nvcc-version.log"),
        (["lscpu"], "lscpu.log"),
        (["free", "-h"], "memoria.log"),
        (["lsb_release", "-a"], "ubuntu.log"),
    ):
        run_logged(f"Ambiente: {name}", command, out_dir / "logs" / name, check=False)


def snapshot_gpu_state(out_dir, tag):
    """Clocks e temperatura, para detectar throttling entre o inicio e o fim."""
    run_logged(
        f"Clocks e temperatura ({tag})",
        ["nvidia-smi", "-q", "-d", "CLOCK,TEMPERATURE"],
        out_dir / "logs" / f"clocks_temp_{tag}.log",
        check=False,
    )


def read_gpu_info(out_dir):
    info = {"sms": None, "cc": None, "nucleos_por_sm": None, "nucleos": None}
    log = out_dir / "logs" / "info_gpu.log"
    if not log.is_file():
        return info
    text = log.read_text(encoding="utf-8", errors="replace")
    sms = INFO_SMS_RE.search(text)
    cc = INFO_CC_RE.search(text)
    if sms:
        info["sms"] = int(sms.group(1))
    if cc:
        info["cc"] = (int(cc.group(1)), int(cc.group(2)))
        info["nucleos_por_sm"] = CORES_PER_SM.get(info["cc"])
    if info["sms"] and info["nucleos_por_sm"]:
        info["nucleos"] = info["sms"] * info["nucleos_por_sm"]
    return info


def append_gpu_info(out_dir, info):
    with (out_dir / "ambiente.txt").open("a", encoding="utf-8") as stream:
        stream.write("\nDenominadores de eficiencia (ver relatorio, Secao 2):\n")
        stream.write(f"compute_capability={info['cc']}\n")
        stream.write(f"sms={info['sms']}\n")
        stream.write(f"nucleos_cuda_por_sm={info['nucleos_por_sm']}\n")
        stream.write(f"nucleos_cuda_total={info['nucleos']}\n")


def case_args(case):
    return [
        "--largura", str(case["width"]),
        "--altura", str(case["height"]),
        "--max-iter", str(case["max_iter"]),
        *case["args"],
    ]


def side_case(side):
    return {**CASES["padrao"], "width": side, "height": side}


# ------------------------------------------------------------------ validacao

def parse_validation(output):
    match = VALIDATION_RE.search(output)
    if not match:
        return None
    return {
        "pixels": int(match.group(1)),
        "divergentes": int(match.group(2)),
        "divergentes_pct": float(match.group(3)),
        "max_diff": int(match.group(4)),
        "status": match.group(5),
    }


def judge_validation(valid):
    """Retorna (igualdade_exata, criterio_5_5) como 'sim'/'nao'."""
    exact = "sim" if valid["divergentes"] == 0 else "nao"
    ok = valid["divergentes_pct"] <= 0.01 and abs(valid["max_diff"]) <= 1
    return exact, ("sim" if ok else "nao")


def collect_validations(exe, out_dir, factor_sm, falhas):
    path = out_dir / "validacao.csv"
    fields = [
        "caso", "modo", "largura", "altura", "max_iter", "bloco_x", "bloco_y",
        "blocos_fbc", "ciclos_min", "ciclos_max", "ciclos_media", "fbc",
        "pixels", "divergentes", "divergentes_pct", "max_diff", "status",
        "igualdade_exata", "criterio_5_5", "exit_code",
    ]
    small = {
        "width": 17, "height": 11, "max_iter": 200,
        "args": ("--re-min", "-2", "--re-max", "1", "--im-min", "-1.5", "--im-max", "1.5"),
    }
    cases = [("bordas_17x11", small)] + list(CASES.items())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case_name, case in cases:
            for mode in MODES:
                bx, by = (8, 8) if case_name == "bordas_17x11" else (16, 16)
                args = [
                    exe, *case_args(case), "--bloco-x", str(bx), "--bloco-y", str(by),
                    "--modo", mode, "--fator-sm", str(factor_sm), "--medir-fbc",
                    "--validar", "--no-write", "--warmup", "0", "--reps", "1",
                ]
                stem = f"validacao_{case_name}_{mode}"
                output, rc = run_logged(stem, args, out_dir / "logs" / f"{stem}.log", check=False)
                valid = parse_validation(output)
                fbc = FBC_RE.search(output)
                row = {
                    "caso": case_name, "modo": mode,
                    "largura": case["width"], "altura": case["height"],
                    "max_iter": case["max_iter"], "bloco_x": bx, "bloco_y": by,
                    "exit_code": rc,
                }
                if fbc:
                    row.update(
                        blocos_fbc=int(fbc.group(2)), ciclos_min=int(fbc.group(3)),
                        ciclos_max=int(fbc.group(4)), ciclos_media=fbc.group(5) or "",
                        fbc=float(fbc.group(6)),
                    )
                if valid:
                    row.update(valid)
                    row["igualdade_exata"], row["criterio_5_5"] = judge_validation(valid)
                else:
                    row["status"] = classify(output, rc, False)
                writer.writerow(row)
                stream.flush()

                if not valid:
                    falhas.append(f"FALHA {stem}: sem linha de validacao (status={row['status']}, exit={rc})")
                elif row["criterio_5_5"] != "sim":
                    falhas.append(f"FALHA {stem}: fora do criterio 5.5 "
                                  f"({valid['divergentes_pct']}% , max_diff={valid['max_diff']})")
                elif row["igualdade_exata"] != "sim":
                    falhas.append(f"AVISO {stem}: dentro do criterio 5.5, mas nao exata "
                                  f"({valid['divergentes']} pixels divergentes)")
                if not fbc:
                    falhas.append(f"FALHA {stem}: medicao de FBC ausente")
                elif row["ciclos_min"] <= 0 or row["ciclos_max"] <= 0:
                    falhas.append(f"FALHA {stem}: FBC com ciclos nulos")
    return path


def collect_fma_diagnostic(exe, out_dir, falhas):
    path = out_dir / "diagnostico_fma.csv"
    fields = [
        "caso", "largura", "altura", "max_iter", "pixels", "divergentes",
        "divergentes_pct", "max_diff", "status", "igualdade_exata", "criterio_5_5", "exit_code",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case_name, case in CASES.items():
            stem = f"diagnostico_fma_{case_name}"
            output, rc = run_logged(
                stem,
                [exe, *case_args(case), "--validar", "--no-write", "--warmup", "0", "--reps", "1"],
                out_dir / "logs" / f"{stem}.log",
                check=False,
            )
            valid = parse_validation(output)
            row = {
                "caso": case_name, "largura": case["width"], "altura": case["height"],
                "max_iter": case["max_iter"], "exit_code": rc,
            }
            if valid:
                row.update(valid)
                row["igualdade_exata"], row["criterio_5_5"] = judge_validation(valid)
            else:
                row["status"] = classify(output, rc, False)
                falhas.append(f"FALHA {stem}: sem linha de validacao (status={row['status']}, exit={rc})")
            writer.writerow(row)
            stream.flush()
    return path


# --------------------------------------------------------------------- serial

def run_serial_once(exe, case, label, work, env, out_dir):
    output, rc = run_logged(
        label, [exe, *case_args(case)], out_dir / "logs" / f"{label}.log",
        cwd=work, env=env, check=False,
    )
    generation = re.search(r"Tempo de geracao: ([0-9.]+) segundos", output)
    writing = re.search(r"Tempo de escrita: ([0-9.]+) segundos", output)
    status = classify(output, rc, generation is not None)
    return (
        float(generation.group(1)) if generation else "",
        float(writing.group(1)) if writing else "",
        status, rc,
    )


def serial_env():
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_DYNAMIC"] = "FALSE"
    return env


def make_serial_workdir(temp):
    work = Path(temp)
    (work / "saidas/matrizes").mkdir(parents=True)
    (work / "saidas/imagens").mkdir(parents=True)
    return work


def collect_serial_baseline(exe, out_dir, reps, falhas):
    path = out_dir / "baseline_serial.csv"
    fields = [
        "caso", "largura", "altura", "max_iter", "execucao", "aquecimento",
        "geracao_s", "escrita_s", "status", "exit_code",
    ]
    env = serial_env()
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        with tempfile.TemporaryDirectory(prefix="mandelbrot_serial_baseline_") as temp:
            work = make_serial_workdir(temp)
            for case_name, case in CASES.items():
                for run_number in range(reps + 1):
                    warmup = run_number == 0
                    label = f"serial_{case_name}_{'aquecimento' if warmup else run_number}"
                    gen, wr, status, rc = run_serial_once(exe, case, label, work, env, out_dir)
                    writer.writerow({
                        "caso": case_name, "largura": case["width"], "altura": case["height"],
                        "max_iter": case["max_iter"],
                        "execucao": "aquecimento" if warmup else run_number,
                        "aquecimento": int(warmup), "geracao_s": gen, "escrita_s": wr,
                        "status": status, "exit_code": rc,
                    })
                    stream.flush()
                    if status != "ok":
                        falhas.append(f"FALHA {label}: status={status}, exit={rc}")
    return path


def collect_serial_resolution(exe, out_dir, sides, reps, falhas):
    """Serial nos lados maiores que 4096 (o de 4096 ja esta em baseline_serial.csv)."""
    path = out_dir / "baseline_serial_resolucao.csv"
    fields = [
        "lado", "largura", "altura", "max_iter", "execucao",
        "geracao_s", "escrita_s", "status", "exit_code",
    ]
    env = serial_env()
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for side in sides:
            if side <= 4096:
                continue
            case = side_case(side)
            bytes_matrix = side * side * 4
            need_disk_mib = int(bytes_matrix * 1.25 / (1024 * 1024) * 1.1) + 64
            free_disk_mib = shutil.disk_usage(tempfile.gettempdir()).free // (1024 * 1024)
            free_host = host_available_mib()
            skip = ""
            if free_disk_mib < need_disk_mib:
                skip = "pulado_disco"
            elif free_host is not None and free_host < bytes_matrix // (1024 * 1024) + 256:
                skip = "pulado_memoria"
            if skip:
                writer.writerow({
                    "lado": side, "largura": side, "altura": side,
                    "max_iter": case["max_iter"], "status": skip,
                })
                stream.flush()
                falhas.append(f"FALHA serial_{side}: {skip}")
                continue
            with tempfile.TemporaryDirectory(prefix="mandelbrot_serial_res_") as temp:
                work = make_serial_workdir(temp)
                for run_number in range(1, reps + 1):
                    label = f"serial_resolucao_{side}_{run_number}"
                    gen, wr, status, rc = run_serial_once(exe, case, label, work, env, out_dir)
                    writer.writerow({
                        "lado": side, "largura": side, "altura": side,
                        "max_iter": case["max_iter"], "execucao": run_number,
                        "geracao_s": gen, "escrita_s": wr, "status": status, "exit_code": rc,
                    })
                    stream.flush()
                    if status != "ok":
                        falhas.append(f"FALHA {label}: status={status}, exit={rc}")
    return path


# ----------------------------------------------------------------------- CUDA

def collect_cuda_runs(exe, out_dir, factor_sm, reps, warmup, falhas):
    path = out_dir / "resultados_cuda.csv"
    fields = [
        "caso", "modo", "largura", "altura", "max_iter", "bloco_x", "bloco_y",
        "fator_sm", "repeticao", "blocos_fbc", "ciclos_min", "ciclos_max",
        "ciclos_media", "fbc", "h2d_ms", "kernel_ms", "d2h_ms", "total_ms",
        "status", "exit_code",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case_name, case in CASES.items():
            for mode in MODES:
                geometries = BLOCKS if mode == "basico" else ((16, 16),)
                for bx, by in geometries:
                    stem = f"{case_name}_{mode}_b{bx}x{by}"
                    args = [
                        exe, *case_args(case), "--bloco-x", str(bx), "--bloco-y", str(by),
                        "--modo", mode, "--fator-sm", str(factor_sm), "--medir-fbc",
                        "--no-write", "--warmup", str(warmup), "--reps", str(reps),
                    ]
                    output, rc = run_logged(stem, args, out_dir / "logs" / f"{stem}.log", check=False)
                    timings = {int(m[1]): m for m in TIMING_RE.finditer(output)}
                    fbcs = {int(m[1]): m for m in FBC_RE.finditer(output)}
                    base = {
                        "caso": case_name, "modo": mode,
                        "largura": case["width"], "altura": case["height"],
                        "max_iter": case["max_iter"], "bloco_x": bx, "bloco_y": by,
                        "fator_sm": factor_sm, "exit_code": rc,
                    }
                    complete = rc == 0 and len(timings) == reps and len(fbcs) == reps
                    if not complete:
                        status = classify(output, rc, False)
                        writer.writerow({**base, "status": status})
                        stream.flush()
                        falhas.append(
                            f"FALHA {stem}: status={status}, exit={rc}, "
                            f"amostras de tempo={len(timings)}, de FBC={len(fbcs)}"
                        )
                        continue
                    for rep in range(1, reps + 1):
                        t = timings[rep]
                        f = fbcs[rep]
                        writer.writerow({
                            **base, "repeticao": rep,
                            "blocos_fbc": int(f.group(2)),
                            "ciclos_min": int(f.group(3)), "ciclos_max": int(f.group(4)),
                            "ciclos_media": f.group(5) or "", "fbc": float(f.group(6)),
                            "h2d_ms": float(t.group(2)), "kernel_ms": float(t.group(3)),
                            "d2h_ms": float(t.group(4)), "total_ms": float(t.group(5)),
                            "status": "ok",
                        })
                        stream.flush()
    return path


def collect_resolution_runs(exe, out_dir, sides, factor_sm, reps, warmup, falhas):
    """Escalabilidade fraca: caso padrao, modo basico 16x16, lados crescentes."""
    path = out_dir / "resultados_resolucao.csv"
    fields = [
        "caso", "modo", "lado", "largura", "altura", "max_iter", "bloco_x", "bloco_y",
        "repeticao", "h2d_ms", "kernel_ms", "d2h_ms", "total_ms", "status", "exit_code",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for side in sides:
            case = side_case(side)
            base = {
                "caso": "padrao", "modo": "basico", "lado": side,
                "largura": side, "altura": side, "max_iter": case["max_iter"],
                "bloco_x": 16, "bloco_y": 16,
            }
            bytes_matrix = side * side * 4
            need_gpu = bytes_matrix // (1024 * 1024) + CUDA_CONTEXT_MARGIN_MIB
            need_host = bytes_matrix // (1024 * 1024) + 256
            free_gpu = gpu_free_mib()
            free_host = host_available_mib()
            skip = ""
            if free_gpu is not None and free_gpu < need_gpu:
                skip = "pulado_memoria"
            elif free_host is not None and free_host < need_host:
                skip = "pulado_memoria"
            if skip:
                writer.writerow({**base, "status": skip})
                stream.flush()
                falhas.append(
                    f"FALHA resolucao_{side}: {skip} (GPU livre={free_gpu} MiB, "
                    f"necessario~{need_gpu}; host livre={free_host} MiB, necessario~{need_host})"
                )
                continue
            stem = f"resolucao_{side}_basico_b16x16"
            args = [
                exe, *case_args(case), "--bloco-x", "16", "--bloco-y", "16",
                "--modo", "basico", "--fator-sm", str(factor_sm),
                "--no-write", "--warmup", str(warmup), "--reps", str(reps),
            ]
            output, rc = run_logged(stem, args, out_dir / "logs" / f"{stem}.log", check=False)
            timings = {int(m[1]): m for m in TIMING_RE.finditer(output)}
            if rc != 0 or len(timings) != reps:
                status = classify(output, rc, False)
                writer.writerow({**base, "status": status, "exit_code": rc})
                stream.flush()
                falhas.append(f"FALHA {stem}: status={status}, exit={rc}, amostras={len(timings)}")
                continue
            for rep in range(1, reps + 1):
                t = timings[rep]
                writer.writerow({
                    **base, "repeticao": rep,
                    "h2d_ms": float(t.group(2)), "kernel_ms": float(t.group(3)),
                    "d2h_ms": float(t.group(4)), "total_ms": float(t.group(5)),
                    "status": "ok", "exit_code": rc,
                })
                stream.flush()
    return path


def collect_strong_scaling(exe, collection_dir, factors, reps, warmup):
    """Acrescenta varredura do fator de blocos/SM ao CSV da coleta existente."""
    path = collection_dir / "resultados_cuda.csv"
    if not path.is_file():
        raise RuntimeError(f"CSV CUDA da coleta-base nao encontrado: {path}")
    required = {
        "caso", "modo", "largura", "altura", "max_iter", "bloco_x", "bloco_y",
        "fator_sm", "repeticao", "blocos_fbc", "ciclos_min", "ciclos_max",
        "ciclos_media", "fbc", "h2d_ms", "kernel_ms", "d2h_ms", "total_ms",
        "status", "exit_code",
    }
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != required:
            raise RuntimeError("Cabecalho inesperado em resultados_cuda.csv; nao anexei dados.")
        existing = list(reader)
    serial_path = collection_dir / "baseline_serial.csv"
    serial_rows = read_csv(serial_path)
    baseline = [
        float(row["geracao_s"]) for row in serial_rows
        if row["caso"] == "padrao" and row["aquecimento"] == "0"
        and row["status"] == "ok" and row["geracao_s"]
    ]
    if not baseline:
        raise RuntimeError(f"Baseline serial padrao valido nao encontrado em {serial_path}")
    baseline_seconds = median(baseline)
    already_recorded = {
        (int(row["fator_sm"]), int(row["repeticao"]))
        for row in existing
        if row["caso"] == "escalabilidade_forte" and row["status"] == "ok"
        and row["fator_sm"] and row["repeticao"]
    }
    # Preserve exactly the established CSV column order.
    fields = [
        "caso", "modo", "largura", "altura", "max_iter", "bloco_x", "bloco_y",
        "fator_sm", "repeticao", "blocos_fbc", "ciclos_min", "ciclos_max",
        "ciclos_media", "fbc", "h2d_ms", "kernel_ms", "d2h_ms", "total_ms",
        "status", "exit_code",
    ]
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        for factor in factors:
            stem = f"forte_dinamico_fator_sm_{factor}"
            output, rc = run_logged(
                stem,
                [exe, *case_args(CASES["padrao"]), "--bloco-x", "16", "--bloco-y", "16",
                 "--modo", "dinamico", "--fator-sm", str(factor), "--no-write",
                 "--warmup", str(warmup), "--reps", str(reps)],
                collection_dir / "logs" / f"{stem}.log", check=False,
            )
            timings = {int(match[1]): match for match in TIMING_RE.finditer(output)}
            for rep in range(1, reps + 1):
                if (factor, rep) in already_recorded:
                    continue
                base = {
                    "caso": "escalabilidade_forte", "modo": "dinamico",
                    "largura": 4096, "altura": 4096, "max_iter": 1000,
                    "bloco_x": 16, "bloco_y": 16, "fator_sm": factor,
                    "repeticao": rep, "exit_code": rc,
                }
                if rc != 0 or rep not in timings:
                    writer.writerow({**base, "status": classify(output, rc, False)})
                    continue
                timing = timings[rep]
                writer.writerow({
                    **base, "h2d_ms": float(timing.group(2)),
                    "kernel_ms": float(timing.group(3)), "d2h_ms": float(timing.group(4)),
                    "total_ms": float(timing.group(5)), "status": "ok",
                })
                print(
                    f"forte fator_sm={factor} repeticao={rep} "
                    f"kernel_ms={timing.group(3)} total_ms={timing.group(5)} "
                    f"speedup_kernel={baseline_seconds * 1000 / float(timing.group(3)):.4f}",
                    flush=True,
                )
            stream.flush()
    return path


def collect_kernel_resources(exe, out_dir):
    """Registradores e memoria compartilhada por kernel (Discussao do modelo)."""
    if shutil.which("cuobjdump") is None:
        print("\ncuobjdump nao encontrado; recursos do kernel nao registrados.", flush=True)
        return
    run_logged(
        "Recursos do kernel (cuobjdump)",
        ["cuobjdump", "--dump-resource-usage", exe],
        out_dir / "logs" / "recursos_kernel.log",
        check=False,
    )


# --------------------------------------------------------------------- resumos

def baseline_medians(out_dir):
    by_case = {}
    rows = read_csv(out_dir / "baseline_serial.csv")
    for case in CASES:
        values = [float(r["geracao_s"]) for r in rows
                  if r["caso"] == case and r["aquecimento"] == "0" and r["status"] == "ok"]
        if values:
            by_case[case] = median(values)
    by_side = {}
    if "padrao" in by_case:
        by_side[4096] = by_case["padrao"]
    big = {}
    for r in read_csv(out_dir / "baseline_serial_resolucao.csv"):
        if r["status"] == "ok" and r["geracao_s"] != "":
            big.setdefault(int(r["lado"]), []).append(float(r["geracao_s"]))
    for side, values in big.items():
        by_side[side] = median(values)
    return by_case, by_side


def write_summary(out_dir, gpu):
    by_case, _ = baseline_medians(out_dir)
    groups = {}
    for row in read_csv(out_dir / "resultados_cuda.csv"):
        if row["status"] != "ok":
            continue
        key = (row["caso"], row["modo"], row["bloco_x"], row["bloco_y"], row["fator_sm"])
        groups.setdefault(key, []).append(row)

    fields = [
        "caso", "modo", "largura", "altura", "max_iter", "bloco_x", "bloco_y", "fator_sm", "repeticoes",
        "fbc_mediana", "fbc_min", "fbc_max", "ciclos_max_sobre_media_mediana",
        "kernel_ms_mediana", "kernel_ms_min", "kernel_ms_max", "kernel_ms_desvio",
        "total_ms_mediana", "total_ms_min", "total_ms_max", "total_ms_desvio",
        "baseline_serial_s_mediana", "speedup_kernel", "speedup_total",
        "sms", "nucleos_cuda",
        "eficiencia_sm_kernel", "eficiencia_sm_total",
        "eficiencia_nucleos_kernel", "eficiencia_nucleos_total",
    ]
    path = out_dir / "resumo_cuda.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (case, mode, bx, by, factor_sm), rows in sorted(groups.items()):
            kernels = [float(r["kernel_ms"]) for r in rows]
            totals = [float(r["total_ms"]) for r in rows]
            fbcs = [float(r["fbc"]) for r in rows if r["fbc"] != ""]
            max_media = []
            for r in rows:
                media = to_float(r["ciclos_media"])
                if media and media > 0:
                    max_media.append(float(r["ciclos_max"]) / media)
            serial = by_case.get("padrao" if case == "escalabilidade_forte" else case, "")
            kernel_median = median(kernels)
            total_median = median(totals)
            sp_kernel = (serial * 1000 / kernel_median) if serial != "" else ""
            sp_total = (serial * 1000 / total_median) if serial != "" else ""
            writer.writerow({
                "caso": case, "modo": mode,
                "largura": rows[0]["largura"], "altura": rows[0]["altura"],
                "max_iter": rows[0]["max_iter"], "bloco_x": bx, "bloco_y": by,
                "fator_sm": factor_sm,
                "repeticoes": len(rows),
                "fbc_mediana": median(fbcs) if fbcs else "",
                "fbc_min": min(fbcs) if fbcs else "", "fbc_max": max(fbcs) if fbcs else "",
                "ciclos_max_sobre_media_mediana": median(max_media) if max_media else "",
                "kernel_ms_mediana": kernel_median, "kernel_ms_min": min(kernels),
                "kernel_ms_max": max(kernels), "kernel_ms_desvio": deviation(kernels),
                "total_ms_mediana": total_median, "total_ms_min": min(totals),
                "total_ms_max": max(totals), "total_ms_desvio": deviation(totals),
                "baseline_serial_s_mediana": serial,
                "speedup_kernel": sp_kernel, "speedup_total": sp_total,
                "sms": gpu["sms"] or "", "nucleos_cuda": gpu["nucleos"] or "",
                "eficiencia_sm_kernel": ratio(sp_kernel, gpu["sms"]),
                "eficiencia_sm_total": ratio(sp_total, gpu["sms"]),
                "eficiencia_nucleos_kernel": ratio(sp_kernel, gpu["nucleos"]),
                "eficiencia_nucleos_total": ratio(sp_total, gpu["nucleos"]),
            })
    return path


def write_resolution_summary(out_dir, gpu):
    _, serial_by_side = baseline_medians(out_dir)
    by_side = {}
    for row in read_csv(out_dir / "resultados_resolucao.csv"):
        by_side.setdefault(int(row["lado"]), []).append(row)

    fields = [
        "lado", "pixels", "status", "repeticoes",
        "h2d_ms_mediana", "kernel_ms_mediana", "d2h_ms_mediana", "total_ms_mediana",
        "kernel_ms_desvio", "total_ms_desvio",
        "d2h_fracao_total_mediana", "kernel_fracao_total_mediana",
        "razao_pixels_vs_4096", "razao_kernel_vs_4096",
        "baseline_serial_s_mediana", "speedup_kernel", "speedup_total",
        "eficiencia_sm_kernel", "eficiencia_sm_total",
        "eficiencia_nucleos_kernel", "eficiencia_nucleos_total",
    ]
    ref_kernel = None
    if 4096 in by_side:
        ok4096 = [float(r["kernel_ms"]) for r in by_side[4096] if r["status"] == "ok"]
        if ok4096:
            ref_kernel = median(ok4096)

    path = out_dir / "resumo_resolucao.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for side in sorted(by_side):
            rows = by_side[side]
            ok = [r for r in rows if r["status"] == "ok"]
            pixels = side * side
            if not ok:
                writer.writerow({"lado": side, "pixels": pixels, "status": rows[0]["status"]})
                continue
            h2d = [float(r["h2d_ms"]) for r in ok]
            kern = [float(r["kernel_ms"]) for r in ok]
            d2h = [float(r["d2h_ms"]) for r in ok]
            tot = [float(r["total_ms"]) for r in ok]
            d2h_frac = [d / t for d, t in zip(d2h, tot) if t > 0]
            kern_frac = [k / t for k, t in zip(kern, tot) if t > 0]
            kernel_median = median(kern)
            total_median = median(tot)
            serial = serial_by_side.get(side, "")
            sp_kernel = (serial * 1000 / kernel_median) if serial != "" else ""
            sp_total = (serial * 1000 / total_median) if serial != "" else ""
            writer.writerow({
                "lado": side, "pixels": pixels, "status": "ok", "repeticoes": len(ok),
                "h2d_ms_mediana": median(h2d), "kernel_ms_mediana": kernel_median,
                "d2h_ms_mediana": median(d2h), "total_ms_mediana": total_median,
                "kernel_ms_desvio": deviation(kern), "total_ms_desvio": deviation(tot),
                "d2h_fracao_total_mediana": median(d2h_frac) if d2h_frac else "",
                "kernel_fracao_total_mediana": median(kern_frac) if kern_frac else "",
                "razao_pixels_vs_4096": pixels / (4096 * 4096),
                "razao_kernel_vs_4096": (kernel_median / ref_kernel) if ref_kernel else "",
                "baseline_serial_s_mediana": serial,
                "speedup_kernel": sp_kernel, "speedup_total": sp_total,
                "eficiencia_sm_kernel": ratio(sp_kernel, gpu["sms"]),
                "eficiencia_sm_total": ratio(sp_total, gpu["sms"]),
                "eficiencia_nucleos_kernel": ratio(sp_kernel, gpu["nucleos"]),
                "eficiencia_nucleos_total": ratio(sp_total, gpu["nucleos"]),
            })
    return path


# --------------------------------------------------------------------- imagens

def convert_pgm_to_png(pgm_path, png_path):
    data = pgm_path.read_bytes()
    header = re.match(rb"P5\n(\d+)[ \t\n]+(\d+)\n255\n", data)
    if not header:
        raise RuntimeError(f"Cabecalho PGM inesperado: {pgm_path}")
    width, height = int(header.group(1)), int(header.group(2))
    pixels = data[header.end():]
    if len(pixels) != width * height:
        raise RuntimeError(f"Quantidade de pixels incorreta em {pgm_path}")

    def chunk(kind, payload):
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    scanlines = b"".join(
        b"\x00" + pixels[row * width:(row + 1) * width]
        for row in range(height)
    )
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanlines, level=6))
        + chunk(b"IEND", b"")
    )
    png_path.write_bytes(png)


def collect_output_images(exe, out_dir, make_png, falhas):
    path = out_dir / "gravacao_imagens.csv"
    image_dir = out_dir / "imagens"
    image_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "caso", "modo", "largura", "altura", "max_iter", "bloco_x", "bloco_y",
        "escrita_ms", "pgm", "png", "status", "exit_code",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case_name, case in CASES.items():
            pgm_path = image_dir / f"mandelbrot_{case_name}.pgm"
            png_path = image_dir / f"mandelbrot_{case_name}.png"
            stem = f"gravacao_{case_name}"
            with tempfile.TemporaryDirectory(prefix="mandelbrot_bin_", dir=out_dir) as temp:
                bin_path = Path(temp) / f"mandelbrot_{case_name}.bin"
                output, rc = run_logged(
                    stem,
                    [
                        exe, *case_args(case), "--bloco-x", "16", "--bloco-y", "16",
                        "--modo", "basico", "--saida-bin", bin_path,
                        "--saida-pgm", pgm_path, "--warmup", "0", "--reps", "1",
                    ],
                    out_dir / "logs" / f"{stem}.log",
                    check=False,
                )
            escrita = re.search(r"escrita_ms=([0-9.eE+-]+)", output)
            status = classify(output, rc, escrita is not None)
            png_rel = ""
            if status == "ok" and make_png:
                try:
                    convert_pgm_to_png(pgm_path, png_path)
                    png_rel = str(png_path.relative_to(out_dir))
                except (OSError, RuntimeError) as error:
                    falhas.append(f"FALHA {stem}: conversao para PNG ({error})")
            if status != "ok":
                falhas.append(f"FALHA {stem}: status={status}, exit={rc}")
            writer.writerow({
                "caso": case_name, "modo": "basico", "largura": case["width"],
                "altura": case["height"], "max_iter": case["max_iter"],
                "bloco_x": 16, "bloco_y": 16,
                "escrita_ms": float(escrita.group(1)) if escrita else "",
                "pgm": pgm_path.relative_to(out_dir) if pgm_path.is_file() else "",
                "png": png_rel, "status": status, "exit_code": rc,
            })
            stream.flush()
    return path, image_dir


# ------------------------------------------------------------------------ main

def parse_sides(text):
    try:
        sides = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("--lados deve ser uma lista de inteiros, ex.: 4096,8192,16384")
    if not sides or any(side < 1 for side in sides):
        raise argparse.ArgumentTypeError("--lados deve conter inteiros positivos")
    return sorted(set(sides))


def parse_factors(text):
    try:
        factors = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("--fatores-sm deve ser uma lista, ex.: 1,2,4,8,16")
    if not factors or any(factor < 1 for factor in factors):
        raise argparse.ArgumentTypeError("--fatores-sm deve conter inteiros positivos")
    return sorted(set(factors))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--fase", choices=("completa", "resolucao", "forte"), default="completa",
        help="coleta completa, somente resolucoes, ou somente escalabilidade forte",
    )
    parser.add_argument("--coleta-base", type=Path,
                        help="pasta da coleta concluida a reutilizar na fase --fase forte")
    parser.add_argument("--fatores-sm", type=parse_factors, default=[1, 2, 4, 8, 16],
                        help="blocos persistentes por SM na fase forte (padrao: 1,2,4,8,16)")
    parser.add_argument("--arch", default="sm_75", help="arquitetura CUDA da GPU (padrao: sm_75, GTX 1650)")
    parser.add_argument("--fator-sm", type=int, default=4, help="blocos persistentes por SM (padrao: 4)")
    parser.add_argument("--reps", type=int, default=5, help="repeticoes CUDA e serial em 4096 (padrao: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="aquecimentos CUDA (padrao: 1)")
    parser.add_argument("--lados", type=parse_sides, default=list(DEFAULT_SIDES),
                        help="lados da fase de resolucao (padrao: 4096,8192,16384)")
    parser.add_argument("--reps-resolucao", type=int, default=3,
                        help="repeticoes CUDA na fase de resolucao (padrao: 3)")
    parser.add_argument("--reps-serial-grande", type=int, default=1,
                        help="repeticoes do serial em lados > 4096 (padrao: 1)")
    parser.add_argument("--sem-serial-grande", action="store_true",
                        help="nao mede o serial em lados > 4096 (sem speedup nesses tamanhos)")
    parser.add_argument("--png", action="store_true", help="converte os PGM em PNG (padrao: desligado)")
    args = parser.parse_args()
    if args.fase == "forte" and args.coleta_base is None:
        parser.error("--fase forte requer --coleta-base com a pasta da coleta concluida")
    if (args.reps < 1 or args.warmup < 0 or args.fator_sm < 1
            or args.reps_resolucao < 1 or args.reps_serial_grande < 1):
        parser.error("reps, reps-resolucao, reps-serial-grande e fator-sm devem ser positivos; "
                     "warmup nao pode ser negativo")

    ensure_cuda_path()
    for tool in ("make", "nvidia-smi"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Comando necessario nao encontrado: {tool}")

    falhas = []
    if args.fase == "forte":
        collection_dir = args.coleta_base.expanduser().resolve()
        exe = CUDA_DIR / "compilacao" / "mandelbrot_cuda"
        if not exe.is_file():
            raise RuntimeError(f"Executavel CUDA nao encontrado: {exe}. Compile o alvo cuda primeiro.")
        print(f"Anexando somente a fase forte em: {collection_dir / 'resultados_cuda.csv'}", flush=True)
        output_csv = collect_strong_scaling(exe, collection_dir, args.fatores_sm, args.reps, args.warmup)
        summary_csv = write_summary(collection_dir, read_gpu_info(collection_dir))
        print(f"Dados adicionados sem substituir linhas existentes: {output_csv}", flush=True)
        print(f"Resumo atualizado: {summary_csv}", flush=True)
        return
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    out_dir = EXPERIMENTS_DIR / "medicoes" / f"coleta_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\nResultados serao gravados em: {out_dir}\n", flush=True)
    write_environment(out_dir, args.arch, args.fator_sm, args.reps, args.warmup,
                      args.lados, args.reps_resolucao, args.reps_serial_grande)
    snapshot_gpu_state(out_dir, "antes")

    make_args = ["serial", "cuda", f"ARCH={args.arch}"]
    if args.fase == "completa":
        make_args.insert(2, "cuda-fma")
    run_logged(
        "Comandos de compilacao (simulacao, para registrar os flags)",
        ["make", "-C", CUDA_DIR, "-B", "-n", *make_args],
        out_dir / "logs" / "build_comandos.log",
        check=False,
    )
    run_logged("Compilacao serial e CUDA", ["make", "-C", CUDA_DIR, *make_args],
               out_dir / "logs" / "build.log")
    cuda_exe = CUDA_DIR / "compilacao" / "mandelbrot_cuda"
    fma_exe = CUDA_DIR / "compilacao" / "mandelbrot_cuda_fma"
    serial_exe = CUDA_DIR / "compilacao" / "mandelbrot_serial"
    if not cuda_exe.is_file() or not serial_exe.is_file() or (
            args.fase == "completa" and not fma_exe.is_file()):
        raise RuntimeError("A compilacao terminou sem produzir os executaveis esperados.")

    run_logged("Propriedades da GPU", [cuda_exe, "--info-gpu"], out_dir / "logs" / "info_gpu.log")
    gpu = read_gpu_info(out_dir)
    append_gpu_info(out_dir, gpu)
    if args.fase == "completa":
        collect_kernel_resources(cuda_exe, out_dir)

        print("\nFase 1/4: validacao e teste de bordas parciais", flush=True)
        validation_csv = collect_validations(cuda_exe, out_dir, args.fator_sm, falhas)
        print(f"Validacoes registradas em: {validation_csv}", flush=True)

        print("\nDiagnostico FMA: compilacao padrao e comportamento numerico", flush=True)
        fma_csv = collect_fma_diagnostic(fma_exe, out_dir, falhas)
        print(f"Diagnostico FMA registrado em: {fma_csv}", flush=True)

        print("\nFase 2/4: baseline serial em 4096, com um aquecimento e repeticoes medidas", flush=True)
        baseline_csv = collect_serial_baseline(serial_exe, out_dir, args.reps, falhas)
        print(f"Baseline serial registrado em: {baseline_csv}", flush=True)

        print("\nFase 3/4: modo basico nas quatro geometrias; poda/dinamico em 16x16; padrao e zoom", flush=True)
        raw_csv = collect_cuda_runs(cuda_exe, out_dir, args.fator_sm, args.reps, args.warmup, falhas)
    else:
        print("\nFase de resolucao selecionada: coletando baseline serial e escalabilidade", flush=True)
        baseline_csv = collect_serial_baseline(serial_exe, out_dir, args.reps, falhas)
        print(f"Baseline serial registrado em: {baseline_csv}", flush=True)

    print(f"\nFase de resolucao: {args.lados} (padrao, basico 16x16, sem validacao)", flush=True)
    res_csv = collect_resolution_runs(cuda_exe, out_dir, args.lados, args.fator_sm,
                                      args.reps_resolucao, args.warmup, falhas)
    serial_big_csv = None
    if not args.sem_serial_grande and any(side > 4096 for side in args.lados):
        serial_big_csv = collect_serial_resolution(serial_exe, out_dir, args.lados,
                                                   args.reps_serial_grande, falhas)

    if args.fase == "completa":
        print(f"\nFase de escalabilidade forte: fatores SM {args.fatores_sm}", flush=True)
        collect_strong_scaling(cuda_exe, out_dir, args.fatores_sm, args.reps, args.warmup)

    res_summary_csv = write_resolution_summary(out_dir, gpu)
    if args.fase == "completa":
        summary_csv = write_summary(out_dir, gpu)
        writing_csv, image_dir = collect_output_images(cuda_exe, out_dir, args.png, falhas)
    snapshot_gpu_state(out_dir, "depois")

    failures_file = out_dir / "falhas.txt"
    failures_file.write_text("\n".join(falhas) + ("\n" if falhas else ""), encoding="utf-8")

    print(f"\nCSV baseline serial: {baseline_csv}")
    if serial_big_csv:
        print(f"CSV baseline serial (lados grandes): {serial_big_csv}")
    print(f"Resumo da resolucao: {res_summary_csv}")
    if args.fase == "completa":
        print(f"CSV bruto CUDA: {raw_csv}")
        print(f"CSV de validacao: {validation_csv}")
        print(f"CSV do diagnostico FMA: {fma_csv}")
        print(f"Resumo CUDA (mediana, min, max, desvio, speedup, eficiencia): {summary_csv}")
        print(f"CSV de gravacao: {writing_csv}")
        print(f"Imagens PGM{'/PNG' if args.png else ''}: {image_dir}")
    print(f"CSV bruto da resolucao: {res_csv}")
    print(f"Logs de cada comando: {out_dir / 'logs'}")
    if falhas:
        print(f"\n{len(falhas)} ocorrencia(s) registrada(s) (tambem em {failures_file}):")
        for item in falhas:
            print(f"  - {item}")
    else:
        print("\nNenhuma falha ou aviso registrado.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"\nColeta interrompida: {error}", file=sys.stderr)
        sys.exit(1)
