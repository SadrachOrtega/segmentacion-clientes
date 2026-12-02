"""Ejecuta todo el flujo en orden y guarda un log por etapa en resultados/.

Uso:  cd src && python run_all.py
Cada etapa se ejecuta como un proceso aparte (igual que a mano) y su salida queda en log_<etapa>.txt.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
LOGS = SRC.parent / "resultados"
ETAPAS = ["datos", "exploracion", "modelos", "configuraciones", "comparacion", "segmentos", "wireframe", "diagrama"]


def main():
    LOGS.mkdir(exist_ok=True)
    for etapa in ETAPAS:
        t0 = time.time()
        # UTF-8 para que las tildes y la ñ se vean bien en los logs, en cualquier computador
        r = subprocess.run([sys.executable, str(SRC / f"{etapa}.py")], cwd=SRC, capture_output=True,
                           text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        (LOGS / f"log_{etapa}.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
        estado = "OK" if r.returncode == 0 else f"ERROR (código {r.returncode})"
        print(f"[{estado}] {etapa:16s} {time.time() - t0:5.1f} s -> resultados/log_{etapa}.txt")
        if r.returncode != 0:
            print(r.stderr[-800:])
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
