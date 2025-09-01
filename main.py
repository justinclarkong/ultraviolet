#!/usr/bin/env -S uv --quiet run --script
import sys
import subprocess
from pathlib import Path

def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "benchmark":
        from benchmark.benchmark import benchmark as run_benchmark
        rest = sys.argv[2:]
        argv = []

        if rest and not rest[0].startswith("-"):
            argv.extend(["--model", rest[0]])
            rest = rest[1:]

        argv.extend(rest)
        run_benchmark(argv)
        return
    
    if len(sys.argv) >= 3 and sys.argv[1] == "detect":
        from modules.base.manager import DecoderManager
        path = sys.argv[2]
        rest = sys.argv[3:]
        max_workers = None
        if "--max-workers" in rest:
            i = rest.index("--max-workers")
            try:
                max_workers = int(rest[i + 1])
            except Exception:
                print("Invalid --max-workers value; using default.")
        mgr = DecoderManager()
        results = mgr.detect(path, max_workers=max_workers)
        for name, res in results.items():
            print(f"{name}: {res['message']}")
        return
    
    if len(sys.argv) >= 2 and sys.argv[1] == "demo":
        rest = sys.argv[2:]
        port = None
        if "--port" in rest:
            try:
                port = str(int(rest[rest.index("--port") + 1]))
            except Exception:
                print("Invalid --port value; ignoring.")
        app_path = Path(__file__).parent / "apps" / "demo.py"
        cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
        if port:
            cmd += ["--server.port", port]
        print("Launching Streamlit demo...")
        subprocess.run(cmd, check=False)
        return

    print("""Usage:
    python main.py benchmark MODEL -> Run benchmark for specified MODEL
    python main.py benchmark MODEL [--scenario SCENARIO] [--output-dir DIR]
    python main.py detect <PATH> [--max-workers N] -> Run all compatible detectors on media""")

if __name__ == "__main__":
    main()
