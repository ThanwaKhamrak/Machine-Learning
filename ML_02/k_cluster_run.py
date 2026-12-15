import argparse
import subprocess
import sys


def run_step(script_name: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, script_name]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n=== Running: {' '.join(cmd)} ===")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full ECG K-Means Clustering pipeline")
    parser.add_argument("--k", type=int, default=4, help="จำนวนกลุ่ม K สำหรับ K-Means")
    args = parser.parse_args()

    run_step("load_data.py")
    run_step("preprocess.py")
    run_step("k_mean.py", ["--k", str(args.k)])
    run_step("evaluation.py")
    run_step("tune_kmean.py")
    run_step("plot_result.py")
    print("\nเสร็จสิ้นทุกขั้นตอนของ ECG Clustering Pipeline!")


if __name__ == "__main__":
    main()