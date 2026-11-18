import subprocess
import sys

if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "demand_dss.spec"]))
