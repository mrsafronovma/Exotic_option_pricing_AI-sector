import yaml
from pathlib import Path
from data import load_config


CURRENT_DIR = Path(__file__).parent.resolve()
CONFIG_PATH = CURRENT_DIR / "config.yaml"


from data import download_and_prepare_data
from pricer import Pricer
from greeks import Greeks
from visualization import visualize


def main():
    download_and_prepare_data()
    visualize()

if __name__ == "__main__":
    main()