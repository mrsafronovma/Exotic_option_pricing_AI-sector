
import yfinance as yf
import pandas as pd
import numpy as np
import yaml
from pathlib import Path

CURRENT_DIR = Path(__file__).parent.resolve()
CONFIG_PATH = CURRENT_DIR / "config.yaml"

# Download of configurations
def load_config(path: Path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

# Load data from yfinance
def download_and_prepare_data():
    cfg = load_config(CONFIG_PATH)
    
    tickers = cfg['assets']['tickers']
    start = cfg['assets']['start_date']
    end = cfg['assets']['end_date']
    save_path = CURRENT_DIR / cfg['paths']['raw_data']
    artifact_path = CURRENT_DIR / "artifacts"


    save_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.mkdir(parents=True, exist_ok=True)

    data = yf.download(tickers, start=start, end=end)['Close']
    

    data = data.dropna()
    
    # Save data
    data.to_parquet(save_path)
    
    # Calculations for Monte Carlo
    returns = np.log(data / data.shift(1)).dropna()
    
    vols = returns.std() * np.sqrt(252)
    corr_matrix = returns.corr()

    vols.to_csv(artifact_path / "vols.csv")
    corr_matrix.to_csv(artifact_path / "corr_matrix.csv")
    
    return vols.values, corr_matrix.values

if __name__ == "__main__":
    v, c = download_and_prepare_data()
    print("\nAnnualized Volatilities:\n", v)
    print("\nCorrelation Matrix:\n", c)