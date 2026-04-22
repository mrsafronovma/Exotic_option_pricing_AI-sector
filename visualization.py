import os
import sys
from pathlib import Path

try:
    CURRENT_DIR = Path(__file__).parent.resolve()
except NameError:
    CURRENT_DIR = Path.cwd()

if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from data import load_config
from pricer import Pricer


CONFIG_PATH = CURRENT_DIR / "config.yaml"

from greeks import Greeks
import matplotlib.pyplot as plt
import seaborn as sns
from greeks import Greeks
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


plt.ioff()


def visualize():
    cfg = load_config(CONFIG_PATH)

    vols_df = pd.read_csv(CURRENT_DIR / "artifacts/vols.csv", index_col=0)
    corr_df = pd.read_csv(CURRENT_DIR / "artifacts/corr_matrix.csv", index_col=0)

    vols = vols_df.values.flatten()
    corr_matrix = corr_df.values


    # Take lsat raw of prices
    data_prices = pd.read_parquet(CURRENT_DIR / cfg['paths']['raw_data'])
    spot_prices = data_prices.iloc[-1].values # Берем последнюю известную цену

    tickers = vols_df.index.tolist()

    print(f"Tickers: {vols_df.index.tolist()}")


    
    pricer = Pricer(cfg, vols, corr_matrix, spot_prices)
    Z = pricer.generate_z()

    
    base_s0 = pricer.S0.copy() 

    for i, ticker in enumerate(tickers):
        print(f"📊 Расчет чувствительности для {ticker}...")
        
        spot_ratios = np.linspace(0.8, 1.2, 20)
        deltas, gammas = [], []

        for ratio in tqdm(spot_ratios):
            S_current = base_s0.copy()
            S_current[i, 0, 0] *= ratio # Сдвигаем i-й актив
            
            temp_pricer = Pricer(cfg, vols, corr_matrix, S_current)
            g_calc = Greeks(temp_pricer, Z)
            
            deltas.append(g_calc.delta()[i])
            gammas.append(g_calc.gamma()[i])

        # Save in separate file
        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax1.plot(spot_ratios * spot_prices[i], deltas, color='blue', label='Delta')
        ax1.set_ylabel('Delta', color='blue')
        
        ax2 = ax1.twinx()
        ax2.plot(spot_ratios * spot_prices[i], gammas, color='red', linestyle='--', label='Gamma')
        ax2.set_ylabel('Gamma', color='red')
        
        plt.title(f'Sensitivity Analysis: {ticker}')
        plt.grid(alpha=0.3)
        
    
        plt.savefig(CURRENT_DIR / f"artifacts/sensitivity_{ticker}.png", bbox_inches='tight', dpi=300)
        plt.close()


    plt.figure()
    x_gamma_mat = g_calc.xgamma()
    sns.heatmap(x_gamma_mat, annot=True, xticklabels=tickers, yticklabels=tickers, cmap='RdBu_r', center=0)
    plt.title("Cross-Gamma Matrix")

    plt.savefig(CURRENT_DIR / "artifacts/x_gamma.png", bbox_inches='tight', dpi=300)


    plt.figure()
    rho_mat = g_calc.correlation_sensitivity()
    sns.heatmap(rho_mat, annot=True, xticklabels=tickers, yticklabels=tickers, cmap='RdBu_r', center=0)
    plt.title("Correlation sensitivity Matrix")

    plt.savefig(CURRENT_DIR / "artifacts/rho.png", bbox_inches='tight', dpi=300)



    # Create one pricer
    pricer_portfolio = Pricer(cfg, vols, corr_matrix, spot_prices)
    Z_fixed = pricer_portfolio.generate_z()

    market_scenarios = np.linspace(0.6, 1.4, 30)
    portfolio_values = []

    for ratio in tqdm(market_scenarios):
        S_shocked = spot_prices * ratio # Сдвигаем текущую цену
        
        # Calculate price of portfolio (Call + Put)
        val = pricer_portfolio.price(Z_fixed, custom_S0=S_shocked)
        portfolio_values.append(val)

    
    plt.figure(figsize=(10, 6))
    plt.plot(market_scenarios, portfolio_values, color='black', lw=3, label='Portfolio Value (Strip)')
    plt.axvline(1.0, color='grey', ls='--')
    plt.title('Performance Portfolio Payoff (Fixed Strike)')
    plt.xlabel('Market Shock (S_shock / S_initial)')
    plt.ylabel('Price')
    plt.grid(True, alpha=0.3)

    plt.savefig(CURRENT_DIR / "artifacts/return_on_basket_change.png", bbox_inches='tight', dpi=300)


    vegas = g_calc.vega() 
    
    plt.figure(figsize=(8, 5))
    colors = ['#e74c3c','#2ecc71',  '#3498db']
    plt.bar(tickers, vegas, color=colors, alpha=0.8, edgecolor='black')
    
    plt.title("Vega Exposure per Asset (Sensitivity to 1% Vol change)")
    plt.ylabel("Value Change ($)")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig(CURRENT_DIR / "artifacts/vega_bar.png", bbox_inches='tight', dpi=300)
    plt.close()

