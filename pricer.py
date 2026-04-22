import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from data import load_config


CURRENT_DIR = Path(__file__).parent.resolve()
CONFIG_PATH = CURRENT_DIR / "config.yaml"

cfg = load_config(CONFIG_PATH)

class Pricer:
    def __init__(self, cfg, vols, corr_matrix, spot_prices):
        self.cfg = cfg
        self.vols = vols.reshape(-1, 1, 1)  # for vectorization: (N, 1, 1)
        self.corr_matrix = corr_matrix
        self.S0 = spot_prices.reshape(-1, 1, 1) # (N, 1, 1)
        
        self.r = cfg['option_params']['r']
        self.T = cfg['option_params']['T']
        self.n_paths = cfg['mc_params']['n_paths']
        self.n_steps = cfg['mc_params']['n_steps']
        self.dt = self.T / self.n_steps
        
        self.n_assets = len(vols)
        self.L = np.linalg.cholesky(self.corr_matrix)

    def generate_z(self):
        # Generating standard normal variables
        np.random.seed(self.cfg['mc_params']['seed'])
        return np.random.standard_normal((self.n_assets, self.n_paths, self.n_steps))


    def generate_paths(self, Z, custom_S0=None, custom_vols=None, custom_L=None):
        # GBM simulation.
        
        # 1. Translate form (3,) in (3, 1, 1))
        if custom_S0 is not None:
            S0 = np.array(custom_S0).reshape(-1, 1, 1)
        else:
            S0 = self.S0
            
        # 2. Translate form of vols
        if custom_vols is not None:
            vols = np.array(custom_vols).reshape(-1, 1, 1)
        else:
            vols = self.vols
            

        L = custom_L if custom_L is not None else self.L
        
        # Make readable for Pethon notation
        epsilon = np.einsum('ij,jkl->ikl', L, Z)
        
        # Drift: (r - 0.5 * sigma^2) * dt
        drift = (self.r - 0.5 * vols**2) * self.dt
        # Diffusion: sigma * sqrt(dt) * epsilon
        diffusion = vols * np.sqrt(self.dt) * epsilon
        
        # Cumulative Sum in time
        log_returns = drift + diffusion
        cumulative_log_returns = np.cumsum(log_returns, axis=2)
        
        # S = S0 * exp(sum(returns))
        paths = S0 * np.exp(cumulative_log_returns)
        
        start_prices = np.repeat(S0, self.n_paths, axis=1)
        paths = np.concatenate([start_prices, paths], axis=2)
        
        return paths

    def calculate_payoff(self, paths):
        # Calculate total payoff of portfolio 
        S_T = paths[:, :, -1] 
        # Use self.S0 as fixed strike (Reference Price)
        returns = S_T / self.S0.squeeze()[:, np.newaxis]
        basket_return = np.mean(returns, axis=0) 
        
        # Take weights from cfg
        w_call = self.cfg['option_params'].get('w_call', 0.0)
        w_put = self.cfg['option_params'].get('w_put', 0.0)
        
        payoff = 0.0
        
        if w_call > 0:
            payoff += w_call * np.maximum(basket_return - 1.0, 0)
            
        if w_put > 0:
            payoff += w_put * np.maximum(1.0 - basket_return, 0)
            
        return payoff

    def price(self, Z, custom_S0=None, custom_vols=None, custom_L=None):
        # If custom_S0 is given, paths start from it
        paths = self.generate_paths(Z, custom_S0, custom_vols, custom_L)
        payoffs = self.calculate_payoff(paths)
        discounted_price = np.exp(-self.r * self.T) * np.mean(payoffs)
        return discounted_price


