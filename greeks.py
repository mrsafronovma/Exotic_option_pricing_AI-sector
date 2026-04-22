import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from data import load_config
from pricer import Pricer


CURRENT_DIR = Path(__file__).parent.resolve()
CONFIG_PATH = CURRENT_DIR / "config.yaml"

cfg = load_config(CONFIG_PATH)

class Greeks:
    def __init__(self, pricer, Z, ds_relative=0.01, dvol_absolute=0.01, dcorr_absolute=0.01):
        """
        A class for calculating sensitivities (Greeks) by the finite difference method.
                
        :param pricer: BasketPricer class instance (already configured)
        :param Z: Array of random numbers (N_assets, N_paths, N_steps) for CRN
        :param ds_relative: Relative shift for Delta/Gamma (1% = 0.01)
        :param dvol_absolute: Absolute shift in volatility for Vega (1% = 0.01)
        :param dcorr_absolute: Absolute shift in correlation (1% = 0.01)
        """

        self.pricer = pricer
        self.Z = Z
        
        # Bumps
        self.ds_rel = ds_relative
        self.dvol_abs = dvol_absolute
        self.dcorr_abs = dcorr_absolute
        
        # Calculate base price to not do it in every method
        self.base_price = self.pricer.price(self.Z)
        self.tickers = self.pricer.cfg['assets']['tickers']

        
        self.results = {}

    def get_base_price(self):
        return self.base_price
    
    def delta(self):
        """
        Calculate vector of deltas for all assets in basket
        Use central difference: (P(S + h) - P(S - h)) / (2h)
        """
        deltas = []
        
        for i in range(self.pricer.n_assets):
            # 1. Determine value of absolute bump (h) for i-th asset
            # S0 has form (N, 1, 1), so  we take [i, 0, 0]
            S_i = self.pricer.S0[i, 0, 0]
            h = S_i * self.ds_rel
            
            # 2. "Bump Up"
            S_up = self.pricer.S0.copy()
            S_up[i, 0, 0] += h
            price_up = self.pricer.price(self.Z, custom_S0=S_up)
            
            # 3. "Bump Down"
            S_down = self.pricer.S0.copy()
            S_down[i, 0, 0] -= h
            price_down = self.pricer.price(self.Z, custom_S0=S_down)
            
            # 4. Calculate derivative
            d_i = (price_up - price_down) / (2 * h)
            deltas.append(d_i)
            
        return np.array(deltas)
    
    def gamma(self):
        """
        Calculating gammas for assets, using central difference of second order
        gamma  =  (P(S + h) - 2P +  P(S - h)) / (h)^2
        """
        
        gammas = []

        for i in range(self.pricer.n_assets):

            S_i = self.pricer.S0[i, 0, 0]
            h = S_i * self.ds_rel
            
            # 2. "Bump Up"
            S_up = self.pricer.S0.copy()
            S_up[i, 0, 0] += h
            price_up = self.pricer.price(self.Z, custom_S0=S_up)
            
            # 3. "Bump Down"
            S_down = self.pricer.S0.copy()
            S_down[i, 0, 0] -= h
            price_down = self.pricer.price(self.Z, custom_S0=S_down)
            
            # 4. Calculate derivative
            d_i = (price_up - 2 * self.base_price + price_down) / (h)**2
            gammas.append(d_i)

        return np.array(gammas)
    
    def xgamma(self):
        """
        Calculate cross gamma for each pair of assets
        """
        n = self.pricer.n_assets
        matrix = np.zeros((n, n))
        
        standard_gammas = self.gamma()

        for i in range(n):
            for j in range(i, n):
                if i == j:
                    # On diagonale we have just gammas
                    matrix[i, j] = standard_gammas[i]
                else:
                    
                    S_i = self.pricer.S0[i, 0, 0]
                    h_i = S_i * self.ds_rel
                    S_j = self.pricer.S0[j, 0, 0]
                    h_j = S_j * self.ds_rel 

                    # Bump up-up
                    S_up_up = self.pricer.S0.copy()
                    S_up_up[i, 0, 0] += h_i
                    S_up_up[j, 0, 0] += h_j  

                    # Bump up-down
                    S_up_down = self.pricer.S0.copy()
                    S_up_down[i, 0, 0] += h_i
                    S_up_down[j, 0, 0] -= h_j
                    
                    # Bump down-up
                    S_down_up = self.pricer.S0.copy()
                    S_down_up[i, 0, 0] -= h_i
                    S_down_up[j, 0, 0] += h_j
                    
                    # Bump down-down
                    S_down_down = self.pricer.S0.copy()
                    S_down_down[i, 0, 0] -= h_i
                    S_down_down[j, 0, 0] -= h_j   

                    # Prices for each bump
                    price_up_up = self.pricer.price(self.Z, custom_S0=S_up_up)
                    
                    price_up_down = self.pricer.price(self.Z, custom_S0=S_up_down)

                    price_down_up = self.pricer.price(self.Z, custom_S0=S_down_up)

                    price_down_down = self.pricer.price(self.Z, custom_S0=S_down_down)


                    matrix[i, j] = matrix[j, i] = (price_up_up - price_up_down - price_down_up + price_down_down) / (4*h_i*h_j)
        return matrix


    def vega(self):
        """
        Calculate vector of Vegas
        Vega_i = (P(sigma_i + h) - P(sigma_i - h)) / (2h)
        """
        vegas = []
        
        # Bump 1% (0.01)
        h = self.dvol_abs 
        
        for i in range(self.pricer.n_assets):

            vols_up = self.pricer.vols.copy()
            vols_up[i, 0, 0] += h
            price_up = self.pricer.price(self.Z, custom_vols=vols_up)
            
            
            vols_down = self.pricer.vols.copy()
            vols_down[i, 0, 0] -= h
            price_down = self.pricer.price(self.Z, custom_vols=vols_down)
            
            v_i = (price_up - price_down) / (2 * h)
            vegas.append(v_i)
            
        return np.array(vegas)
    
    def correlation_sensitivity(self):
        """
        Calculate correlation sensitivity matrix
        """
        n = self.pricer.n_assets
        corr_matrix = self.pricer.corr_matrix.copy()
        sens_matrix = np.zeros((n, n))
        
        h = self.dcorr_abs 
        
        for i in range(n):
            for j in range(i + 1, n): 

                corr_up = corr_matrix.copy()
                
                corr_up[i, j] = corr_up[j, i] = np.clip(corr_matrix[i, j] + h, -0.99, 0.99)
                
                # Recalculate Cholesky decomposition
                try:
                    L_up = np.linalg.cholesky(corr_up)
                except np.linalg.LinAlgError:
                    # If bump made it not positively defined
                    continue 
                
                price_up = self.pricer.price(self.Z, custom_L=L_up)
                
                corr_down = corr_matrix.copy()
                corr_down[i, j] = corr_down[j, i] = np.clip(corr_matrix[i, j] - h, -0.99, 0.99)
                L_down = np.linalg.cholesky(corr_down)
                price_down = self.pricer.price(self.Z, custom_L=L_down)
                

                sens_matrix[i, j] = sens_matrix[j, i] = (price_up - price_down) / (2 * h)
                
        return sens_matrix


