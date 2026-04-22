# AI Sector Exotic Option Pricer 

##  About the project
This project is a simulator and calculator for estimating the cost and risks of an exotic basket option. 

The following giants of the artificial intelligence sector have been selected as the base assets: Nvidia, AMD and TSMC. The project allows you to calculate how much a complex investment strategy should cost in conditions of high market uncertainty.

##  What is the essence of the strategy?
We are modeling an option structure **Strip (2 Puts + 1 Call)**. 
In simple words:
* The AI market is currently overheated. If the bubble bursts, stocks will go down. Our strategy contains double the weight of Put options, which will bring **exponential profits in the event of a collapse**.
* But if growth continues, the strategy will not "burn out": having a Call option ** will protect investments during a further rally**.
* The loss is strictly limited by the premium paid and occurs only if the market stagnates for a long time (which practically does not happen in the AI sector).

# How does it work under the hood?
Instead of the basic Black-Scholes formula (which doesn't work for baskets), advanced math is used here:
1. **The Monte Carlo method:** We simulate 100,000 possible future price developments for all three stocks.
2. **Accounting for correlation:** Stocks of AI companies move together. The algorithm takes into account their historical relationship (through the Cholesky decomposition) so that the simulations are realistic.
3. **Risk Analysis (Greeks):** The script automatically calculates Delta, Gamma, Vega, and correlation sensitivity, showing how the portfolio's value will change in the event of market shocks.

##  What's inside?

├── artifacts/           # Folder with ready-made charts and risk matrices
├── config.yaml          # Simulation settings (asset weights, volatility, number of paths)
├── data.py              # Script for downloading historical data from Yahoo Finance
├── pricer.py            # Mathematical core (Monte Carlo simulation)
├── greeks.py            # Risk Calculator (portfolio sensitivity)
├── visualization.py     # Building visual graphs (Matplotlib)
├── main.py              # Starts the whole process with one button
└── report.pdf            # Final presentation with the results
