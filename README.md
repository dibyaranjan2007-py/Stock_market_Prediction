# Stock_market_Prediction
📈 Apex Terminal — Pro Financial Analysis & Multi-Model ML StudioAn advanced, TradingView-inspired financial terminal and predictive machine learning desktop platform built in Python. Designed for quantitative analysis, algorithmic technical evaluation, and short-to-long term asset forecasting across global equity, index, currency, and commodity markets.
🌟 Key Highlights & CapabilitiesMulti-
Exchange Compatibility: Dynamic ticker resolution covering National Stock Exchange of India (NSE), Bombay Stock Exchange (BSE), NASDAQ, NYSE, global indices, commodities, and foreign exchange pairs.
Interactive TradingView-Style Workspace: Custom dark-mode UI with Japanese Candlestick rendering, moving averages overlay, volume profiles, and interactive crosshair tracking with live Open-High-Low-Close-Volume (OHLCV) inspection.
Multi-Model Machine Learning Engine: On-the-fly model switching between Linear Regression, Ensemble Random Forest, and Gradient Boosting Regressors.
Quantitative Technical Indicators: Automatic computation of Relative Strength Index (RSI 14), Moving Average Convergence Divergence (MACD), Exponential Moving Averages (EMA 9), Moving Averages (MA 5), and Bollinger Bands ($2\sigma$).
Full Analytical Transparency: Live tabular data view synchronizing historical observations with ML test inferences and one-click full-dataset CSV export.
🧠 System Architecture & Mathematical Formulation
1. Data Pipeline & Multi-Resolution Sampling
 Historical market feeds are retrieved via the yfinance API. The application intelligently adjusts sampling granularity based on the query window:
Intraday Resolution ($\le 45$ Days): Automatically switches to 1-hour (1h) bars to capture high-density microstructure patterns.
Daily Resolution ($> 45$ Days): Uses end-of-day (1d) adjusted closes to model macro trends across multi-year cycles.
2. Feature Engineering Pipeline
   The dataset is enriched with temporal and momentum signals:
 Lagged Price: $P_{t-1}$ (Previous Close)
 Short-Term Moving Average: $\text{SMA}_k(t) = \frac{1}{k}\sum_{i=0}^{k-1} P_{t-i}$
 Exponential Moving Average: $\text{EMA}_\alpha(t) = \alpha P_t + (1 - \alpha) \text{EMA}(t-1)$
Bollinger Bands: $\text{Upper/Lower} = \text{SMA}_{20}(t) \pm 2 \cdot \sigma_{20}(t)$
Relative Strength Index: $\text{RSI} = 100 - \left(\frac{100}{1 + \text{RS}}\right)$ where $\text{RS} = \frac{\text{Average Gain}}{\text{Average Loss}}$
MACD: $\text{MACD Line} = \text{EMA}_{12} - \text{EMA}_{26}$, $\text{Signal} = \text{EMA}_9(\text{MACD})$
3. Machine Learning Algorithms
  Linear Regression: Baseline parametric model establishing linear regression planes against lag and moving averages.
  Random Forest Regressor: Non-parametric ensemble of 100 decision trees to capture non-linear market dynamics without overfitting.
Gradient Boosting Regressor: Sequential additive boosting trees minimizing mean squared error gradients.
4. Performance Metrics
 The system calculates rigorous out-of-sample metrics on the test partition ($20\%$ holdout):
Coefficient of Determination ($R^2$): Quantifies the proportion of variance explained by the model.
Mean Absolute Error (MAE): Measures average prediction error magnitude in original price units.
Root Mean Squared Error (RMSE): Penalizes larger prediction outliers.
🛠️ Technology Stack
Language: Python 3.10+
Graphical User Interface: Tkinter & TTK
Market Data Provider: yfinance
Data Manipulation: pandas, numpy
Machine Learning: scikit-learn
Data Visualization: matplotlib (TkAgg backend integration)
📁 Repository Structure
   Stock_market_Prediction/
│
├── Stock market Prediction.py   # Core application entrypoint and GUI logic
├── README.md                    # Technical documentation and setup guide
├── requirements.txt             # Environment dependencies
└── .gitignore                   # Standard Python cache and virtual environment ignore
⚡ Installation & Execution Guide
Prerequisites
Ensure Python 3.10 or higher is installed on your system.
1. Clone the Repository.
 Bash
git clone https://github.com/dibyaranjan2007-py/Stock_market_Prediction.git
cd Stock_market_Prediction
2. Set Up Virtual Environment (Recommended)
   Bash
   # Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate

3. Install Dependencies
Bash
pip install yfinance pandas numpy scikit-learn matplotlib

4. Run the Platform
Bash
python "Stock market Prediction.py"

Apex Terminal supports a broad range of global asset classes with straightforward input rules:

Indian Equities (NSE): You can analyze popular stocks such as TCS, RELIANCE, SBIN, and IOC simply by entering their standard symbol. The system automatically appends the .NS suffix if you leave it out.

Indian Equities (BSE): For stocks listed on the Bombay Stock Exchange, such as ITC or numbered listings, explicitly attach .BO to the ticker (e.g., ITC.BO or 530965.BO).

US Equities (NASDAQ & NYSE): Major American shares like AAPL, NVDA, TSLA, and MSFT work directly using their standard tickers without any added suffixes.

Global Market Indices: To track benchmark indices like the Nifty 50, BSE Sensex, or S&P 500, enter the symbol with a caret prefix (e.g., ^NSEI, ^BSESN, or ^GSPC).

Commodities: Futures contracts for commodities such as Gold, Crude Oil, and Silver require the =F futures notation (e.g., GC=F, CL=F, or SI=F).

Currencies (Forex): Foreign exchange pairs like USD/INR, EUR/USD, and GBP/USD can be fetched by appending =X to the currency pair (e.g., USDINR=X, EURUSD=X, or GBPUSD=X).on.                       
