import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import yfinance as yf

# Machine Learning Models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
import sklearn.metrics as metrics

# Matplotlib GUI Backend
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


class TradingPlatformApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Apex Terminal Pro — Multi-Model AI Stock Studio")
        self.root.geometry("1460x920")
        self.root.minsize(1180, 750)
        
        # Professional Dark Palette
        self.bg_dark = "#0b0e14"
        self.panel_bg = "#151924"
        self.border_col = "#242a38"
        self.text_main = "#f1f5f9"
        self.text_sub = "#848e9c"
        self.accent_blue = "#2962ff"
        self.green_candle = "#089981"
        self.red_candle = "#f23645"

        self.chart_mode = "Candlestick"
        self.active_indicator = "RSI"  # 'RSI' or 'MACD'
        self.df_clean = pd.DataFrame()
        self.y_test_pred = np.array([])
        self.test_indices = []

        self.root.configure(bg=self.bg_dark)
        self.setup_ui()
        self.root.after(150, self.process_analysis)

    def setup_ui(self):
        # ---------------- TOP COMMAND BAR ----------------
        top_bar = tk.Frame(self.root, bg=self.panel_bg, padx=12, pady=8, relief=tk.FLAT)
        top_bar.pack(fill=tk.X, padx=12, pady=(8, 4))

        # Symbol Input
        tk.Label(top_bar, text="SYMBOL:", fg=self.text_sub, bg=self.panel_bg, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 3))
        self.ticker_entry = ttk.Entry(top_bar, width=10, font=("Segoe UI", 10, "bold"))
        self.ticker_entry.insert(0, "TCS.NS")
        self.ticker_entry.pack(side=tk.LEFT, padx=(0, 10))

        # Chart Style
        tk.Label(top_bar, text="STYLE:", fg=self.text_sub, bg=self.panel_bg, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 3))
        self.style_combo = ttk.Combobox(top_bar, values=["Candlestick", "Line Chart"], width=11, state="readonly")
        self.style_combo.set("Candlestick")
        self.style_combo.bind("<<ComboboxSelected>>", self.on_style_change)
        self.style_combo.pack(side=tk.LEFT, padx=(0, 10))

        # Model Selector
        tk.Label(top_bar, text="AI MODEL:", fg=self.text_sub, bg=self.panel_bg, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 3))
        self.model_combo = ttk.Combobox(top_bar, values=["Random Forest", "Gradient Boosting", "Linear Regression"], width=16, state="readonly")
        self.model_combo.set("Random Forest")
        self.model_combo.pack(side=tk.LEFT, padx=(0, 10))

        # Sub-Indicator Selector
        tk.Label(top_bar, text="OSCILLATOR:", fg=self.text_sub, bg=self.panel_bg, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 3))
        self.osc_combo = ttk.Combobox(top_bar, values=["RSI", "MACD"], width=7, state="readonly")
        self.osc_combo.set("RSI")
        self.osc_combo.bind("<<ComboboxSelected>>", self.on_osc_change)
        self.osc_combo.pack(side=tk.LEFT, padx=(0, 10))

        # Quick Range Presets
        tk.Label(top_bar, text="RANGE:", fg=self.text_sub, bg=self.panel_bg, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 3))
        for label, days in [("5D", 5), ("1M", 30), ("6M", 180), ("1Y", 365), ("5Y", 1825)]:
            btn = tk.Button(
                top_bar, text=label, bg="#202636", fg=self.text_main, font=("Segoe UI", 8, "bold"),
                relief=tk.FLAT, padx=5, pady=1, cursor="hand2", activebackground=self.accent_blue,
                command=lambda d=days: self.apply_preset(d)
            )
            btn.pack(side=tk.LEFT, padx=1)

        # Dates
        default_start = (datetime.date.today() - datetime.timedelta(days=120)).strftime("%Y-%m-%d")
        tk.Label(top_bar, text="FROM:", fg=self.text_sub, bg=self.panel_bg, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(10, 2))
        self.start_entry = ttk.Entry(top_bar, width=10, font=("Segoe UI", 9))
        self.start_entry.insert(0, default_start)
        self.start_entry.pack(side=tk.LEFT, padx=(0, 5))

        default_end = datetime.date.today().strftime("%Y-%m-%d")
        tk.Label(top_bar, text="TO:", fg=self.text_sub, bg=self.panel_bg, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(3, 2))
        self.end_entry = ttk.Entry(top_bar, width=10, font=("Segoe UI", 9))
        self.end_entry.insert(0, default_end)
        self.end_entry.pack(side=tk.LEFT, padx=(0, 10))

        # Run Button
        self.run_btn = tk.Button(
            top_bar, text="⚡ RUN", bg=self.accent_blue, fg="#ffffff",
            font=("Segoe UI", 9, "bold"), padx=12, pady=2, relief=tk.FLAT,
            cursor="hand2", command=self.process_analysis
        )
        self.run_btn.pack(side=tk.LEFT, padx=3)

        # Export CSV Button
        self.export_btn = tk.Button(
            top_bar, text="⬇ EXPORT CSV", bg="#059669", fg="#ffffff",
            font=("Segoe UI", 9, "bold"), padx=10, pady=2, relief=tk.FLAT,
            cursor="hand2", command=self.export_to_csv
        )
        self.export_btn.pack(side=tk.LEFT, padx=3)

        # ---------------- METRICS HUD BAR ----------------
        stats_frame = tk.Frame(self.root, bg=self.bg_dark)
        stats_frame.pack(fill=tk.X, padx=12, pady=2)

        self.cards = {
            "last": self.create_card(stats_frame, "LAST PRICE", "---"),
            "change": self.create_card(stats_frame, "PERIOD RETURN", "---"),
            "range": self.create_card(stats_frame, "HIGH / LOW", "---"),
            "r2": self.create_card(stats_frame, "MODEL R² SCORE", "---"),
            "mae": self.create_card(stats_frame, "MAE ERROR", "---"),
            "rmse": self.create_card(stats_frame, "RMSE", "---")
        }

        # ---------------- MAIN WORKSPACE ----------------
        main_split = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_split.pack(fill=tk.BOTH, expand=True, padx=12, pady=(2, 6))

        # Left: Live Data Sheet
        table_box = tk.Frame(main_split, bg=self.panel_bg)
        main_split.add(table_box, weight=1)

        tk.Label(table_box, text="Live Market & AI Data Sheet", fg=self.text_main, bg=self.panel_bg, font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=8, pady=4)
        
        table_scroll_y = ttk.Scrollbar(table_box, orient=tk.VERTICAL)
        table_scroll_x = ttk.Scrollbar(table_box, orient=tk.HORIZONTAL)

        self.tree = ttk.Treeview(
            table_box,
            columns=("Datetime", "Open", "High", "Low", "Close", "RSI", "Predicted"),
            show="headings",
            yscrollcommand=table_scroll_y.set,
            xscrollcommand=table_scroll_x.set
        )
        table_scroll_y.config(command=self.tree.yview)
        table_scroll_x.config(command=self.tree.xview)
        table_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        table_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree.pack(fill=tk.BOTH, expand=True)

        for col, width in [("Datetime", 110), ("Open", 60), ("High", 60), ("Low", 60), ("Close", 60), ("RSI", 50), ("Predicted", 70)]:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=width, anchor="center")

        # Right: Pro Multi-Panel Chart Box
        chart_box = tk.Frame(main_split, bg=self.panel_bg)
        main_split.add(chart_box, weight=3)

        self.chart_status_bar = tk.Label(
            chart_box,
            text="Hover over chart to inspect live figures",
            fg="#38bdf8", bg="#151924", font=("Consolas", 8, "bold"), anchor="w", padx=8, pady=2
        )
        self.chart_status_bar.pack(fill=tk.X, side=tk.TOP)

        # 3-Panel Chart Grid (Price + Volume + Oscillator)
        self.fig = Figure(figsize=(9, 6), dpi=100, facecolor=self.panel_bg)
        self.gs = self.fig.add_gridspec(5, 1, hspace=0.10)
        self.ax_price = self.fig.add_subplot(self.gs[0:3, 0], facecolor=self.bg_dark)
        self.ax_vol = self.fig.add_subplot(self.gs[3, 0], facecolor=self.bg_dark, sharex=self.ax_price)
        self.ax_osc = self.fig.add_subplot(self.gs[4, 0], facecolor=self.bg_dark, sharex=self.ax_price)

        self.setup_chart_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_box)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Crosshair Tracking Lines
        self.v_line_price = self.ax_price.axvline(np.nan, color="#505d75", linestyle=":", linewidth=1, visible=False)
        self.h_line_price = self.ax_price.axhline(np.nan, color="#505d75", linestyle=":", linewidth=1, visible=False)
        self.v_line_vol = self.ax_vol.axvline(np.nan, color="#505d75", linestyle=":", linewidth=1, visible=False)
        self.v_line_osc = self.ax_osc.axvline(np.nan, color="#505d75", linestyle=":", linewidth=1, visible=False)

        self.canvas.mpl_connect("motion_notify_event", self.on_mouse_move)

        self.toolbar = NavigationToolbar2Tk(self.canvas, chart_box)
        self.toolbar.config(background=self.panel_bg)
        self.toolbar.update()

    def setup_chart_axes(self):
        for ax in (self.ax_price, self.ax_vol, self.ax_osc):
            ax.tick_params(colors=self.text_sub, labelsize=8)
            ax.grid(True, linestyle=":", color="#1e2433", alpha=0.8)
            for spine in ax.spines.values():
                spine.set_color(self.border_col)
        self.ax_price.tick_params(labelbottom=False)
        self.ax_vol.tick_params(labelbottom=False)

    def create_card(self, parent, title, initial_val):
        frame = tk.Frame(parent, bg=self.panel_bg, padx=10, pady=4, relief=tk.FLAT)
        frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        tk.Label(frame, text=title, font=("Segoe UI", 7, "bold"), fg=self.text_sub, bg=self.panel_bg).pack(anchor="w")
        val_lbl = tk.Label(frame, text=initial_val, font=("Segoe UI", 10, "bold"), fg=self.text_main, bg=self.panel_bg)
        val_lbl.pack(anchor="w")
        return val_lbl

    def apply_preset(self, days):
        today = datetime.date.today()
        start = (today - datetime.timedelta(days=days)).strftime("%Y-%m-%d")
        end = today.strftime("%Y-%m-%d")
        self.start_entry.delete(0, tk.END)
        self.start_entry.insert(0, start)
        self.end_entry.delete(0, tk.END)
        self.end_entry.insert(0, end)
        self.process_analysis()

    def on_style_change(self, event=None):
        self.chart_mode = self.style_combo.get()
        if not self.df_clean.empty:
            self.draw_chart()

    def on_osc_change(self, event=None):
        self.active_indicator = self.osc_combo.get()
        if not self.df_clean.empty:
            self.draw_chart()

    def export_to_csv(self):
        """Exports full analytical records and predictions to a CSV file."""
        if self.df_clean.empty:
            messagebox.showwarning("Export Warning", "No data to export. Please run analysis first.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
            title="Save Stock Analysis & Predictions"
        )
        if file_path:
            try:
                self.df_clean.to_csv(file_path)
                messagebox.showinfo("Export Successful", f"Dataset successfully exported to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Export Error", f"Failed to save file:\n{e}")

    def compute_technical_indicators(self, df):
        """Calculates Moving Averages, Bollinger Bands, RSI, and MACD."""
        # Moving Averages
        df["MA_5"] = df["Close"].rolling(window=3 if len(df) < 25 else 5).mean()
        df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()

        # Bollinger Bands (20 periods, 2 std)
        bb_window = min(20, max(5, len(df) // 3))
        df["BB_Mid"] = df["Close"].rolling(window=bb_window).mean()
        df["BB_Std"] = df["Close"].rolling(window=bb_window).std()
        df["BB_Upper"] = df["BB_Mid"] + (df["BB_Std"] * 2)
        df["BB_Lower"] = df["BB_Mid"] - (df["BB_Std"] * 2)

        # RSI (Relative Strength Index - 14 periods)
        delta = df["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
        rs = gain / (loss + 1e-9)
        df["RSI"] = 100 - (100 / (1 + rs))

        # MACD (12 EMA - 26 EMA) & Signal (9 EMA)
        ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
        ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
        df["MACD"] = ema_12 - ema_26
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        df["Prev_Close"] = df["Close"].shift(1)
        df["Prev_Vol"] = df["Volume"].shift(1)
        return df

    def fetch_stock_data(self, raw_symbol, start_str, end_str, interval):
        raw_symbol = raw_symbol.strip().upper()
        indian_alias = {
            "IOCL": "IOC.NS", "IOC": "IOC.NS", "RELIANCE": "RELIANCE.NS",
            "TCS": "TCS.NS", "INFY": "INFY.NS", "SBIN": "SBIN.NS",
            "TATAMOTORS": "TATAMOTORS.NS", "HDFCBANK": "HDFCBANK.NS",
            "ICICIBANK": "ICICIBANK.NS", "ITC": "ITC.NS", "NTPC": "NTPC.NS"
        }

        candidates = []
        if raw_symbol in indian_alias:
            candidates.append(indian_alias[raw_symbol])
        candidates.append(raw_symbol)
        if "." not in raw_symbol and not raw_symbol.startswith("^") and not raw_symbol.endswith("=X"):
            candidates.append(f"{raw_symbol}.NS")
            candidates.append(f"{raw_symbol}.BO")

        end_date_adj = (datetime.datetime.strptime(end_str, "%Y-%m-%d") + datetime.timedelta(days=1)).strftime("%Y-%m-%d")

        for sym in candidates:
            try:
                df = yf.download(sym, start=start_str, end=end_date_adj, interval=interval, progress=False)
                if not df.empty and len(df) >= 5:
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    return df, sym
            except Exception:
                continue

        # Fallback period fetch
        for sym in candidates:
            try:
                df = yf.download(sym, period="1mo", interval="1d", progress=False)
                if not df.empty and len(df) >= 5:
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    return df, sym
            except Exception:
                continue

        return pd.DataFrame(), raw_symbol

    def process_analysis(self):
        ticker_raw = self.ticker_entry.get().strip()
        start_str = self.start_entry.get().strip()
        end_str = self.end_entry.get().strip()
        selected_model_name = self.model_combo.get()

        if not ticker_raw or not start_str or not end_str:
            messagebox.showwarning("Input Error", "Please provide ticker, start date, and end date.")
            return

        try:
            d_start = datetime.datetime.strptime(start_str, "%Y-%m-%d")
            d_end = datetime.datetime.strptime(end_str, "%Y-%m-%d")
        except ValueError:
            messagebox.showerror("Date Error", "Dates must be in YYYY-MM-DD format.")
            return

        if (d_end - d_start).days < 3:
            d_start = d_end - datetime.timedelta(days=30)
            start_str = d_start.strftime("%Y-%m-%d")
            self.start_entry.delete(0, tk.END)
            self.start_entry.insert(0, start_str)

        span_days = (d_end - d_start).days
        interval = "1h" if span_days <= 45 else "1d"

        df, resolved_ticker = self.fetch_stock_data(ticker_raw, start_str, end_str, interval)

        if df.empty or len(df) < 5:
            messagebox.showerror("Symbol Error", f"Could not find market data for '{ticker_raw}'.")
            return

        # Technical Indicators Engine
        df = self.compute_technical_indicators(df)
        self.df_clean = df.dropna().copy()

        # Multi-Feature ML Pipeline
        features = ["Prev_Close", "MA_5", "EMA_9", "RSI"]
        X = self.df_clean[features]
        y = self.df_clean["Close"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        # Model Routing
        if selected_model_name == "Random Forest":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif selected_model_name == "Gradient Boosting":
            model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.08, random_state=42)
        else:
            model = LinearRegression()

        model.fit(X_train, y_train)

        self.df_clean["Predicted"] = model.predict(X)
        self.y_test_pred = model.predict(X_test)
        self.test_indices = y_test.index

        # Metric Calculations
        r2 = metrics.r2_score(y_test, self.y_test_pred)
        mae = metrics.mean_absolute_error(y_test, self.y_test_pred)
        rmse = np.sqrt(metrics.mean_squared_error(y_test, self.y_test_pred))

        last_p = self.df_clean["Close"].iloc[-1]
        first_p = self.df_clean["Close"].iloc[0]
        pct = ((last_p - first_p) / first_p) * 100

        currency = "₹" if (".NS" in resolved_ticker or ".BO" in resolved_ticker) else "$"
        self.cards["last"].config(text=f"{currency}{last_p:.2f}")
        self.cards["change"].config(text=f"{'+' if pct >= 0 else ''}{pct:.2f}%", fg=self.green_candle if pct >= 0 else self.red_candle)
        self.cards["range"].config(text=f"{self.df_clean['High'].max():.2f} / {self.df_clean['Low'].min():.2f}")
        self.cards["r2"].config(text=f"{max(0, r2) * 100:.1f}%", fg=self.accent_blue)
        self.cards["mae"].config(text=f"{mae:.2f}")
        self.cards["rmse"].config(text=f"{rmse:.2f}")

        # Populate Live Treeview Table
        for row in self.tree.get_children():
            self.tree.delete(row)

        for idx, row in self.df_clean.iloc[::-1].iterrows():
            fmt = idx.strftime("%Y-%m-%d %H:%M") if interval != "1d" else idx.strftime("%Y-%m-%d")
            self.tree.insert("", tk.END, values=(
                fmt, f"{row['Open']:.2f}", f"{row['High']:.2f}", f"{row['Low']:.2f}",
                f"{row['Close']:.2f}", f"{row['RSI']:.1f}", f"{row['Predicted']:.2f}"
            ))

        self.draw_chart()

    def draw_chart(self):
        self.ax_price.clear()
        self.ax_vol.clear()
        self.ax_osc.clear()
        self.setup_chart_axes()

        df = self.df_clean
        x_numeric = np.arange(len(df))

        # Re-link Crosshair lines
        self.v_line_price = self.ax_price.axvline(np.nan, color="#505d75", linestyle=":", linewidth=1, visible=False)
        self.h_line_price = self.ax_price.axhline(np.nan, color="#505d75", linestyle=":", linewidth=1, visible=False)
        self.v_line_vol = self.ax_vol.axvline(np.nan, color="#505d75", linestyle=":", linewidth=1, visible=False)
        self.v_line_osc = self.ax_osc.axvline(np.nan, color="#505d75", linestyle=":", linewidth=1, visible=False)

        # 1. CANDLESTICKS / LINE
        if self.chart_mode == "Candlestick":
            width = 0.6
            width2 = 0.12
            up = df[df["Close"] >= df["Open"]]
            down = df[df["Close"] < df["Open"]]

            if not up.empty:
                idx_up = [df.index.get_loc(i) for i in up.index]
                self.ax_price.bar(idx_up, up["Close"] - up["Open"], width, bottom=up["Open"], color=self.green_candle)
                self.ax_price.bar(idx_up, up["High"] - up["Close"], width2, bottom=up["Close"], color=self.green_candle)
                self.ax_price.bar(idx_up, up["Low"] - up["Open"], width2, bottom=up["Open"], color=self.green_candle)

            if not down.empty:
                idx_down = [df.index.get_loc(i) for i in down.index]
                self.ax_price.bar(idx_down, down["Close"] - down["Open"], width, bottom=down["Open"], color=self.red_candle)
                self.ax_price.bar(idx_down, down["High"] - down["Open"], width2, bottom=down["Open"], color=self.red_candle)
                self.ax_price.bar(idx_down, down["Low"] - down["Close"], width2, bottom=down["Close"], color=self.red_candle)
        else:
            self.ax_price.plot(x_numeric, df["Close"], color=self.accent_blue, linewidth=2, label="Close Price")
            self.ax_price.fill_between(x_numeric, df["Close"], df["Close"].min() * 0.99, color=self.accent_blue, alpha=0.1)

        # Overlays: Bollinger Bands, MAs, and AI Path
        self.ax_price.plot(x_numeric, df["BB_Upper"], color="#475569", linestyle=":", linewidth=1, label="BB Upper")
        self.ax_price.plot(x_numeric, df["BB_Lower"], color="#475569", linestyle=":", linewidth=1, label="BB Lower")
        self.ax_price.fill_between(x_numeric, df["BB_Upper"], df["BB_Lower"], color="#334155", alpha=0.15)
        
        self.ax_price.plot(x_numeric, df["MA_5"], color="#f59e0b", linewidth=1.1, linestyle="--", label="MA (5)", alpha=0.85)
        self.ax_price.plot(x_numeric, df["EMA_9"], color="#a855f7", linewidth=1.1, label="EMA (9)", alpha=0.85)

        if len(self.test_indices) > 0:
            test_x = [df.index.get_loc(i) for i in self.test_indices]
            self.ax_price.plot(test_x, self.y_test_pred, color="#06b6d4", linewidth=2, linestyle="-.", label="AI Prediction")

        # Dynamic Price Bounds
        y_min = df["Low"].min()
        y_max = df["High"].max()
        pad = (y_max - y_min) * 0.08
        self.ax_price.set_ylim(y_min - pad, y_max + pad)

        # 2. VOLUME SUBPLOT
        vol_colors = [self.green_candle if c >= o else self.red_candle for c, o in zip(df["Close"], df["Open"])]
        self.ax_vol.bar(x_numeric, df["Volume"], color=vol_colors, alpha=0.6, width=0.7)
        self.ax_vol.set_ylabel("Vol", color=self.text_sub, fontsize=7)
        self.ax_vol.set_ylim(0, df["Volume"].max() * 1.35)

        # 3. OSCILLATOR SUBPLOT (RSI or MACD)
        if self.active_indicator == "RSI":
            self.ax_osc.plot(x_numeric, df["RSI"], color="#ec4899", linewidth=1.2, label="RSI (14)")
            self.ax_osc.axhline(70, color="#ef4444", linestyle=":", linewidth=0.9)
            self.ax_osc.axhline(30, color="#22c55e", linestyle=":", linewidth=0.9)
            self.ax_osc.fill_between(x_numeric, 70, 30, color="#334155", alpha=0.15)
            self.ax_osc.set_ylim(0, 100)
            self.ax_osc.set_ylabel("RSI", color=self.text_sub, fontsize=7)
        else:
            self.ax_osc.plot(x_numeric, df["MACD"], color="#38bdf8", linewidth=1.2, label="MACD")
            self.ax_osc.plot(x_numeric, df["MACD_Signal"], color="#f59e0b", linewidth=1.2, label="Signal")
            hist_colors = [self.green_candle if h >= 0 else self.red_candle for h in df["MACD_Hist"]]
            self.ax_osc.bar(x_numeric, df["MACD_Hist"], color=hist_colors, alpha=0.5, width=0.6)
            self.ax_osc.set_ylabel("MACD", color=self.text_sub, fontsize=7)

        # X-Axis Ticks
        step = max(1, len(df) // 8)
        self.ax_price.set_xticks(x_numeric[::step])
        self.ax_vol.set_xticks(x_numeric[::step])
        self.ax_osc.set_xticks(x_numeric[::step])

        date_labels = [df.index[i].strftime("%b %d\n%H:%M" if (df.index[1] - df.index[0]).total_seconds() < 86400 else "%b %d") for i in x_numeric[::step]]
        self.ax_osc.set_xticklabels(date_labels, color=self.text_sub, fontsize=8)

        self.ax_price.legend(loc="upper right", facecolor="#151924", edgecolor="#242a38", labelcolor=self.text_main, fontsize=7.5)
        self.fig.tight_layout()
        self.canvas.draw()

    def on_mouse_move(self, event):
        if not event.inaxes or self.df_clean.empty:
            self.v_line_price.set_visible(False)
            self.h_line_price.set_visible(False)
            self.v_line_vol.set_visible(False)
            self.v_line_osc.set_visible(False)
            self.canvas.draw_idle()
            return

        x = int(round(event.xdata))
        if 0 <= x < len(self.df_clean):
            row = self.df_clean.iloc[x]
            ts_str = self.df_clean.index[x].strftime("%Y-%m-%d %H:%M" if (self.df_clean.index[1] - self.df_clean.index[0]).total_seconds() < 86400 else "%Y-%m-%d")

            # Update Crosshair positions
            self.v_line_price.set_xdata([x])
            self.h_line_price.set_ydata([event.ydata])
            self.v_line_vol.set_xdata([x])
            self.v_line_osc.set_xdata([x])

            self.v_line_price.set_visible(True)
            self.h_line_price.set_visible(True)
            self.v_line_vol.set_visible(True)
            self.v_line_osc.set_visible(True)

            pred_val = f"{row['Predicted']:.2f}" if "Predicted" in row else "---"
            status_text = (
                f"[{ts_str}]   "
                f"O: {row['Open']:.2f}  |  H: {row['High']:.2f}  |  "
                f"L: {row['Low']:.2f}  |  C: {row['Close']:.2f}  |  "
                f"VOL: {int(row['Volume']):,}  |  RSI: {row['RSI']:.1f}  |  AI PRED: {pred_val}"
            )
            self.chart_status_bar.config(text=status_text)
            self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    app = TradingPlatformApp(root)
    root.mainloop()