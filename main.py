import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import os
from datetime import timedelta

plt.rcParams['figure.figsize'] = (6,4)

class WeatherApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Weather Data Analysis & Prediction")
        self.geometry("1000x650")
        self.resizable(True, True)
        self._create_widgets()
        self.df = None
        self.model = None

    def _create_widgets(self):
        frm = ttk.Frame(self)
        frm.pack(fill="both", expand=True, padx=10, pady=10)

        # Left controls
        left = ttk.Frame(frm, width=300)
        left.pack(side="left", fill="y", padx=(0,10))

        ttk.Label(left, text="Weather Data Analysis", font=("Segoe UI", 14, "bold")).pack(pady=5)

        ttk.Button(left, text="Load CSV", command=self.load_csv).pack(fill="x", pady=4)
        ttk.Button(left, text="Use sample data", command=self.load_sample).pack(fill="x", pady=4)
        ttk.Button(left, text="Show Summary Stats", command=self.show_stats).pack(fill="x", pady=4)
        ttk.Button(left, text="Show Preview (10 rows)", command=self.show_preview).pack(fill="x", pady=4)

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=6)

        ttk.Label(left, text="Visualization", font=("Segoe UI", 11, "bold")).pack(pady=4)
        self.feature_var = tk.StringVar(value="temperature")
        ttk.Label(left, text="Feature:").pack(anchor="w")
        ttk.Combobox(left, textvariable=self.feature_var, values=["temperature", "humidity"]).pack(fill="x", pady=2)
        ttk.Button(left, text="Plot Time Series", command=self.plot_timeseries).pack(fill="x", pady=4)
        ttk.Button(left, text="Plot Rolling Mean", command=self.plot_rolling).pack(fill="x", pady=4)

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=6)

        ttk.Label(left, text="Prediction", font=("Segoe UI", 11, "bold")).pack(pady=4)
        self.model_var = tk.StringVar(value="LinearRegression")
        ttk.Combobox(left, textvariable=self.model_var, values=["LinearRegression", "RandomForest"]).pack(fill="x", pady=2)
        ttk.Label(left, text="Train using (days as integer):").pack(anchor="w")
        self.lag_entry = ttk.Entry(left); self.lag_entry.insert(0, "7"); self.lag_entry.pack(fill="x", pady=2)
        ttk.Label(left, text="Predict next (days):").pack(anchor="w")
        self.horizon_entry = ttk.Entry(left); self.horizon_entry.insert(0, "7"); self.horizon_entry.pack(fill="x", pady=2)
        ttk.Button(left, text="Train Model", command=self.train_model).pack(fill="x", pady=4)
        ttk.Button(left, text="Predict Future", command=self.predict_future).pack(fill="x", pady=4)
        ttk.Button(left, text="Save Predicted CSV", command=self.save_predictions).pack(fill="x", pady=4)

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=6)
        ttk.Button(left, text="Exit", command=self.quit).pack(fill="x", pady=4)

        # Right area - plots and text
        right = ttk.Frame(frm)
        right.pack(side="left", fill="both", expand=True)
        self.text = tk.Text(right, height=8)
        self.text.pack(fill="x", pady=(0,8))
        self.fig = plt.Figure(figsize=(8,4))
        self.ax = self.fig.subplots()
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files","*.csv"),("All files","*.*")])
        if not path: return
        try:
            df = pd.read_csv(path, parse_dates=["date"])
        except Exception:
            df = pd.read_csv(path)  # try without parse
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'], errors='coerce')
        if 'date' not in df.columns:
            messagebox.showerror("Error", "CSV must contain a 'date' column")
            return
        df = df.sort_values("date").reset_index(drop=True)
        self.df = df
        self._log(f"Loaded {len(df)} rows from {os.path.basename(path)}")

    def load_sample(self):
        here = os.path.join(os.path.dirname(__file__), "sample_weather_data.csv")
        if os.path.exists(here):
            self.df = pd.read_csv(here, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
            self._log("Loaded sample_weather_data.csv")
        else:
            self._log("sample_weather_data.csv not found in project folder. Please load your CSV.")

    def show_stats(self):
        if self.df is None:
            messagebox.showinfo("Info", "Load data first")
            return
        stats = self.df.describe().transpose()
        self._log("Summary statistics:\n" + stats.to_string())
    
    def show_preview(self):
        if self.df is None:
            messagebox.showinfo("Info", "Load data first")
            return
        self._log("Preview (first 10 rows):\n" + self.df.head(10).to_string(index=False))

    def plot_timeseries(self):
        if self.df is None:
            messagebox.showinfo("Info","Load data first"); return
        feature = self.feature_var.get()
        if feature not in self.df.columns:
            messagebox.showerror("Error", f"Feature '{feature}' not found in data"); return
        self.ax.clear()
        self.ax.plot(self.df['date'], self.df[feature], linewidth=1)
        self.ax.set_title(f"Time series: {feature}")
        self.ax.set_xlabel("Date"); self.ax.set_ylabel(feature)
        self.fig.autofmt_xdate()
        self.canvas.draw()
        self._log(f"Plotted time series for '{feature}'")

    def plot_rolling(self):
        if self.df is None:
            messagebox.showinfo("Info","Load data first"); return
        feature = self.feature_var.get()
        window = 30
        self.ax.clear()
        self.ax.plot(self.df['date'], self.df[feature], alpha=0.4, label="original")
        self.ax.plot(self.df['date'], self.df[feature].rolling(window, min_periods=1).mean(), linewidth=2, label=f"rolling mean ({window})")
        self.ax.legend()
        self.ax.set_title(f"{feature} with rolling mean")
        self.fig.autofmt_xdate()
        self.canvas.draw()
        self._log("Plotted rolling mean")

    def _log(self, text):
        self.text.delete("1.0", tk.END)
        self.text.insert(tk.END, text)

    def _create_lag_features(self, series, lag):
        X, y = [], []
        for i in range(lag, len(series)):
            X.append(series[i-lag:i])
            y.append(series[i])
        return np.array(X), np.array(y)

    def train_model(self):
        if self.df is None:
            messagebox.showinfo("Info","Load data first"); return
        try:
            lag = int(self.lag_entry.get())
            if lag < 1: raise ValueError
        except Exception:
            messagebox.showerror("Error","Enter valid integer for lag days"); return
        feature = self.feature_var.get()
        series = self.df[feature].values
        X, y = self._create_lag_features(series, lag)
        # train-test split (80-20)
        split = int(len(X)*0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        model_name = self.model_var.get()
        if model_name == "LinearRegression":
            model = LinearRegression()
            model.fit(X_train, y_train)
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
        self.model = {"model": model, "lag": lag, "feature": feature, "last_series": series}
        score = model.score(X_test, y_test) if len(X_test)>0 else None
        self._log(f"Trained {model_name} with lag={lag}. Test R^2: {score:.4f}" if score is not None else f"Trained {model_name} (no test set)")
    
    def predict_future(self):
        if self.model is None:
            messagebox.showinfo("Info","Train a model first"); return
        try:
            days = int(self.horizon_entry.get())
            if days < 1: raise ValueError
        except Exception:
            messagebox.showerror("Error","Enter valid integer for prediction horizon"); return
        model = self.model['model']; lag = self.model['lag']; feature = self.model['feature']
        last_series = list(self.model['last_series'][-lag:])  # seed
        preds = []
        for i in range(days):
            X_in = np.array(last_series[-lag:]).reshape(1,-1)
            p = model.predict(X_in)[0]
            preds.append(p)
            last_series.append(p)
        # create dates for predictions
        last_date = pd.to_datetime(self.df['date'].iloc[-1])
        pred_dates = [last_date + timedelta(days=i+1) for i in range(days)]
        pred_df = pd.DataFrame({"date": pred_dates, feature: np.round(preds,3)})
        # plot actual + predicted
        self.ax.clear()
        self.ax.plot(self.df['date'], self.df[feature], label="actual")
        self.ax.plot(pred_df['date'], pred_df[feature], linestyle='--', marker='o', label="predicted")
        self.ax.set_title(f"Actual and predicted ({feature})")
        self.ax.legend()
        self.fig.autofmt_xdate()
        self.canvas.draw()
        self.pred_df = pred_df  # store for saving
        self._log(f"Predicted next {days} days for '{feature}'.\n\n" + pred_df.to_string(index=False))

    def save_predictions(self):
        if not hasattr(self, "pred_df") or self.pred_df is None:
            messagebox.showinfo("Info","No predictions to save. Run Predict Future first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files","*.csv")])
        if not path: return
        self.pred_df.to_csv(path, index=False)
        messagebox.showinfo("Saved", f"Predictions saved to {path}")

if __name__ == "__main__":
    app = WeatherApp()
    app.mainloop()
