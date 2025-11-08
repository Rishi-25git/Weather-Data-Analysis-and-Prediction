# Weather Data Analysis & Prediction (Tkinter)

This project is a self-contained Weather Data Analysis & Prediction GUI built with Python and Tkinter.

## Features
- Load historical weather CSV (must contain `date` column and columns like `temperature`, `humidity`).
- Visualize time series and rolling mean.
- Show summary statistics and data preview.
- Train a simple forecasting model using past `n` days (lag features) with either Linear Regression or Random Forest.
- Predict next `k` days and save predictions to CSV.

## How to run
1. Create a Python virtual environment and install requirements:
```
python -m venv venv
venv\\Scripts\\activate   # Windows
source venv/bin/activate  # macOS / Linux
pip install -r requirements.txt
```

2. Run the GUI:
```
python main.py
```

3. Use "Use sample data" to load the included `sample_weather_data.csv` or load your own CSV file (must contain `date`).

## Files
- `main.py` - Tkinter GUI application
- `utils.py` - small helper utilities
- `sample_weather_data.csv` - synthetic sample dataset (2020-01-01 to 2024-12-31)
- `requirements.txt` - Python dependencies
- `README.md` - this file

## Notes
- The forecasting is done using a simple lag-feature approach. For more advanced time-series forecasting (Prophet, ARIMA), you'll need to install additional packages and adapt the code.
