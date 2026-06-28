import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# -----------------------------
# Fetch Stock Data
# -----------------------------
def get_stock_data(ticker, period="1y"):
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)

        if df.empty:
            print("❌ No data found. Check ticker (e.g., RELIANCE.NS)")
            return None

        df = df[['Close']].copy()
        df.dropna(inplace=True)

        return df

    except Exception as e:
        print("❌ Error fetching data:", e)
        return None


# -----------------------------
# Prepare Data
# -----------------------------
def prepare_data(df):
    df = df.copy()

    # Predict 10 days ahead
    df['Prediction'] = df['Close'].shift(-10)

    # Remove NaN rows
    df.dropna(inplace=True)

    X = df[['Close']].values   # 2D array
    y = df['Prediction'].values

    return X, y


# -----------------------------
# Train Model
# -----------------------------
def train_model(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model


# -----------------------------
# Predict Future Prices
# -----------------------------
def predict_price(model, df):
    # Take last 10 days closing prices
    last_10_days = df[['Close']].tail(10).values

    predictions = model.predict(last_10_days)
    return predictions


# -----------------------------
# Buy/Sell Signal
# -----------------------------
def generate_signal(current_price, predicted_price):
    change_percent = ((predicted_price - current_price) / current_price) * 100

    if change_percent > 2:
        return "BUY 🟢"
    elif change_percent < -2:
        return "SELL 🔴"
    else:
        return "HOLD 🟡"


# -----------------------------
# Plot Graph
# -----------------------------
def plot_graph(df, predictions):
    plt.figure(figsize=(10, 5))

    # Historical data
    plt.plot(df.index, df['Close'], label="Historical Price")

    # Future predictions
    future_index = pd.date_range(start=df.index[-1], periods=len(predictions)+1)[1:]
    plt.plot(future_index, predictions, linestyle='dashed', label="Predicted")

    plt.title("Stock Price Prediction")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid()

    plt.show()


# -----------------------------
# MAIN FUNCTION
# -----------------------------
def main():
    ticker = input("Enter stock ticker (e.g. AAPL, TSLA, RELIANCE.NS): ").upper()

    print("\n📡 Fetching data...")
    df = get_stock_data(ticker)

    if df is None:
        return

    # Prepare data
    X, y = prepare_data(df)

    if len(X) == 0 or len(y) == 0:
        print("❌ Not enough data to train model.")
        return

    # Train model
    model = train_model(X, y)

    # Predict
    predictions = predict_price(model, df)

    current_price = df['Close'].iloc[-1]
    predicted_price = predictions[-1]

    signal = generate_signal(current_price, predicted_price)

    # Output
    print("\n📊 RESULTS:")
    print(f"Current Price: {current_price:.2f}")
    print(f"Predicted Price (10 days ahead): {predicted_price:.2f}")
    print(f"Signal: {signal}")

    # Plot
    plot_graph(df, predictions)


# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    main()
    