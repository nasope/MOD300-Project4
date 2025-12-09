"""Helpers for Topic 2 (Ebola tasks)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.neural_network import MLPRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

def country_files():
    """Return mapping of country names to data file paths."""
    return {
        "Guinea": "data/ebola_cases_guinea.dat",
        "Liberia": "data/ebola_cases_liberia.dat",
        "Sierra Leone": "data/ebola_cases_sierra_leone.dat",
    }

def load_country_data(country):
    """Load days, new cases, and cumulative cases for a country."""
    files = country_files()
    df = pd.read_csv(files[country], sep="\t")
    df["Days"] = pd.to_numeric(df["Days"], errors="coerce")
    df["NumOutbreaks"] = pd.to_numeric(df["NumOutbreaks"], errors="coerce")
    df = df.dropna(subset=["Days", "NumOutbreaks"]).sort_values("Days")
    days = df["Days"].to_numpy()
    new_cases = df["NumOutbreaks"].to_numpy()
    cumulative = new_cases.cumsum()
    return days, new_cases, cumulative


def load_all_countries():
    """Load data for all countries."""
    files = country_files()
    data = {}
    for country in files:
        data[country] = load_country_data(country)
    return data


def topic2_task0_plot(country):
    """Plot new cases and cumulative cases for a country."""
    days, new_cases, cumulative = load_country_data(country)
    fig, ax_left = plt.subplots()
    ax_right = ax_left.twinx()
    ax_left.scatter(days, new_cases, label="New cases")
    ax_left.set_ylabel("New cases")
    ax_right.plot(days, cumulative, label="Cumulative cases")
    ax_right.set_ylabel("Cumulative cases")
    ax_left.set_xlabel("Days since first outbreak")
    ax_left.set_title(f"Ebola outbreaks in {country}")
    ax_left.grid(True)
    fig.tight_layout()
    return fig, (ax_left, ax_right), (days, new_cases, cumulative)


def train_linear(days, cumulative):
    """Fit a simple linear regression."""
    model = LinearRegression()
    model.fit(days.reshape(-1, 1), cumulative)
    slope = model.coef_[0]
    intercept = model.intercept_
    return model, slope, intercept


def plot_linear_fit(days, cumulative, model, country, ax=None):
    """Plot linear fit on cumulative cases."""
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(days, cumulative, label="Data")
    grid = np.linspace(days.min(), days.max(), 200)
    ax.plot(grid, model.predict(grid.reshape(-1, 1)), label="Linear fit")
    ax.set_xlabel("Days since first outbreak")
    ax.set_ylabel("Cumulative cases")
    ax.set_title(f"Linear regression – {country}")
    ax.legend()
    ax.grid(True)
    return ax


def topic2_linear_models():
    """Train linear models for all countries."""
    data = load_all_countries()
    results = {}
    for country, (days, _, cumulative) in data.items():
        model, slope, intercept = train_linear(days, cumulative)
        results[country] = {
            "model": model,
            "slope": slope,
            "intercept": intercept,
            "r2": model.score(days.reshape(-1, 1), cumulative),
        }
    return results

def train_polynomial(days, cumulative, degree=2):
    """Fit a polynomial regression of given degree."""
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree)),
        ("linear", LinearRegression()),
    ])
    model.fit(days.reshape(-1, 1), cumulative)
    pred = model.predict(days.reshape(-1, 1))
    score = r2_score(cumulative, pred)
    return model, score


def plot_polynomial_fit(days, cumulative, model, country, label, ax=None):
    """Plot polynomial fit on cumulative cases."""
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(days, cumulative, label="Data")
    grid = np.linspace(days.min(), days.max(), 200)
    ax.plot(grid, model.predict(grid.reshape(-1, 1)), label=label)
    ax.set_xlabel("Days since first outbreak")
    ax.set_ylabel("Cumulative cases")
    ax.set_title(f"Polynomial regression – {country}")
    ax.legend()
    ax.grid(True)
    return ax


def topic2_polynomial_models(degrees=(2, 3)):
    """Train polynomial models for all countries."""
    data = load_all_countries()
    results = {}
    for country, (days, _, cumulative) in data.items():
        models = {}
        for deg in degrees:
            model, score = train_polynomial(days, cumulative, degree=deg)
            models[deg] = {"model": model, "r2": score}
        results[country] = models
    return results


def train_mlp(days, cumulative, hidden_layer_sizes=(32, 32), test_size=0.2, random_state=0):
    """Fit a small MLP regressor on the series."""
    x_vals = days.reshape(-1, 1).astype(float)
    y = cumulative.astype(float)
    n = len(x_vals)
    n_test = int(np.ceil(test_size * n))
    n_train = n - n_test
    x_train, x_test = x_vals[:n_train], x_vals[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_train_scaled = x_scaler.fit_transform(x_train)
    x_test_scaled = x_scaler.transform(x_test)
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        max_iter=5000,
        random_state=random_state,
    )
    model.fit(x_train_scaled, y_train_scaled)
    train_pred = y_scaler.inverse_transform(
        model.predict(x_train_scaled).reshape(-1, 1)
    ).ravel()
    test_pred = y_scaler.inverse_transform(
        model.predict(x_test_scaled).reshape(-1, 1)
    ).ravel()
    metrics = {
        "train_r2": r2_score(y_train, train_pred),
        "test_r2": r2_score(y_test, test_pred) if len(y_test) > 0 else np.nan,
        "train_rmse": np.sqrt(mean_squared_error(y_train, train_pred)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, test_pred))
        if len(y_test) > 0
        else np.nan,
    }
    splits = (x_train, x_test, y_train, y_test)
    scalers = (x_scaler, y_scaler)
    preds = (train_pred, test_pred)
    return model, splits, scalers, preds, metrics


def plot_mlp_fit(days, cumulative, model, x_scaler, y_scaler, country, ax=None):
    """Plot MLP fit on cumulative cases."""
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(days, cumulative, label="Data")
    grid = np.linspace(days.min(), days.max(), 200).reshape(-1, 1)
    grid_scaled = x_scaler.transform(grid)
    curve = y_scaler.inverse_transform(model.predict(grid_scaled).reshape(-1, 1)).ravel()
    ax.plot(grid.ravel(), curve, label="Neural network")
    ax.set_xlabel("Days since first outbreak")
    ax.set_ylabel("Cumulative cases")
    ax.set_title(f"Neural network – {country}")
    ax.legend()
    ax.grid(True)
    return ax


def topic2_neural_models(hidden_layer_sizes=(32, 32), test_size=0.2, random_state=0):
    """Train MLP models for all countries."""
    data = load_all_countries()
    results = {}
    for country, (days, _, cumulative) in data.items():
        model, splits, scalers, preds, metrics = train_mlp(
            days,
            cumulative,
            hidden_layer_sizes=hidden_layer_sizes,
            test_size=test_size,
            random_state=random_state,
        )
        results[country] = {
            "model": model,
            "splits": splits,
            "scalers": scalers,
            "preds": preds,
            "metrics": metrics,
        }
    return results


def create_sequences(values, n_steps):
    """Turn a 1D series into overlapping sequences."""
    x_list, y_list = [], []
    for i in range(len(values)):
        end = i + n_steps
        if end > len(values) - 1:
            break
        x_list.append(values[i:end])
        y_list.append(values[end])
    return np.array(x_list), np.array(y_list)


def train_lstm(cumulative, n_steps=3, test_size=0.2, epochs=50, batch_size=1, verbose=0):
    """Train a small LSTM on the cumulative series."""
    data = cumulative.astype(np.float32)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data.reshape(-1, 1)).ravel()
    x_seq, y_seq = create_sequences(scaled, n_steps=n_steps)
    split_idx = int(len(x_seq) * (1 - test_size))
    x_train, x_test = x_seq[:split_idx], x_seq[split_idx:]
    y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
    x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))
    model = Sequential()
    model.add(LSTM(32, activation="relu", input_shape=(n_steps, 1)))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
        shuffle=False,
    )
    train_pred = scaler.inverse_transform(model.predict(x_train, verbose=0)).ravel()
    test_pred = scaler.inverse_transform(model.predict(x_test, verbose=0)).ravel()
    y_train_act = scaler.inverse_transform(y_train.reshape(-1, 1)).ravel()
    y_test_act = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    metrics = {
        "train_r2": r2_score(y_train_act, train_pred) if len(train_pred) else np.nan,
        "test_r2": r2_score(y_test_act, test_pred) if len(test_pred) else np.nan,
    }
    splits = (x_train, x_test, y_train, y_test)
    preds = (train_pred, test_pred)
    return model, scaler, splits, preds, metrics


def predict_future_lstm(model, scaler, last_sequence, n_future):
    """Predict future points with an LSTM sequence."""
    out = []
    seq = last_sequence.copy()
    for _ in range(n_future):
        x_input = seq.reshape((1, len(seq), 1))
        pred_scaled = model.predict(x_input, verbose=0)[0, 0]
        out.append(pred_scaled)
        seq = np.append(seq[1:], pred_scaled)
    preds = scaler.inverse_transform(np.array(out).reshape(-1, 1)).ravel()
    return preds


def plot_lstm_fit(days, cumulative, model, scaler, n_steps, country, n_future=30, ax=None):
    """Plot LSTM fit and a short forecast."""
    if ax is None:
        _, ax = plt.subplots()
    ax.scatter(days, cumulative, label="Data")
    scaled = scaler.transform(cumulative.reshape(-1, 1)).ravel()
    x_all, _ = create_sequences(scaled, n_steps=n_steps)
    x_all = x_all.reshape((x_all.shape[0], x_all.shape[1], 1))
    fitted_scaled = model.predict(x_all, verbose=0)
    fitted = scaler.inverse_transform(fitted_scaled).ravel()
    fitted_days = days[n_steps:n_steps + len(fitted)]
    ax.plot(fitted_days, fitted, label="LSTM fitted")
    future_start = scaled[-n_steps:]
    future_pred = predict_future_lstm(
        model,
        scaler,
        future_start,
        n_future=n_future,
    )
    future_days = np.arange(days[-1] + 1, days[-1] + 1 + n_future)
    ax.plot(
        future_days,
        future_pred,
        linestyle="--",
        label=f"LSTM future (+{n_future}d)",
    )
    ax.set_xlabel("Days since first outbreak")
    ax.set_ylabel("Cumulative cases")
    ax.set_title(f"LSTM forecast – {country}")
    ax.legend()
    ax.grid(True)
    return ax


def topic2_lstm_models(n_steps=3, test_size=0.2, epochs=100, batch_size=1, verbose=0):
    """Train LSTM models for all countries."""
    data = load_all_countries()
    results = {}
    for country, (_, _, cumulative) in data.items():
        model, scaler, splits, preds, metrics = train_lstm(
            cumulative,
            n_steps=n_steps,
            test_size=test_size,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
        )
        results[country] = {
            "model": model,
            "scaler": scaler,
            "splits": splits,
            "preds": preds,
            "metrics": metrics,
        }
    return results
