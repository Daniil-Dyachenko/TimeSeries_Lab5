"""
ЛАБОРАТОРНА РОБОТА №5
АЛГОРИТМИ КОВЗНОГО ВІКНА ДЛЯ ОБРОБКИ TIME SERIES
"""

import numpy as np
import pandas as pd
import matplotlib

import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
from datetime import datetime, timedelta
from scipy import stats as scipy_stats
import requests
from bs4 import BeautifulSoup
import re

matplotlib.use('Agg')
warnings.filterwarnings('ignore')
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (14, 8)

class DataLoader:
    """Завантаження реальних та синтетичних даних"""

    def load_real_data(self):
        """Парсинг даних з Minfin"""
        print("\nПарсинг даних з Minfin.com.ua...")

        url = 'https://index.minfin.com.ua/ua/labour/wagemin/'
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        try:
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                df_list = pd.read_html(response.text)
                if df_list:
                    df = df_list[0]
                    return self._process_minfin_data(df)
        except Exception as e:
            print(f"Помилка парсингу: {e}")

        print("Використовуємо резервні дані")
        return self._generate_backup_data()

    def _process_minfin_data(self, df):
        """Обробка спарсених даних"""
        df = df.dropna()
        df.columns = ['period', 'total', 'children_under_6', 'children_6_18',
                      'working_age', 'disabled']

        dates, values = [], []
        for _, row in df.iterrows():
            period_str = str(row['period'])
            match = re.search(r'з\s+(\d{2})\.(\d{2})\.(\d{4})', period_str)
            if match:
                day, month, year = match.groups()
                try:
                    date = pd.to_datetime(f"{day}.{month}.{year}", format='%d.%m.%Y')
                    dates.append(date)
                    values.append(float(row['total']))
                except:
                    continue

        dates = np.array(dates)
        values = np.array(values)
        sorted_idx = np.argsort(dates)

        result = {
            'dates': dates[sorted_idx],
            'values': values[sorted_idx],
            'source': 'minfin'
        }

        self._save_parsed_data(result)

        return result

    def _save_parsed_data(self, data, directory='parsed_data'):
        """Збереження даних у CSV"""
        os.makedirs(directory, exist_ok=True)

        df = pd.DataFrame({
            'date': data['dates'],
            'living_wage': data['values']
        })

        if len(df) > 0 and hasattr(df['date'].iloc[0], 'year'):
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month

        filepath = os.path.join(directory, 'parsed_minfin_data.csv')
        df.to_csv(filepath, index=False, encoding='utf-8-sig')
        print(f"Дані збережено: {filepath}")

    def _generate_backup_data(self):
        """Резервні реалістичні дані"""
        dates = pd.date_range(start='2000-01-01', end='2025-01-01', freq='QS')
        n = len(dates)
        base = 270
        growth_rate = 0.08
        years = np.arange(n) / 4
        values = base * np.exp(growth_rate * years) + np.random.normal(0, 20, n)

        return {
            'dates': dates.to_numpy(),
            'values': values,
            'source': 'backup'
        }

    def generate_synthetic_data(self, n=10000, anomaly_ratio=0.10):
        """Генерація синтетичних даних з кубічним трендом, сезонністю та аномаліями"""

        dates = pd.date_range(start='2000-01-01', periods=n, freq='D')
        x = np.arange(n)

        if n > 500:
            x_scaled = x / (n / 200)
            a0, a1, a2, a3 = 2000, 45, 0.8, 0.002
            ideal_trend = a0 + a1 * x_scaled + a2 * x_scaled ** 2 + a3 * x_scaled ** 3
        else:
            a0, a1, a2, a3 = 2000, 45, 0.8, 0.002
            ideal_trend = a0 + a1 * x + a2 * x ** 2 + a3 * x ** 3

        seasonal_annual = 100 * np.sin(2 * np.pi * x / 365.25)
        seasonal_quarterly = 50 * np.sin(2 * np.pi * x / 91.25)
        seasonal = seasonal_annual + seasonal_quarterly

        dsig = 150 if n <= 500 else np.std(ideal_trend) * 0.01
        noise = np.random.normal(0, dsig, n)

        data_with_noise = ideal_trend + seasonal + noise

        n_anomalies = int(n * anomaly_ratio)
        Q_AV = 6
        anomaly_indices = np.random.choice(n, n_anomalies, replace=False)
        anomaly_indices.sort()

        values = data_with_noise.copy()
        for idx in anomaly_indices:
            values[idx] += np.random.choice([-1, 1]) * Q_AV * dsig

        print(f"Параметри генерації:")
        print(f"Тренд: кубічний (y = {a0} + {a1}x + {a2}x² + {a3}x³)")
        print(f"Сезонність: річна + квартальна")
        print(f"Шум: N(0, {dsig:.2f})")
        print(f"Аномалії: {n_anomalies} ({anomaly_ratio * 100:.1f}%)")
        print(f"СКВ: {np.std(values):.2f}")

        return {
            'dates': dates.to_numpy(),
            'values': values,
            'source': 'synthetic',
            'components': {
                'trend': ideal_trend,
                'seasonal': seasonal,
                'noise': noise,
                'ideal_trend': ideal_trend,
                'data_with_noise': data_with_noise,
                'anomaly_indices': anomaly_indices
            }
        }

class MovingAverageProcessor:
    """Алгоритми ковзного середнього"""

    def simple_ma(self, data, window):
        """Simple Moving Average"""
        n = len(data)
        ma = np.zeros(n)

        for i in range(n):
            if i < window - 1:
                ma[i] = np.mean(data[:i + 1])
            else:
                ma[i] = np.mean(data[i - window + 1:i + 1])

        return ma

    def exponential_ma(self, data, alpha):
        """Exponential Moving Average"""
        n = len(data)
        ema = np.zeros(n)
        ema[0] = data[0]

        for i in range(1, n):
            ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]

        return ema

    def weighted_ma(self, data, window):
        """Weighted Moving Average"""
        n = len(data)
        wma = np.zeros(n)
        weights = np.arange(1, window + 1)
        weights = weights / weights.sum()

        for i in range(n):
            if i < window - 1:
                w = np.arange(1, i + 2)
                w = w / w.sum()
                wma[i] = np.sum(data[:i + 1] * w)
            else:
                wma[i] = np.sum(data[i - window + 1:i + 1] * weights)

        return wma


class TrendAnalyzer:
    """Автоматичне визначення типу тренду"""

    def detect_trend_type(self, data, n_samples=None):
        """
        Визначає тип тренду: лінійний, квадратичний, кубічний
        Повертає найкращу модель на основі R² та AIC
        """
        if n_samples is None:
            n_samples = min(len(data), 1000)

        if len(data) > n_samples:
            step = len(data) // n_samples
            data_sample = data[::step]
        else:
            data_sample = data

        x = np.arange(len(data_sample))

        results = {}

        for degree in [1, 2, 3]:
            coeffs = np.polyfit(x, data_sample, degree)
            fitted = np.polyval(coeffs, x)

            ss_res = np.sum((data_sample - fitted) ** 2)
            ss_tot = np.sum((data_sample - np.mean(data_sample)) ** 2)
            r2 = 1 - (ss_res / ss_tot)

            rmse = np.sqrt(np.mean((data_sample - fitted) ** 2))

            n = len(data_sample)
            k = degree + 1
            aic = n * np.log(ss_res / n) + 2 * k

            bic = n * np.log(ss_res / n) + k * np.log(n)

            results[degree] = {
                'coeffs': coeffs,
                'r2': r2,
                'rmse': rmse,
                'aic': aic,
                'bic': bic,
                'degree': degree
            }

        best_degree = 1
        best_aic = np.inf

        for degree in [3, 2, 1]:
            result = results[degree]
            if result['r2'] > 0.90 and result['aic'] < best_aic:
                best_aic = result['aic']
                best_degree = degree

        for degree in [3, 2]:
            if degree == best_degree and degree - 1 in results:
                higher = results[degree]
                lower = results[degree - 1]

                r2_improvement = higher['r2'] - lower['r2']

                aic_improvement = lower['aic'] - higher['aic']

                rmse_improvement = (lower['rmse'] - higher['rmse']) / lower['rmse']

                if aic_improvement > 50:
                    pass
                elif rmse_improvement > 0.20:
                    pass
                elif r2_improvement < 0.001 and aic_improvement < 10:
                    best_degree = degree - 1
                    print(f"Обрано простішу модель: покращення R²={r2_improvement:.4f}, AIC={aic_improvement:.2f}")

        if best_degree > 1:
            lower = results[best_degree - 1]
            higher = results[best_degree]
            r2_impr = (higher['r2'] - lower['r2']) * 100
            aic_impr = lower['aic'] - higher['aic']
            rmse_impr = (lower['rmse'] - higher['rmse']) / lower['rmse'] * 100

        trend_names = {1: 'лінійний', 2: 'квадратичний', 3: 'кубічний'}

        print(f"\nРезультати тестування:")
        for degree in [1, 2, 3]:
            r = results[degree]
            marker = "✓" if degree == best_degree else " "
            print(f"{marker} Степінь {degree}: R²={r['r2']:.6f}, RMSE={r['rmse']:.2f}, AIC={r['aic']:.2f}")

        return {
            'degree': best_degree,
            'name': trend_names[best_degree],
            'coeffs': results[best_degree]['coeffs'],
            'r2': results[best_degree]['r2'],
            'rmse': results[best_degree]['rmse'],
            'all_results': results
        }

class ARIMAProcessor:
    """Автокореляційні модель ARIMA з адаптивним підбором d"""

    def auto_arima_selection(self, data, max_p=5, max_d=2, max_q=5, trend_info=None):
        """Автоматичний підбір з урахуванням типу тренду"""
        from statsmodels.tsa.stattools import adfuller

        n = len(data)

        if n > 1000:
            test_data = data[::10]
        else:
            test_data = data

        if trend_info and 'degree' in trend_info:
            d_suggested = min(trend_info['degree'], max_d)
        else:
            d_suggested = None

        if d_suggested is not None:
            d = d_suggested
        else:
            d = 0
            temp_data = test_data.copy()

            for i in range(max_d + 1):
                try:
                    adf_result = adfuller(temp_data, maxlag=min(20, len(temp_data) // 5))
                    if adf_result[1] < 0.05:
                        d = i
                        break
                    temp_data = np.diff(temp_data)
                except:
                    d = 1
                    break

            if d == 0 and np.std(np.diff(test_data)) > np.std(test_data) * 0.01:
                d = 1

        print(f"Тестування моделі з d={d}...")

        if n > 1000:
            max_p_actual = min(2, max_p)
            max_q_actual = min(2, max_q)
            max_complexity = 3
        else:
            max_p_actual = min(3, max_p)
            max_q_actual = min(3, max_q)
            max_complexity = 4

        best_aic = np.inf
        best_order = (1, d, 1)
        best_model = None

        test_orders = []
        for p in range(0, max_p_actual + 1):
            for q in range(0, max_q_actual + 1):
                if 0 < p + q <= max_complexity:
                    test_orders.append((p, d, q))

        test_orders.sort(key=lambda x: x[0] + x[2])

        for order in test_orders[:10]:
            try:
                from statsmodels.tsa.arima.model import ARIMA

                if n > 1000:
                    train_sample = data[::5]
                else:
                    train_sample = data

                model = ARIMA(train_sample, order=order)

                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = model.fit(method_kwargs={'maxiter': 200})

                converged = fitted.mle_retvals.get('converged', True) if hasattr(fitted, 'mle_retvals') else True

                test_steps = min(50, len(train_sample) // 10)
                forecast_test = fitted.forecast(steps=test_steps)

                if np.all(train_sample > 0) and np.any(forecast_test < 0):
                    continue

                forecast_std = np.std(forecast_test)
                if forecast_std < 1.0:
                    continue

                if converged and fitted.aic < best_aic:
                    best_aic = fitted.aic
                    best_order = order
                    best_model = fitted

            except Exception as e:
                continue

        if best_model is None:
            print(f"Використовуємо ARIMA(1,{d},1) за замовчуванням")
            best_order = (1, d, 1)
        else:
            print(f"Обрано: ARIMA{best_order}")

        return best_order

    def fit_arima(self, data, order):
        """Навчання ARIMA моделі"""
        try:
            from statsmodels.tsa.arima.model import ARIMA
            model = ARIMA(data, order=order)
            fitted_model = model.fit(method_kwargs={'maxiter': 200})
            return fitted_model
        except Exception as e:
            print(f"Помилка навчання ARIMA: {e}")
            return None

class ModelOptimizer:
    """Оптимізація параметрів моделей"""

    def __init__(self):
        self.ma_processor = MovingAverageProcessor()

    def optimize_ma_window(self, data, min_window=3, max_window=50):
        """Оптимізація розміру вікна MA"""
        max_window = min(max_window, len(data) // 4)
        windows = range(min_window, max_window + 1, 2)

        results = []
        for w in windows:
            ma_values = self.ma_processor.simple_ma(data, w)
            rmse = np.sqrt(np.mean((data[w - 1:] - ma_values[w - 1:]) ** 2))
            results.append({'window': w, 'rmse': rmse})

        best = min(results, key=lambda x: x['rmse'])

        return {
            'best_window': best['window'],
            'best_rmse': best['rmse'],
            'all_results': results
        }

    def optimize_wma_window(self, data, min_window=3, max_window=50):
        """Оптимізація розміру вікна WMA"""
        max_window = min(max_window, len(data) // 4)
        windows = range(min_window, max_window + 1, 2)

        results = []
        for w in windows:
            wma_values = self.ma_processor.weighted_ma(data, w)
            rmse = np.sqrt(np.mean((data[w - 1:] - wma_values[w - 1:]) ** 2))
            results.append({'window': w, 'rmse': rmse})

        best = min(results, key=lambda x: x['rmse'])

        return {
            'best_window': best['window'],
            'best_rmse': best['rmse'],
            'all_results': results
        }

    def optimize_ema_alpha(self, data):
        """Оптимізація параметра α для EMA з обмеженням діапазону для уникнення overfitting"""
        alphas = np.linspace(0.05, 0.7, 14)

        results = []
        for alpha in alphas:
            ema_values = self.ma_processor.exponential_ma(data, alpha)

            rmse_full = np.sqrt(np.mean((data - ema_values) ** 2))

            test_size = max(3, len(data) // 5)
            rmse_test = np.sqrt(np.mean((data[-test_size:] - ema_values[-test_size:]) ** 2))

            overfitting_penalty = max(0, (rmse_full - rmse_test) * 2)
            adjusted_rmse = rmse_full + overfitting_penalty

            results.append({
                'alpha': alpha,
                'rmse': rmse_full,
                'rmse_adjusted': adjusted_rmse
            })

        best = min(results, key=lambda x: x['rmse_adjusted'])

        return {
            'best_alpha': best['alpha'],
            'best_rmse': best['rmse'],
            'all_results': results
        }

    def grid_search_arima(self, data):
        """Grid Search з перевіркою стабільності та валідацією"""
        from statsmodels.tsa.arima.model import ARIMA

        n = len(data)

        if n < 40:

            p_range = range(0, 3)
            d_range = range(0, 3)
            q_range = range(0, 3)
            max_complexity = 4

            best_aic = np.inf
            best_order = None
            results_list = []

            for p in p_range:
                for d in d_range:
                    for q in q_range:
                        if p + q > max_complexity or p + q == 0:
                            continue

                        try:
                            import warnings
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")

                                model = ARIMA(data, order=(p, d, q))
                                fitted = model.fit()

                                test_steps = min(10, n // 4)
                                forecast = fitted.forecast(steps=test_steps)

                                if np.all(data > 0) and np.any(forecast < 0):
                                    continue

                                if np.any(forecast > data[-1] * 2.5):
                                    continue

                                converged = fitted.mle_retvals.get('converged', True) if hasattr(fitted,
                                                                                                 'mle_retvals') else True

                                results_list.append({
                                    'order': (p, d, q),
                                    'aic': fitted.aic,
                                    'bic': fitted.bic,
                                    'converged': converged
                                })

                                if converged and fitted.aic < best_aic:
                                    best_aic = fitted.aic
                                    best_order = (p, d, q)

                        except:
                            continue

            if best_order is None and results_list:
                best_result = min(results_list, key=lambda x: x['aic'])
                best_order = best_result['order']

            return {
                'best_order': best_order,
                'best_score': best_aic,
                'all_results': results_list
            }

        train_size = int(n * 0.8)
        train_data = data[:train_size]
        test_data = data[train_size:]

        p_range = range(0, 3)
        d_range = range(0, 3)
        q_range = range(0, 3)
        max_complexity = 4

        best_score = np.inf
        best_order = None
        results_list = []

        for p in p_range:
            for d in d_range:
                for q in q_range:
                    if p + q > max_complexity or p + q == 0:
                        continue

                    try:
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")

                            model = ARIMA(train_data, order=(p, d, q))
                            fitted = model.fit()

                            forecast = fitted.forecast(steps=len(test_data))

                            if np.all(train_data > 0) and np.any(forecast < 0):
                                continue

                            if np.var(forecast) < 1.0:
                                continue

                            rmse_test = np.sqrt(np.mean((test_data - forecast) ** 2))

                            combined_score = fitted.aic * 0.7 + rmse_test * 0.3

                            converged = fitted.mle_retvals.get('converged', True) if hasattr(fitted,
                                                                                             'mle_retvals') else True

                            results_list.append({
                                'order': (p, d, q),
                                'aic': fitted.aic,
                                'rmse_test': rmse_test,
                                'score': combined_score,
                                'converged': converged
                            })

                            if converged and combined_score < best_score:
                                best_score = combined_score
                                best_order = (p, d, q)

                    except:
                        continue

        if best_order is None and results_list:
            best_result = min(results_list, key=lambda x: x['aic'])
            best_order = best_result['order']
            best_score = best_result.get('score', best_result['aic'])

        return {
            'best_order': best_order,
            'best_score': best_score,
            'all_results': results_list
        }


class Forecaster:
    """Прогнозування часових рядів з адаптивною екстраполяцією"""

    def forecast_arima(self, model, steps):
        """Прогноз ARIMA"""
        try:
            forecast = model.forecast(steps=steps)

            if np.any(np.isnan(forecast)) or np.any(np.isinf(forecast)):
                return None

            return forecast
        except:
            return None


class QualityMetrics:
    """Метрики якості моделей"""

    def calculate_rmse(self, actual, predicted):
        """Root Mean Squared Error"""
        return np.sqrt(np.mean((actual - predicted) ** 2))

    def calculate_mae(self, actual, predicted):
        """Mean Absolute Error"""
        return np.mean(np.abs(actual - predicted))

    def calculate_mape(self, actual, predicted):
        """Mean Absolute Percentage Error"""
        return np.mean(np.abs((actual - predicted) / actual)) * 100

    def calculate_r2(self, actual, predicted):
        """R² Score"""
        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        return 1 - (ss_res / ss_tot)


class TimeSeriesVisualizer:
    """Візуалізація результатів"""

    def __init__(self, output_dir):
        self.output_dir = output_dir

    def plot_data_properties(self, data, properties):
        """Графік властивостей даних"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))

        axes[0, 0].plot(data['dates'], data['values'], 'b-', linewidth=1.5)
        axes[0, 0].set_title('Часовий ряд', fontweight='bold', fontsize=12)
        axes[0, 0].set_xlabel('Дата')
        axes[0, 0].set_ylabel('Значення')
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].hist(data['values'], bins=30, color='steelblue',
                        alpha=0.7, edgecolor='black')
        axes[0, 1].axvline(properties['mean'], color='red',
                           linestyle='--', linewidth=2,
                           label=f'μ={properties["mean"]:.2f}')
        axes[0, 1].set_title('Розподіл значень', fontweight='bold', fontsize=12)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        if 'acf' in properties:
            acf = properties['acf']
            lags = range(len(acf))
            axes[1, 0].stem(lags, acf, basefmt=' ')
            axes[1, 0].axhline(y=0, color='black', linewidth=1)
            axes[1, 0].set_title('Автокореляційна функція', fontweight='bold')
            axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].boxplot(data['values'])
        axes[1, 1].set_title('Box Plot', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle('ВЛАСТИВОСТІ ДАНИХ', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/graphs/01_data_properties.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Збережено: graphs/01_data_properties.png")

    def plot_ma_results(self, data, ma_results):
        """Візуалізація Moving Average"""
        fig, axes = plt.subplots(3, 3, figsize=(18, 14))
        axes = axes.flatten()

        plot_idx = 0
        for name, result in ma_results.items():
            if plot_idx < 9:
                axes[plot_idx].plot(data['dates'], data['values'],
                                    'gray', alpha=0.3, label='Оригінал')
                axes[plot_idx].plot(data['dates'], result['smoothed'],
                                    'b-', linewidth=2, label=name)
                axes[plot_idx].set_title(f'{name} (RMSE: {result["rmse"]:.2f})',
                                         fontweight='bold')
                axes[plot_idx].legend()
                axes[plot_idx].grid(True, alpha=0.3)
                plot_idx += 1

        plt.suptitle('MOVING AVERAGE МЕТОДИ', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/graphs/02_ma_methods.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Збережено: graphs/02_ma_methods.png")

    def plot_forecasts(self, data, forecasts, arima_result):
        """Візуалізація прогнозів"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()

        n = len(data['values'])

        for idx, (key, forecast_data) in enumerate(forecasts.items()):
            if idx < 4:
                steps = forecast_data['steps']

                axes[idx].plot(range(n), data['values'],
                               'b-', linewidth=1.5, label='Історичні дані')

                if forecast_data.get('arima_forecast') is not None:
                    forecast_vals = forecast_data['arima_forecast']
                    forecast_range = range(n, n + steps)
                    axes[idx].plot(forecast_range, forecast_vals,
                                   'r--', linewidth=2, label='Прогноз ARIMA')

                axes[idx].axvline(x=n - 1, color='green', linestyle=':',
                                  linewidth=2, alpha=0.7, label='Межа даних')
                axes[idx].set_title(f'Прогноз на {forecast_data["horizon"]} інтервалу',
                                    fontweight='bold')
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)

        plt.suptitle('ЕКСТРАПОЛЯЦІЯ (ПРОГНОЗУВАННЯ)', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/graphs/03_forecasts.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Збережено: graphs/03_forecasts.png")

    def plot_quality_comparison(self, results):
        """Порівняння якості моделей"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        ma_methods = []
        ma_rmses = []

        for name, result in results.get('ma', {}).items():
            if 'rmse' in result:
                ma_methods.append(name)
                ma_rmses.append(result['rmse'])

        if ma_methods:
            ax1.bar(ma_methods, ma_rmses, color='steelblue', alpha=0.7)
            ax1.set_title('Порівняння MA методів', fontweight='bold')
            ax1.set_ylabel('RMSE')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3)

        if results.get('arima'):
            arima_metrics = ['RMSE', 'AIC/100', 'BIC/100']
            arima_values = [
                results['arima']['rmse'],
                results['arima']['aic'] / 100,
                results['arima']['bic'] / 100
            ]
            ax2.bar(arima_metrics, arima_values, color='coral', alpha=0.7)
            ax2.set_title('Метрики ARIMA', fontweight='bold')
            ax2.grid(True, alpha=0.3)

        plt.suptitle('ПОРІВНЯННЯ ЯКОСТІ МОДЕЛЕЙ', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/graphs/04_quality_comparison.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Збережено: graphs/04_quality_comparison.png")

    def plot_optimization_results(self, optimization):
        """Візуалізація результатів оптимізації"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        if optimization.get('ma_window'):
            results = optimization['ma_window']['all_results']
            windows = [r['window'] for r in results]
            rmses = [r['rmse'] for r in results]

            axes[0].plot(windows, rmses, 'b-o', linewidth=2, markersize=6)
            best_w = optimization['ma_window']['best_window']
            best_r = optimization['ma_window']['best_rmse']
            axes[0].plot(best_w, best_r, 'r', markersize=20,
                         label=f'Оптимум: {best_w}')
            axes[0].set_title('Оптимізація розміру вікна MA', fontweight='bold')
            axes[0].set_xlabel('Розмір вікна')
            axes[0].set_ylabel('RMSE')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

        if optimization.get('ema_alpha'):
            results = optimization['ema_alpha']['all_results']
            alphas = [r['alpha'] for r in results]
            rmses = [r['rmse'] for r in results]

            axes[1].plot(alphas, rmses, 'g-o', linewidth=2, markersize=6)
            best_a = optimization['ema_alpha']['best_alpha']
            best_r = optimization['ema_alpha']['best_rmse']
            axes[1].plot(best_a, best_r, 'r', markersize=20,
                         label=f'Оптимум: {best_a:.3f}')
            axes[1].set_title('Оптимізація параметра α EMA', fontweight='bold')
            axes[1].set_xlabel('α')
            axes[1].set_ylabel('RMSE')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

        plt.suptitle('ОПТИМІЗАЦІЯ ПАРАМЕТРІВ', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/graphs/05_optimization.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Збережено: graphs/05_optimization.png")

    def plot_optimization_comparison(self, results):
        """
        Порівняння базових та оптимізованих параметрів
        """
        improvements = results['optimization'].get('improvements', {})

        fig = plt.figure(figsize=(18, 16))
        gs = fig.add_gridspec(4, 2, hspace=0.35, wspace=0.3)

        ax1 = fig.add_subplot(gs[0, 0])
        ma_impr = improvements.get('ma_improvements', [])

        if ma_impr:
            df_ma = pd.DataFrame(ma_impr)
            x_labels = [f"Вікно {int(w)}" for w in df_ma['Базове вікно']]
            x_pos = np.arange(len(x_labels))

            width = 0.35
            ax1.bar(x_pos - width / 2, df_ma['Базовий RMSE'], width,
                    label='Базовий', color='lightcoral', alpha=0.8)
            ax1.bar(x_pos + width / 2, df_ma['Оптимізований RMSE'], width,
                    label='Оптимізований', color='lightgreen', alpha=0.8)

            ax1.set_xlabel('Параметри')
            ax1.set_ylabel('RMSE')
            ax1.set_title('Simple MA: Базові vs Оптимізовані параметри',
                          fontweight='bold', fontsize=12)
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(x_labels, rotation=15)
            ax1.legend()
            ax1.grid(True, alpha=0.3, axis='y')

        ax2 = fig.add_subplot(gs[0, 1])

        if ma_impr:
            improvements_pct = df_ma['Покращення, %'].values
            colors = ['green' if x > 0 else 'red' for x in improvements_pct]

            ax2.barh(x_labels, improvements_pct, color=colors, alpha=0.7)
            ax2.axvline(x=0, color='black', linewidth=1)
            ax2.set_xlabel('Покращення RMSE, %')
            ax2.set_title('Simple MA: Ефективність оптимізації',
                          fontweight='bold', fontsize=12)
            ax2.grid(True, alpha=0.3, axis='x')

            avg_improvement = improvements_pct.mean()
            ax2.axvline(x=avg_improvement, color='blue', linewidth=2,
                        linestyle='--', label=f'Середнє: {avg_improvement:.2f}%')
            ax2.legend()

        ax3 = fig.add_subplot(gs[1, 0])
        wma_impr = improvements.get('wma_improvements', [])

        if wma_impr:
            df_wma = pd.DataFrame(wma_impr)
            x_labels = [f"Вікно {int(w)}" for w in df_wma['Базове вікно']]
            x_pos = np.arange(len(x_labels))

            width = 0.35
            ax3.bar(x_pos - width / 2, df_wma['Базовий RMSE'], width,
                    label='Базовий', color='lightcoral', alpha=0.8)
            ax3.bar(x_pos + width / 2, df_wma['Оптимізований RMSE'], width,
                    label='Оптимізований', color='lightgreen', alpha=0.8)

            ax3.set_xlabel('Параметри')
            ax3.set_ylabel('RMSE')
            ax3.set_title('Weighted MA: Базові vs Оптимізовані параметри',
                          fontweight='bold', fontsize=12)
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(x_labels, rotation=15)
            ax3.legend()
            ax3.grid(True, alpha=0.3, axis='y')

        ax4 = fig.add_subplot(gs[1, 1])

        if wma_impr:
            improvements_pct = df_wma['Покращення, %'].values
            colors = ['green' if x > 0 else 'red' for x in improvements_pct]

            ax4.barh(x_labels, improvements_pct, color=colors, alpha=0.7)
            ax4.axvline(x=0, color='black', linewidth=1)
            ax4.set_xlabel('Покращення RMSE, %')
            ax4.set_title('Weighted MA: Ефективність оптимізації',
                          fontweight='bold', fontsize=12)
            ax4.grid(True, alpha=0.3, axis='x')

            avg_improvement = improvements_pct.mean()
            ax4.axvline(x=avg_improvement, color='blue', linewidth=2,
                        linestyle='--', label=f'Середнє: {avg_improvement:.2f}%')
            ax4.legend()

        ax5 = fig.add_subplot(gs[2, 0])
        ema_impr = improvements.get('ema_improvements', [])

        if ema_impr:
            df_ema = pd.DataFrame(ema_impr)
            x_labels = [f"α={a:.1f}" for a in df_ema['Базовий α']]
            x_pos = np.arange(len(x_labels))

            width = 0.35
            ax5.bar(x_pos - width / 2, df_ema['Базовий RMSE'], width,
                    label='Базовий', color='lightcoral', alpha=0.8)
            ax5.bar(x_pos + width / 2, df_ema['Оптимізований RMSE'], width,
                    label='Оптимізований', color='lightgreen', alpha=0.8)

            ax5.set_xlabel('Параметри')
            ax5.set_ylabel('RMSE')
            ax5.set_title('Exponential MA: Базові vs Оптимізовані параметри',
                          fontweight='bold', fontsize=12)
            ax5.set_xticks(x_pos)
            ax5.set_xticklabels(x_labels, rotation=15)
            ax5.legend()
            ax5.grid(True, alpha=0.3, axis='y')

        ax6 = fig.add_subplot(gs[2, 1])

        if ema_impr:
            improvements_pct = df_ema['Покращення, %'].values
            colors = ['green' if x > 0 else 'red' for x in improvements_pct]

            ax6.barh(x_labels, improvements_pct, color=colors, alpha=0.7)
            ax6.axvline(x=0, color='black', linewidth=1)
            ax6.set_xlabel('Покращення RMSE, %')
            ax6.set_title('Exponential MA: Ефективність оптимізації',
                          fontweight='bold', fontsize=12)
            ax6.grid(True, alpha=0.3, axis='x')

            avg_improvement = improvements_pct.mean()
            ax6.axvline(x=avg_improvement, color='blue', linewidth=2,
                        linestyle='--', label=f'Середнє: {avg_improvement:.2f}%')
            ax6.legend()

        ax7 = fig.add_subplot(gs[3, 0])
        arima_impr = improvements.get('arima_improvements', [])

        if arima_impr:
            arima_data = arima_impr[0]

            metrics = ['AIC', 'RMSE']
            baseline = [arima_data['Базовий AIC'], arima_data['Базовий RMSE']]
            optimized = [arima_data['Оптимізований AIC'], arima_data['Оптимізований RMSE']]

            x_pos = np.arange(len(metrics))
            width = 0.35

            ax7.bar(x_pos - width / 2, baseline, width,
                    label=f"Базовий {arima_data['Базові параметри']}",
                    color='lightcoral', alpha=0.8)
            ax7.bar(x_pos + width / 2, optimized, width,
                    label=f"Оптимізований {arima_data['Оптимальні параметри']}",
                    color='lightgreen', alpha=0.8)

            ax7.set_xlabel('Метрики')
            ax7.set_ylabel('Значення')
            ax7.set_title('ARIMA: Базові vs Оптимізовані параметри',
                          fontweight='bold', fontsize=12)
            ax7.set_xticks(x_pos)
            ax7.set_xticklabels(metrics)
            ax7.legend(fontsize=9)
            ax7.grid(True, alpha=0.3, axis='y')

        ax8 = fig.add_subplot(gs[3, 1])

        if arima_impr:
            metrics = ['AIC', 'RMSE']
            improvements_pct = [
                arima_data['Покращення AIC, %'],
                arima_data['Покращення RMSE, %']
            ]
            colors = ['green' if x > 0 else 'red' for x in improvements_pct]

            ax8.barh(metrics, improvements_pct, color=colors, alpha=0.7)
            ax8.axvline(x=0, color='black', linewidth=1)
            ax8.set_xlabel('Покращення, %')
            ax8.set_title('ARIMA: Ефективність оптимізації',
                          fontweight='bold', fontsize=12)
            ax8.grid(True, alpha=0.3, axis='x')

        fig.suptitle('Порівняння базових та оптимізованих параметрів',
                     fontsize=16, fontweight='bold', y=0.995)

        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/graphs/06_optimization_comparison.png",
                    dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Збережено: graphs/06_optimization_comparison.png")

class Lab5TimeSeriesAnalysis:
    """Головний клас для аналізу"""

    def __init__(self, output_dir='Lab5_Results'):
        self.output_dir = output_dir
        self._create_directories()

        self.data_loader = DataLoader()
        self.ma_processor = MovingAverageProcessor()
        self.trend_analyzer = TrendAnalyzer()
        self.arima_processor = ARIMAProcessor()
        self.optimizer = ModelOptimizer()
        self.forecaster = Forecaster()
        self.metrics = QualityMetrics()
        self.visualizer = TimeSeriesVisualizer(output_dir)

        self.data = None
        self.trend_info = None
        self.results = {}

    def _create_directories(self):
        """Створення директорій"""
        for subdir in ['graphs']:
            os.makedirs(f"{self.output_dir}/{subdir}", exist_ok=True)

    def load_data(self, data_source='real'):
        """Завантаження даних"""
        print(f"\n{'-' * 80}")
        print("ЗАВАНТАЖЕННЯ ДАНИХ")
        print(f"{'-' * 80}")

        if data_source == 'real':
            print("\nРежим: РЕАЛЬНІ ДАНІ")
            self.data = self.data_loader.load_real_data()
        else:
            print("\nРежим: СИНТЕТИЧНІ ДАНІ")
            self.data = self.data_loader.generate_synthetic_data()

        print(f"\nЗавантажено: {len(self.data['values'])} спостережень")
        print(f"Діапазон: [{self.data['values'].min():.2f}, {self.data['values'].max():.2f}]")

        return self.data

    def analyze_data_properties(self):
        """Дослідження властивостей"""
        print(f"\n{'-' * 80}")
        print("ДОСЛІДЖЕННЯ ВЛАСТИВОСТЕЙ ДАНИХ")
        print(f"{'-' * 80}")

        values = self.data['values']

        self.trend_info = self.trend_analyzer.detect_trend_type(values)
        print(f"Детектовано: {self.trend_info['name']} тренд")
        print(f"R² = {self.trend_info['r2']:.4f}")
        print(f"RMSE = {self.trend_info['rmse']:.2f}")

        properties = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'n': len(values),
            'trend_type': self.trend_info['name'],
            'trend_degree': self.trend_info['degree']
        }

        print(f"\nБазові статистики:")
        print(f"Середнє: {properties['mean']:.2f}")
        print(f"СКВ: {properties['std']:.2f}")

        from statsmodels.tsa.stattools import adfuller
        try:
            adf_result = adfuller(values, autolag='AIC')
            properties['is_stationary'] = adf_result[1] < 0.05
            print(f"\nСтаціонарність: {'Так' if properties['is_stationary'] else 'Ні'} (p={adf_result[1]:.4f})")
        except:
            properties['is_stationary'] = False

        from statsmodels.tsa.stattools import acf
        acf_values = acf(values, nlags=min(40, len(values) // 4))
        properties['acf'] = acf_values
        properties['autocorr_lag1'] = acf_values[1] if len(acf_values) > 1 else 0

        print(f"Автокореляція lag-1: {properties['autocorr_lag1']:.3f}")

        self.results['properties'] = properties
        self.visualizer.plot_data_properties(self.data, properties)

        return properties

    def apply_moving_average(self):
        """Moving Average алгоритми"""
        print(f"\n{'-' * 80}")
        print("АЛГОРИТМИ MOVING AVERAGE")
        print(f"{'-' * 80}")

        values = self.data['values']
        ma_results = {}

        print("\nSimple Moving Average")
        for window in [5, 10, 20]:
            if window < len(values):
                smoothed = self.ma_processor.simple_ma(values, window)
                rmse = self.metrics.calculate_rmse(values[window - 1:], smoothed[window - 1:])
                ma_results[f'SMA_{window}'] = {
                    'smoothed': smoothed,
                    'window': window,
                    'rmse': rmse
                }
                print(f"SMA (вікно={window}): RMSE = {rmse:.2f}")

        print("\nWeighted Moving Average")
        for window in [5, 10, 20]:
            if window < len(values):
                smoothed = self.ma_processor.weighted_ma(values, window)
                rmse = self.metrics.calculate_rmse(values[window - 1:], smoothed[window - 1:])
                ma_results[f'WMA_{window}'] = {
                    'smoothed': smoothed,
                    'window': window,
                    'rmse': rmse
                }
                print(f"WMA (вікно={window}): RMSE = {rmse:.2f}")

        print("\nExponential Moving Average")
        for alpha in [0.1, 0.3, 0.5]:
            smoothed = self.ma_processor.exponential_ma(values, alpha)
            rmse = self.metrics.calculate_rmse(values, smoothed)
            ma_results[f'EMA_{alpha}'] = {
                'smoothed': smoothed,
                'alpha': alpha,
                'rmse': rmse
            }
            print(f"EMA (α={alpha}): RMSE = {rmse:.2f}")

        self.results['ma'] = ma_results
        self.visualizer.plot_ma_results(self.data, ma_results)

        return ma_results

    def apply_arima_models(self):
        """ARIMA моделі"""
        print(f"\n{'-' * 80}")
        print("ARIMA МОДЕЛЬ")
        print(f"{'-' * 80}")

        values = self.data['values']

        print("\nПідбір параметрів")
        best_order = self.arima_processor.auto_arima_selection(values,trend_info=self.trend_info)
        print(f"Параметри: ARIMA{best_order}")

        print("\nНавчання моделі")
        arima_model = self.arima_processor.fit_arima(values, best_order)

        if arima_model:
            fitted_values = arima_model.fittedvalues
            rmse = self.metrics.calculate_rmse(values[len(values) - len(fitted_values):], fitted_values)

            print(f"Модель навчена")
            print(f"RMSE: {rmse:.2f}")
            print(f"AIC: {arima_model.aic:.2f}")

            self.results['arima'] = {
                'model': arima_model,
                'order': best_order,
                'fitted': fitted_values,
                'rmse': rmse,
                'aic': arima_model.aic,
                'bic': arima_model.bic
            }
        else:
            self.results['arima'] = None

        return self.results.get('arima')

    def forecast_extrapolation(self):
        """Екстраполяція"""
        print(f"\n{'-' * 80}")
        print("ЕКСТРАПОЛЯЦІЯ")
        print(f"{'-' * 80}")

        n = len(self.data['values'])
        horizons = [0.5, 1.0, 1.5, 2.0]
        forecast_results = {}

        data_values = self.data['values']
        last_value = data_values[-1]
        is_synthetic = self.data.get('source') == 'synthetic'

        all_x = np.arange(n)

        trend_degree = self.trend_info.get('degree', 1) if self.trend_info else 1

        trend_coeffs = np.polyfit(all_x, data_values, trend_degree)

        if trend_degree == 1:
            print(f"   Рівняння: y = {trend_coeffs[0]:.4f}x + {trend_coeffs[1]:.2f}")
        elif trend_degree == 2:
            print(f"   Рівняння: y = {trend_coeffs[0]:.6f}x² + {trend_coeffs[1]:.4f}x + {trend_coeffs[2]:.2f}")
        elif trend_degree == 3:
            print(
                f"   Рівняння: y = {trend_coeffs[0]:.8f}x³ + {trend_coeffs[1]:.6f}x² + {trend_coeffs[2]:.4f}x + {trend_coeffs[3]:.2f}")

        for h in horizons:
            steps = int(n * h)
            print(f"\n{int(h * 2)}. Прогноз на {h} інтервалу ({steps} кроків)")

            forecast = None
            method = ""

            if h <= 0.5 and self.results.get('arima'):
                try:
                    if steps < 1000:
                        forecast = self.forecaster.forecast_arima(
                            self.results['arima']['model'], steps
                        )
                        if forecast is not None:
                            method = f"ARIMA{self.results['arima']['order']}"
                except:
                    pass

            if forecast is None:
                forecast_x = np.arange(n, n + steps)
                forecast = np.polyval(trend_coeffs, forecast_x)

                if is_synthetic and 'components' in self.data and 'seasonal' in self.data['components']:
                    seasonal = self.data['components']['seasonal']
                    period = 365
                    n_periods = (steps // period) + 1
                    seasonal_ext = np.tile(seasonal[-period:], n_periods)[:steps]

                    if h > 1.0:
                        decay = np.exp(-np.arange(steps) / (steps * 0.5))
                        forecast += seasonal_ext * decay * 0.3
                    else:
                        forecast += seasonal_ext * 0.5

                method = f"Поліноміальна екстраполяція (степінь {trend_degree})"

            if forecast is not None:
                forecast = np.nan_to_num(forecast, nan=last_value,
                                         posinf=last_value * 3,
                                         neginf=last_value * 0.5)

                if np.all(data_values > 0):
                    forecast = np.maximum(forecast, 0)

                forecast_results[f'horizon_{h}'] = {
                    'steps': steps,
                    'arima_forecast': forecast,
                    'horizon': h,
                    'method': method
                }

                print(f"   Метод: {method}")
                print(f"   Діапазон: [{forecast.min():.2f}, {forecast.max():.2f}]")
                print(
                    f"   Приріст: {(forecast[-1] - last_value):.2f}")

        self.results['forecasts'] = forecast_results
        self.visualizer.plot_forecasts(self.data, forecast_results, self.results.get('arima'))

        return forecast_results

    def evaluate_quality(self):
        """Оцінка якості"""
        print(f"\n{'-' * 80}")
        print("ОЦІНКА ЯКОСТІ")
        print(f"{'-' * 80}")

        print("\nПорівняння MA методів:")
        ma_comparison = []

        for name, result in self.results.get('ma', {}).items():
            if 'rmse' in result:
                ma_comparison.append({
                    'Method': name,
                    'RMSE': result['rmse']
                })

        if ma_comparison:
            df_ma = pd.DataFrame(ma_comparison).sort_values('RMSE')
            print(df_ma.to_string(index=False))
            print(f"\n Найкращий: {df_ma.iloc[0]['Method']}")

        if self.results.get('arima'):
            print("\nARIMA модель:")
            print(f"RMSE: {self.results['arima']['rmse']:.2f}")
            print(f"AIC: {self.results['arima']['aic']:.2f}")

        quality_summary = {
            'best_ma_method': df_ma.iloc[0]['Method'] if ma_comparison else None,
            'best_ma_rmse': df_ma.iloc[0]['RMSE'] if ma_comparison else None,
            'arima_rmse': self.results.get('arima', {}).get('rmse')
        }

        self.results['quality'] = quality_summary
        self.visualizer.plot_quality_comparison(self.results)

        return quality_summary

    def optimize_parameters(self):
        """Оптимізація параметрів"""
        print(f"\n{'-' * 80}")
        print("ОПТИМІЗАЦІЯ ПАРАМЕТРІВ")
        print(f"{'-' * 80}")

        values = self.data['values']

        print("\nОптимізація вікна Simple MA")

        optimal_window = self.optimizer.optimize_ma_window(values)
        best_window = optimal_window['best_window']
        best_rmse = optimal_window['best_rmse']

        print(f"\nОптимальне вікно: {best_window}")
        print(f"RMSE оптимізованого: {best_rmse:.2f}")

        optimal_ma = self.ma_processor.simple_ma(values, best_window)

        baseline_windows = [5, 10, 20]
        print(f"\nПорівняння з базовими параметрами:")

        improvements_ma = []
        for base_w in baseline_windows:
            if f'SMA_{base_w}' in self.results.get('ma', {}):
                base_rmse = self.results['ma'][f'SMA_{base_w}']['rmse']
                improvement = ((base_rmse - best_rmse) / base_rmse) * 100
                improvements_ma.append({
                    'Базове вікно': base_w,
                    'Базовий RMSE': base_rmse,
                    'Оптимальне вікно': best_window,
                    'Оптимізований RMSE': best_rmse,
                    'Покращення, %': improvement
                })
                print(f"  Вікно {base_w}: RMSE {base_rmse:.2f} → {best_rmse:.2f} ({improvement:+.2f}%)")

        print("\nОптимізація вікна Weighted MA")

        optimal_window_wma = self.optimizer.optimize_wma_window(values)
        best_window_wma = optimal_window_wma['best_window']
        best_rmse_wma = optimal_window_wma['best_rmse']

        print(f"\nОптимальне вікно: {best_window_wma}")
        print(f"RMSE оптимізованого: {best_rmse_wma:.2f}")

        optimal_wma = self.ma_processor.weighted_ma(values, best_window_wma)

        print(f"\nПорівняння з базовими параметрами:")

        improvements_wma = []
        for base_w in baseline_windows:
            if f'WMA_{base_w}' in self.results.get('ma', {}):
                base_rmse = self.results['ma'][f'WMA_{base_w}']['rmse']
                improvement = ((base_rmse - best_rmse_wma) / base_rmse) * 100
                improvements_wma.append({
                    'Базове вікно': base_w,
                    'Базовий RMSE': base_rmse,
                    'Оптимальне вікно': best_window_wma,
                    'Оптимізований RMSE': best_rmse_wma,
                    'Покращення, %': improvement
                })
                print(f"  Вікно {base_w}: RMSE {base_rmse:.2f} → {best_rmse_wma:.2f} ({improvement:+.2f}%)")

        print("\nОптимізація параметра α для Exponential MA")

        optimal_alpha = self.optimizer.optimize_ema_alpha(values)
        best_alpha = optimal_alpha['best_alpha']
        best_alpha_rmse = optimal_alpha['best_rmse']

        print(f"\nОптимальний α: {best_alpha:.3f}")
        print(f"RMSE оптимізованого: {best_alpha_rmse:.2f}")

        optimal_ema = self.ma_processor.exponential_ma(values, best_alpha)

        baseline_alphas = [0.1, 0.3, 0.5]
        print(f"\nПорівняння з базовими параметрами:")

        improvements_ema = []
        for base_a in baseline_alphas:
            if f'EMA_{base_a}' in self.results.get('ma', {}):
                base_rmse = self.results['ma'][f'EMA_{base_a}']['rmse']
                improvement = ((base_rmse - best_alpha_rmse) / base_rmse) * 100
                improvements_ema.append({
                    'Базовий α': base_a,
                    'Базовий RMSE': base_rmse,
                    'Оптимальний α': best_alpha,
                    'Оптимізований RMSE': best_alpha_rmse,
                    'Покращення, %': improvement
                })
                print(f"  α={base_a}: RMSE {base_rmse:.2f} → {best_alpha_rmse:.2f} ({improvement:+.2f}%)")

        print("\nОптимізація ARIMA параметрів")

        optimal_arima = self.optimizer.grid_search_arima(values)

        improvements_arima = []
        if optimal_arima and optimal_arima['best_order'] and self.results.get('arima'):
            opt_order = optimal_arima['best_order']
            base_order = self.results['arima']['order']
            base_aic = self.results['arima']['aic']
            base_rmse = self.results['arima']['rmse']

            print(f"\nБазові параметри ARIMA{base_order}")
            print(f"Оптимальні параметри ARIMA{opt_order}")

            opt_model = self.arima_processor.fit_arima(values, opt_order)

            if opt_model:
                opt_fitted = opt_model.fittedvalues
                opt_aic = opt_model.aic

                opt_rmse = self.metrics.calculate_rmse(
                    values[len(values) - len(opt_fitted):],
                    opt_fitted
                )

                aic_improvement = ((base_aic - opt_aic) / base_aic) * 100
                rmse_improvement = ((base_rmse - opt_rmse) / base_rmse) * 100

                improvements_arima.append({
                    'Базові параметри': base_order,
                    'Базовий AIC': base_aic,
                    'Базовий RMSE': base_rmse,
                    'Оптимальні параметри': opt_order,
                    'Оптимізований AIC': opt_aic,
                    'Оптимізований RMSE': opt_rmse,
                    'Покращення AIC, %': aic_improvement,
                    'Покращення RMSE, %': rmse_improvement
                })

                print(f"\nПорівняння з базовими параметрами:")
                print(f"  AIC: {base_aic:.2f} → {opt_aic:.2f} ({aic_improvement:+.2f}%)")
                print(f"  RMSE: {base_rmse:.2f} → {opt_rmse:.2f} ({rmse_improvement:+.2f}%)")

                if rmse_improvement > 0 and aic_improvement > 0:
                    print(f"Оптимізація успішна: покращення за обома метриками")
                elif rmse_improvement > 0:
                    print(f"Оптимізація покращила RMSE на {rmse_improvement:.2f}%")
                elif aic_improvement > 0:
                    print(f"Оптимізація покращила AIC на {aic_improvement:.2f}%")
                else:
                    print(f"Базова модель оптимальна за обома критеріями")

                self.results['arima_optimized'] = {
                    'model': opt_model,
                    'order': opt_order,
                    'fitted': opt_fitted,
                    'rmse': opt_rmse,
                    'aic': opt_model.aic,
                    'bic': opt_model.bic
                }

        self.results['optimization'] = {
            'ma_window': optimal_window,
            'wma_window': optimal_window_wma,
            'ema_alpha': optimal_alpha,
            'arima_params': optimal_arima,
            'improvements': {
                'ma_improvements': improvements_ma,
                'wma_improvements': improvements_wma,
                'ema_improvements': improvements_ema,
                'arima_improvements': improvements_arima
            },
            'optimized_models': {
                'sma': optimal_ma,
                'wma': optimal_wma,
                'ema': optimal_ema,
                'sma_window': best_window,
                'wma_window': best_window_wma,
                'ema_alpha': best_alpha
            }
        }

        self.visualizer.plot_optimization_results(self.results['optimization'])
        self.visualizer.plot_optimization_comparison(self.results)

        return self.results['optimization']

    def run_full_analysis(self, data_source='real'):
        """Аналіз"""
        try:
            self.load_data(data_source)
            self.analyze_data_properties()
            self.apply_moving_average()
            self.apply_arima_models()
            self.forecast_extrapolation()
            self.evaluate_quality()
            self.optimize_parameters()

            print(f"\n Результати: {self.output_dir}/")

        except Exception as e:
            print(f"\n ПОМИЛКА: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Головна функція"""
    print("\n" + "-" * 80)
    print("ЛАБОРАТОРНА РОБОТА №5")
    print("АЛГОРИТМИ КОВЗНОГО ВІКНА ТА АПРОКСИМАЦІЇ (MA, ARMA, ARIMA)")
    print("-" * 80)
    print("\n" + "-" * 80)
    print("Оберіть джерело даних:")
    print("  1 - Реальні дані (парсинг Minfin)")
    print("  2 - Синтетичні дані")
    print("-" * 80)

    try:
        choice = int(input("\nВаш вибір (1-2): "))
        data_source = 'real' if choice == 1 else 'synthetic'
    except:
        print("Використовуємо реальні дані за замовчуванням")
        data_source = 'real'

    lab5 = Lab5TimeSeriesAnalysis()
    lab5.run_full_analysis(data_source=data_source)


if __name__ == "__main__":
    main()