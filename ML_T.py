import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import PowerTransformer
import joblib


def preprocess_taxi_data(filename='taxi_fare_wrangled.csv'):
    df = pd.read_csv(filename)
    df.dropna(inplace=True)

    df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'])
    df['tpep_dropoff_datetime'] = pd.to_datetime(df['tpep_dropoff_datetime'])

    # Encode categorical
    df['store_and_fwd_flag'] = df['store_and_fwd_flag'].map({'N': 0, 'Y': 1})

    # Droped unused columns
    drop_cols = [
        'tpep_pickup_datetime', 'tpep_dropoff_datetime',
        'pickup_day', 'pickup_day_type',
        'tpep_pickup_datetime - am/pm', 'tpep_dropoff_datetime - am/pm',
        'fare_amount', 'extra', 'mta_tax', 'tip_amount',
        'tolls_amount', 'improvement_surcharge'
    ]
    df.drop(columns=drop_cols, inplace=True)

    # Removed outliers from total_amount
    Q1 = df['total_amount'].quantile(0.25)
    Q3 = df['total_amount'].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df['total_amount'] >= Q1 - 1.5 * IQR) & (df['total_amount'] <= Q3 + 1.5 * IQR)]

    df = df[df['total_amount'] > 0]

    X = df.drop('total_amount', axis=1)
    y = df['total_amount']

    pt = PowerTransformer(method='yeo-johnson')
    X_transformed = pd.DataFrame(pt.fit_transform(X), columns=X.columns)

    y_log = np.log1p(y)

    return train_test_split(X_transformed, y_log, test_size=0.2, random_state=42)


def train_models(X_train, y_train):
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(),
        'Lasso Regression': Lasso(),
        'Random Forest': RandomForestRegressor(),
        'Gradient Boosting': GradientBoostingRegressor()
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
    return models


def evaluate_models(models, X_test, y_test_log):
    results = []
    for name, model in models.items():
        y_pred_log = model.predict(X_test)
        y_pred = np.expm1(y_pred_log)
        y_true = np.expm1(y_test_log)

        results.append({
            'Model': name,
            'R²': r2_score(y_true, y_pred),
            'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred)
        })
    return pd.DataFrame(results)


def tune_random_forest(X_train, y_train):
    param_distributions = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    random_search = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_distributions=param_distributions,
        n_iter=10,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        random_state=42
    )
    random_search.fit(X_train, y_train)
    print("Best RF params:", random_search.best_params_)
    return random_search.best_estimator_


def save_model(model, filename):
    joblib.dump(model, filename)


def predict_fare(input_dict, model_path='best_fare_model.pkl'):
    model = joblib.load(model_path)
    input_df = pd.DataFrame([input_dict])

    pt = PowerTransformer(method='yeo-johnson')
    input_transformed = pd.DataFrame(pt.fit_transform(input_df), columns=input_df.columns)

    y_pred_log = model.predict(input_transformed)[0]
    y_pred = np.expm1(y_pred_log)
    return round(y_pred, 2)


def main():
    X_train, X_test, y_train, y_test = preprocess_taxi_data('taxi_fare_wrangled.csv')

    models = train_models(X_train, y_train)
    results_df = evaluate_models(models, X_test, y_test)
    print("Evaluation metrics:\n", results_df)

    save_model(results_df, 'evaluated_models_1.pkl')

    best_model = tune_random_forest(X_train, y_train)
    save_model(best_model, 'best_fare_model_1.pkl')

if __name__ == "__main__":
    main()
