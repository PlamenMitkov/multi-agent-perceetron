import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET_COLUMN = "Price_EUR"


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "regressor",
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    max_iter=4000,
                    early_stopping=True,
                    random_state=42,
                ),
            ),
        ]
    )


def validate_columns(train_data: pd.DataFrame, test_data: pd.DataFrame) -> list[str]:
    if TARGET_COLUMN not in train_data.columns:
        raise ValueError(f"Липсва задължителна колона в train файла: {TARGET_COLUMN}")

    feature_columns = [c for c in train_data.columns if c != TARGET_COLUMN]
    missing_in_test = [c for c in feature_columns if c not in test_data.columns]
    if missing_in_test:
        raise ValueError(f"Липсващи feature колони в test файла: {missing_in_test}")

    return feature_columns


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Регресионен модел за прогнозиране на цена на жилище"
    )
    parser.add_argument(
        "--train",
        default="housing_dataset_ml_training.csv",
        help="Път до тренировъчния CSV файл",
    )
    parser.add_argument(
        "--test",
        default="housing_test_dataset.csv",
        help="Път до тестовия CSV файл",
    )
    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Файл за запис на прогнозите",
    )
    args = parser.parse_args()

    train_data = pd.read_csv(args.train)
    test_data = pd.read_csv(args.test)

    feature_columns = validate_columns(train_data, test_data)
    X_train = train_data[feature_columns]
    y_train = train_data[TARGET_COLUMN]
    X_test = test_data[feature_columns]

    model = build_model()

    print("Започва трениране на модела...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    if TARGET_COLUMN in test_data.columns:
        y_test = test_data[TARGET_COLUMN]
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        print("-" * 30)
        print(f"Средна абсолютна грешка (MAE): {mae:.2f} EUR")
        print(f"Коефициент на детерминация (R2): {r2:.4f}")

        comparison = pd.DataFrame(
            {
                "Реални цени": y_test.head(5).values,
                "Прогнозирани": predictions[:5],
            }
        )
        print("\nСравнение на първите 5 резултата:")
        print(comparison)
    else:
        print("Тестовият файл няма колона Price_EUR, правя само прогнози.")

    output_path = Path(args.output)
    output = test_data.copy()
    output["Predicted_Price_EUR"] = predictions
    output.to_csv(output_path, index=False)
    print(f"\nПрогнозите са записани в: {output_path}")


if __name__ == "__main__":
    main()
