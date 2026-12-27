# Car Price Prediction

## Opis projekta

Ovaj projekat rešava regresioni problem predviđanja cene polovnog automobila u dolarima. Ciljna promenljiva je `priceUSD`.

Korišćen je dataset `cars.csv` sa karakteristikama automobila: marka, model, godina, stanje, kilometraža, gorivo, zapremina motora, boja, menjač, pogon i segment.

## Workflow

EDA → čišćenje podataka → inženjering karakteristika → pretprocesiranje → treniranje više modela → evaluacija → izbor finalnog modela.

## Struktura projekta

```text
car-price-prediction/
├── data/
│   ├── cars.csv
│   ├── cleaned_cars.csv
│   ├── features_cars.csv
│   ├── model_comparison.csv
│   └── evaluation_examples.csv
├── notebooks/
│   └── 01_eda_and_workflow.ipynb
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── model_comparison.py
├── models/
│   └── car_price_model.joblib
├── README.md
└── requirements.txt
```

## Instalacija

```bash
pip install -r requirements.txt
```

## Pokretanje

Iz glavnog direktorijuma projekta pokrenuti:

```bash
python src/data_cleaning.py
python src/feature_engineering.py
python src/model_comparison.py
python src/model_training.py
python src/model_evaluation.py
```

## Čišćenje podataka

Uklonjeni su duplikati i očigledno nevalidni ekstremi:
- cena manja od 100 USD;
- godina van intervala 1950–2026;
- kilometraža veća od 2.000.000 km;
- zapremina motora veća od 10.000 cm³ tretirana je kao nedostajuća vrednost.

Nedostajuće vrednosti se dalje rešavaju u preprocessing pipeline-u.

## Inženjering karakteristika

Dodate su:
- `car_age` – starost automobila;
- `mileage_per_year` – prosečna kilometraža po godini;
- `engine_volume_liters` – zapremina motora u litrima;
- `is_newer_car` – indikator novijeg automobila;
- `is_high_mileage` – indikator velike kilometraže;
- `brand_model` – kombinacija marke i modela.

## Pretprocesiranje

Numeričke karakteristike koriste median imputaciju. Za modele koji rade sa one-hot kodiranjem koriste se `StandardScaler` i `OneHotEncoder`. Za finalni HistGradientBoosting model kategorijske vrednosti se kodiraju pomoću `OrdinalEncoder`.

## Modeli

Upoređeni su:
- Ridge Regression;
- Decision Tree Regressor;
- Random Forest Regressor;
- HistGradientBoosting Regressor.

Svi modeli koriste isti train/test split (`test_size=0.20`, `random_state=42`).

## Evaluacija

Korišćene metrike:
- MAE;
- MSE;
- RMSE;
- R².

MAE je posebno važan jer predstavlja prosečnu apsolutnu grešku u dolarima.

## Finalni model

Finalni model je `HistGradientBoostingRegressor`, izabran na osnovu rezultata poređenja modela. Model je sačuvan kao:

`models/car_price_model.joblib`

## Napomena

Rezultati mogu malo da se razlikuju u zavisnosti od verzije biblioteka i okruženja, ali workflow i način evaluacije ostaju isti.
