# Car Price Prediction

## Opis projekta

Ovaj projekat rešava regresioni problem predviđanja cene polovnog automobila u dolarima. Ciljna promenljiva je `priceUSD`.

Korišćen je dataset `data/cars.csv` sa karakteristikama automobila: marka, model, godina, stanje, kilometraža, gorivo, zapremina motora, boja, menjač, pogon i segment.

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

Sve putanje u Python skriptama su definisane relativno u odnosu na glavni direktorijum projekta pomoću `Path(__file__).resolve()`, tako da projekat može da se pokrene i na drugom računaru iz glavnog direktorijuma.

## Instalacija

Iz glavnog direktorijuma projekta pokrenuti:

```bash
pip install -r requirements.txt
```

## Pokretanje projekta

Iz glavnog direktorijuma `car-price-prediction` pokrenuti sledećim redom:

```bash
python src/data_cleaning.py
python src/feature_engineering.py
python src/model_comparison.py
python src/model_training.py
python src/model_evaluation.py
```

Za pokretanje Jupyter sveske:

```bash
jupyter notebook notebooks/01_eda_and_workflow.ipynb
```

Jupyter sveska sadrži sačuvane rezultate izvršavanja EDA analize i rezultata modela.

## EDA analiza

U početnoj analizi provereni su:
- dimenzije skupa podataka;
- tipovi podataka;
- nedostajuće vrednosti;
- duplikati;
- opisne statistike numeričkih kolona;
- ekstremno male i velike cene;
- distribucija cena;
- kategorijske kolone, broj različitih vrednosti i najčešće kategorije.

Kategorijske kolone su `make`, `model`, `condition`, `fuel_type`, `color`, `transmission`, `drive_unit` i `segment`.

## Čišćenje podataka

U `src/data_cleaning.py` obrađuju se nazivi kolona, duplikati, nevalidni redovi i tekstualne vrednosti.

Konkretno:
- uklanjaju se duplikati;
- cena manja od 100 USD smatra se nevalidnom;
- godina van intervala 1950–2026 smatra se nevalidnom;
- kilometraža veća od 2.000.000 km smatra se nevalidnom;
- zapremina motora veća od 10.000 cm³ tretira se kao nedostajuća vrednost;
- tekstualne vrednosti se standardizuju uklanjanjem razmaka i pretvaranjem u mala slova.

Od početnih 56.244 redova nakon čišćenja ostalo je 55.918 redova.

## Inženjering karakteristika

U `src/feature_engineering.py` dodate su:
- `car_age` – starost automobila;
- `mileage_per_year` – prosečna kilometraža po godini;
- `engine_volume_liters` – zapremina motora u litrima;
- `is_newer_car` – indikator novijeg automobila;
- `is_high_mileage` – indikator velike kilometraže;
- `brand_model` – kombinacija marke i modela.

## Pretprocesiranje

U `src/data_preprocessing.py` definišu se numeričke i kategorijske karakteristike i train/test podela.

Numeričke karakteristike koriste median imputaciju. Za Ridge, Decision Tree i Random Forest koristi se `StandardScaler` i `OneHotEncoder`. Za HistGradientBoosting koristi se `OrdinalEncoder`, uz obradu nepoznatih kategorija.

Svi modeli koriste isti train/test split:
- `test_size = 0.20`
- `random_state = 42`

## Modeli

Testirana su četiri regresiona modela:
- Ridge Regression;
- Decision Tree Regressor;
- Random Forest Regressor;
- HistGradientBoosting Regressor.

## Evaluacija modela

Korišćene su metrike MAE, MSE, RMSE i R².

Rezultati na test skupu:

| Model | MAE ($) | MSE | RMSE ($) | R² |
|---|---:|---:|---:|---:|
| HistGradientBoosting | 1,135.95 | 5,645,271.16 | 2,375.98 | 0.9144 |
| Random Forest | 1,173.35 | 7,237,330.00 | 2,690.23 | 0.8902 |
| Decision Tree | 1,325.56 | 9,872,274.00 | 3,142.02 | 0.8502 |
| Ridge Regression | 2,157.96 | 18,244,380.00 | 4,271.34 | 0.7232 |

MAE je posebno lako protumačiti: kod finalnog modela prosečna apsolutna greška je oko 1.136 USD.

## Izbor finalnog modela

Kao finalni model izabran je `HistGradientBoostingRegressor`.

Razlog izbora je što je na istom test skupu ostvario:
- najniži MAE: **1,135.95 USD**;
- najniži RMSE: **2,375.98 USD**;
- najviši R²: **0.9144**.

To znači da model u proseku greši oko 1.136 USD i objašnjava približno 91.44% varijacije cena u test skupu. Zbog najbolje kombinacije svih glavnih regresionih metrika izabran je kao finalno rešenje.

Finalni model je sačuvan u:

```text
models/car_price_model.joblib
```

## Primer predikcija

U fajlu `data/evaluation_examples.csv` sačuvani su primeri stvarne cene, predviđene cene i apsolutne greške. Na primer, za jedan od test primera stvarna cena je 7.100 USD, predviđena 7.117,84 USD, a apsolutna greška 17,84 USD.

## Fajlovi sa rezultatima

- `data/cleaned_cars.csv` – očišćeni podaci;
- `data/features_cars.csv` – podaci nakon feature engineering-a;
- `data/model_comparison.csv` – rezultati poređenja modela;
- `data/evaluation_examples.csv` – primeri predikcija;
- `models/car_price_model.joblib` – sačuvan finalni model;
- `notebooks/01_eda_and_workflow.ipynb` – EDA i workflow sa sačuvanim rezultatima izvršavanja.
