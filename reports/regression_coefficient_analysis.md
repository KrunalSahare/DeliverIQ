# Regression coefficient analysis

Coefficients were extracted from models fitted on the full labelled training set for descriptive interpretation. They are not out-of-sample performance estimates and do not establish causality.

Numerical inputs are median-imputed and standardized. Polynomial models expand standardized numerical terms (including squared and interaction terms), then standardize the expanded terms. One-hot categorical indicators remain 0/1. Consequently, numerical-term coefficients describe a one-standard-deviation change in the corresponding transformed term; categorical coefficients compare an indicator change conditional on the other model inputs. Polynomial terms are correlated, so individual coefficients should be interpreted cautiously.

The log-target experiments are evaluated in original delivery minutes after applying `expm1`; coefficient extraction here focuses on raw-minute models so units are easier to explain. Coefficients are conditional associations, not causal effects.


## Linear Regression

| Feature | Coefficient | Direction |
|---|---:|---|
| `num__distance_km` | 19.72556 | positive |
| `cat__traffic_Jam` | 13.17554 | positive |
| `cat__vehicle_bicycle` | 12.55810 | positive |
| `cat__traffic_Low` | -8.74116 | negative |
| `cat__weather_Storm` | 6.43343 | positive |
| `num__restaurant_prep_min` | 5.96180 | positive |
| `cat__traffic_weather_Jam_Storm` | 5.92538 | positive |
| `cat__vehicle_motorbike` | -5.88670 | negative |

## Polynomial Regression

| Feature | Coefficient | Direction |
|---|---:|---|
| `num_poly__distance_km` | 19.19728 | positive |
| `cat__traffic_Jam` | 12.96193 | positive |
| `cat__vehicle_bicycle` | 12.59913 | positive |
| `cat__traffic_Low` | -8.70839 | negative |
| `cat__weather_Storm` | 6.36841 | positive |
| `cat__traffic_weather_Jam_Storm` | 6.02764 | positive |
| `num_poly__restaurant_prep_min` | 6.02552 | positive |
| `cat__vehicle_motorbike` | -5.88204 | negative |

## Polynomial Ridge

| Feature | Coefficient | Direction |
|---|---:|---|
| `num_poly__distance_km` | 18.70574 | positive |
| `cat__traffic_Jam` | 12.28007 | positive |
| `cat__vehicle_bicycle` | 12.09568 | positive |
| `cat__traffic_Low` | -8.42179 | negative |
| `num_poly__restaurant_prep_min` | 6.01174 | positive |
| `cat__weather_Storm` | 5.91703 | positive |
| `cat__vehicle_motorbike` | -5.71833 | negative |
| `cat__traffic_Medium` | -4.63122 | negative |

## Ridge

| Feature | Coefficient | Direction |
|---|---:|---|
| `num__distance_km` | 19.36460 | positive |
| `cat__traffic_Jam` | 12.41336 | positive |
| `cat__vehicle_bicycle` | 12.07371 | positive |
| `cat__traffic_Low` | -8.43496 | negative |
| `cat__weather_Storm` | 6.00381 | positive |
| `num__restaurant_prep_min` | 5.94975 | positive |
| `cat__vehicle_motorbike` | -5.72384 | negative |
| `cat__traffic_Medium` | -4.68176 | negative |
