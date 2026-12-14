# EDA summary

## Dataset overview
| metric                                      | value   |
|:--------------------------------------------|:--------|
| Transactions                                | 590,540 |
| Fraudulent transactions                     | 20,663  |
| Fraud rate                                  | 3.50%   |
| Transactions with identity record           | 144,233 |
| Share with identity record                  | 24.42%  |
| Fraud rate with identity record             | 7.85%   |
| Fraud rate without identity record          | 2.09%   |
| Predictor variables                         | 431     |
| Categorical variables (provider definition) | 49      |
| of which stored as text                     | 31      |
| of which stored as numeric codes            | 18      |
| Numerical variables                         | 382     |
| Variables with any missing value            | 414     |
| Variables with missing rate > 50%           | 214     |
| Variables with missing rate > 80%           | 74      |
| Variables with missing rate > 90%           | 12      |
| Share of missing cells                      | 45.39%  |
| Time span (days)                            | 182.0   |
| Distinct days                               | 182     |

## Chronological split
| Period     | Days    |   Transactions | Share   |   Fraud transactions | Fraud rate   |
|:-----------|:--------|---------------:|:--------|---------------------:|:-------------|
| Train      | 1-101   |        356,216 | 60.3%   |               12,039 | 3.38%        |
| Validation | 102-141 |        118,790 | 20.1%   |                4,682 | 3.94%        |
| Test       | 142-182 |        115,534 | 19.6%   |                3,942 | 3.41%        |

## Weekly fraud rate (train and validation periods)
Range: 2.07% to 5.07% over 20 complete weeks.

## Candidate feature set (training period)
|   missing_threshold |   candidates |   categorical |   numerical |
|--------------------:|-------------:|--------------:|------------:|
|                 0.5 |          177 |            11 |         166 |
|                 0.8 |          329 |            34 |         295 |
|                 0.9 |          390 |            39 |         351 |

Near-constant variables (30): addr2, C3, M1, V1, V14, V27, V28, V41, V65, V68, V88, V89, V107, V108, V110, V111, V112, V113, V114, V117, V118, V119, V120, V121, V122, V240, V241, V305, id_04, id_27

Categorical variables stored as numeric codes (18): card1, card2, card3, card5, addr1, addr2, id_13, id_14, id_17, id_18, id_19, id_20, id_21, id_22, id_24, id_25, id_26, id_32
