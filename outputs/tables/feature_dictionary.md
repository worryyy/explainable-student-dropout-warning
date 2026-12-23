# Feature Dictionary: All 36 Raw Features

Full dataset: N = 4,424. Stage groups are mutually exclusive and exhaustive: ENTRY_STRICT = 18, FIN_MACRO = 6, SEM1 = 6, SEM2 = 6. Encoding groups are also mutually exclusive and exhaustive: NOMINAL = 9, BINARY = 8, NUMERIC = 19.

| Index | Raw Feature | Stage Group | Unique Values | Encoding Method |
| --- | --- | --- | --- | --- |
| 1 | Marital status | ENTRY_STRICT | 6 | Most-frequent imputation + one-hot encoding (ignore unknown) |
| 2 | Application mode | ENTRY_STRICT | 18 | Most-frequent imputation + one-hot encoding (ignore unknown) |
| 3 | Application order | ENTRY_STRICT | 8 | Median imputation + StandardScaler |
| 4 | Course | ENTRY_STRICT | 17 | Most-frequent imputation + one-hot encoding (ignore unknown) |
| 5 | Daytime/evening attendance | ENTRY_STRICT | 2 | Most-frequent imputation + native numeric 0/1 passthrough |
| 6 | Previous qualification | ENTRY_STRICT | 17 | Most-frequent imputation + one-hot encoding (ignore unknown) |
| 7 | Previous qualification (grade) | ENTRY_STRICT | 101 | Median imputation + StandardScaler |
| 8 | Nacionality | ENTRY_STRICT | 21 | Most-frequent imputation + one-hot encoding (ignore unknown) |
| 9 | Mother's qualification | ENTRY_STRICT | 29 | Most-frequent imputation + one-hot encoding (ignore unknown) |
| 10 | Father's qualification | ENTRY_STRICT | 34 | Most-frequent imputation + one-hot encoding (ignore unknown) |
| 11 | Mother's occupation | ENTRY_STRICT | 32 | Most-frequent imputation + one-hot encoding (ignore unknown) |
| 12 | Father's occupation | ENTRY_STRICT | 46 | Most-frequent imputation + one-hot encoding (ignore unknown) |
| 13 | Admission grade | ENTRY_STRICT | 620 | Median imputation + StandardScaler |
| 14 | Displaced | ENTRY_STRICT | 2 | Most-frequent imputation + native numeric 0/1 passthrough |
| 15 | Educational special needs | ENTRY_STRICT | 2 | Most-frequent imputation + native numeric 0/1 passthrough |
| 16 | Debtor | FIN_MACRO | 2 | Most-frequent imputation + native numeric 0/1 passthrough |
| 17 | Tuition fees up to date | FIN_MACRO | 2 | Most-frequent imputation + native numeric 0/1 passthrough |
| 18 | Gender | ENTRY_STRICT | 2 | Most-frequent imputation + native numeric 0/1 passthrough |
| 19 | Scholarship holder | FIN_MACRO | 2 | Most-frequent imputation + native numeric 0/1 passthrough |
| 20 | Age at enrollment | ENTRY_STRICT | 46 | Median imputation + StandardScaler |
| 21 | International | ENTRY_STRICT | 2 | Most-frequent imputation + native numeric 0/1 passthrough |
| 22 | Curricular units 1st sem (credited) | SEM1 | 21 | Median imputation + StandardScaler |
| 23 | Curricular units 1st sem (enrolled) | SEM1 | 23 | Median imputation + StandardScaler |
| 24 | Curricular units 1st sem (evaluations) | SEM1 | 35 | Median imputation + StandardScaler |
| 25 | Curricular units 1st sem (approved) | SEM1 | 23 | Median imputation + StandardScaler |
| 26 | Curricular units 1st sem (grade) | SEM1 | 805 | Median imputation + StandardScaler |
| 27 | Curricular units 1st sem (without evaluations) | SEM1 | 11 | Median imputation + StandardScaler |
| 28 | Curricular units 2nd sem (credited) | SEM2 | 19 | Median imputation + StandardScaler |
| 29 | Curricular units 2nd sem (enrolled) | SEM2 | 22 | Median imputation + StandardScaler |
| 30 | Curricular units 2nd sem (evaluations) | SEM2 | 30 | Median imputation + StandardScaler |
| 31 | Curricular units 2nd sem (approved) | SEM2 | 20 | Median imputation + StandardScaler |
| 32 | Curricular units 2nd sem (grade) | SEM2 | 786 | Median imputation + StandardScaler |
| 33 | Curricular units 2nd sem (without evaluations) | SEM2 | 10 | Median imputation + StandardScaler |
| 34 | Unemployment rate | FIN_MACRO | 10 | Median imputation + StandardScaler |
| 35 | Inflation rate | FIN_MACRO | 9 | Median imputation + StandardScaler |
| 36 | GDP | FIN_MACRO | 10 | Median imputation + StandardScaler |

Unique values are counted on the full raw dataset before splitting. Imputers remain inside each Pipeline as an inference fallback, although the observed dataset has zero missing values.
