# FinJev training and checkpoint-selection data by task

Task IDs follow the paper and the numbered JevFinBench release. The GitHub edition includes the training and checkpoint-selection cases that can be redistributed under their documented source terms.

Each task directory contains its source attribution and data terms. `train_e0.jsonl.gz`, `train_e1.jsonl.gz`, and `train_e2.jsonl.gz` are the original draws from the corresponding training epochs, retaining repeated cases across epochs and their original prompts and labels. `selection.jsonl.gz` is the portion of the original checkpoint-selection set for that task. A zero indicates the paper's frozen selector has no cases for the task. A dash indicates that access to the records is governed by the upstream source and the task folder contains the reason they are withheld.

See [original data downloads](#original-data-downloads) for the provider links for all 31 tasks. The data in each task folder is governed by its listed source terms. The training and selection SHA-256 fingerprints and full paper counts are recorded in [MANIFEST.json](MANIFEST.json).

| ID | Task | Epoch 1 | Epoch 2 | Epoch 3 | Selection | Status |
|---|---|---:|---:|---:|---:|---|
| 01 | [Berka](01_berka) | – | – | – | – | Withheld |
| 02 | [Bondora](02_bondora) | – | – | – | – | Withheld |
| 03 | [GMSC](03_gmsc) | – | – | – | – | Withheld |
| 04 | [Prosper](04_prosper) | – | – | – | – | Withheld |
| 05 | [Fannie Mae](05_fannie_mae) | – | – | – | – | Withheld |
| 06 | [HELOC](06_heloc) | – | – | – | – | Withheld |
| 07 | [HMEQ](07_hmeq) | 5,000 | 5,000 | 5,000 | 0 | Included |
| 08 | [Brazil card](08_pakdd2010) | – | – | – | – | Withheld |
| 09 | [LT Vehicle](09_lt_vehicle) | – | – | – | – | Withheld |
| 10 | [SBA](10_sba) | 20,000 | 20,000 | 20,000 | 400 | Included |
| 11 | [Polish bankruptcy](11_polish) | 5,638 | 5,638 | 5,638 | 853 | Included |
| 12 | [US bankruptcy](12_us_bankruptcy) | 2,818 | 2,819 | 2,819 | 400 | Included |
| 13 | [AMLWorld](13_amlworld) | 10,000 | 10,000 | 10,000 | 400 | Included |
| 14 | [UK supplier payments](14_uk_payments) | – | – | – | – | Withheld |
| 15 | [U.S. bank failure](15_fdic_failure) | 11,275 | 11,275 | 11,275 | 400 | Included |
| 16 | [Belgium and Netherlands motor TPL](16_motor_tpl_claim) | – | – | – | – | Withheld |
| 17 | [Feedzai BAF](17_bank_account_opening_fraud_baf) | – | – | – | – | Withheld |
| 18 | [Spanish home insurance](18_spanish_home_insurance) | – | – | – | – | Withheld |
| 19 | [European health insurance](19_european_inpatient_claim_payment) | – | – | – | – | Withheld |
| 20 | [IEEE-CIS](20_ieee_cis_payment_fraud) | – | – | – | – | Withheld |
| 21 | [Vehicle claims fraud](21_vehicle_claim_fraud) | – | – | – | – | Withheld |
| 22 | [Home Credit](22_home_credit_default) | – | – | – | – | Withheld |
| 23 | [Australian](23_australian) | 482 | 482 | 482 | 69 | Included |
| 24 | [German](24_german) | 640 | 640 | 640 | 90 | Included |
| 25 | [LendingClub](25_lendingclub) | – | – | – | – | Withheld |
| 26 | [CCF](26_ccf) | 7,935 | 7,935 | 7,935 | 0 | Included |
| 27 | [CCFraud](27_ccfraud) | – | – | – | – | Withheld |
| 28 | [Taiwan bankruptcy](28_taiwan) | 2,819 | 2,818 | 2,818 | 611 | Included |
| 29 | [Porto Seguro](29_portoseguro) | – | – | – | – | Withheld |
| 30 | [TravelInsurance](30_travelinsurance) | – | – | – | – | Withheld |
| 31 | [Corporate rating](31_corporate_rating) | 1,680 | 1,680 | 1,680 | 0 | Included |

## Original data downloads

These links identify the upstream datasets used for each task. If a task uses multiple sources, download the listed components separately. Provider registration, access approval, or acceptance of data terms may be required. For the Fannie Mae component, use the first-quarter acquisition cohorts from 2000 to 2022 through the official Data Dynamics portal. The GitHub files above record the study's sampled training and checkpoint-selection cases.

| ID | Task | Source downloads |
|---|---|---|
| 01 | [Berka](01_berka) | [PKDD ’99 archive with the eight source tables](https://github.com/jlacko/berka-dataset) |
| 02 | [Bondora](02_bondora) | [May 2024 Bondora loan snapshot](https://www.kaggle.com/datasets/marcobeyer/bondora-loans) |
| 03 | [GMSC](03_gmsc) | [Give Me Some Credit competition data](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) · [OpenML 45577 ARFF](https://openml.org/data/v1/download/22116561/Give-Me-Some-Credit.arff) |
| 04 | [Prosper](04_prosper) | [Prosper loan CSV from Udacity](https://s3.amazonaws.com/udacity-hosted-downloads/ud651/prosperLoanData.csv) |
| 05 | [Fannie Mae](05_fannie_mae) | [Fannie Mae Data Dynamics access](https://capitalmarkets.fanniemae.com/credit-risk-transfer/fannie-mae-single-family-loan-performance-data#data-access) |
| 06 | [HELOC](06_heloc) | [FICO HELOC, OpenML 45553 ARFF](https://openml.org/data/v1/download/22116521/FICO-HELOC-cleaned.arff) |
| 07 | [HMEQ](07_hmeq) | [HMEQ, OpenML 43320 ARFF](https://openml.org/data/v1/download/22102145/HMEQ_Data.arff) |
| 08 | [Brazil card](08_pakdd2010) | [PAKDD 2010 competition](https://pakdd.org/archive/pakdd2010/PAKDDCompetition.html) · [Archived PAKDD 2010 ZIP](https://github.com/JLZml/Credit-Scoring-Data-Sets/blob/master/2.%20PAKDD%202009%20Data%20Mining%20Competition/PAKDD%202010.zip) |
| 09 | [LT Vehicle](09_lt_vehicle) | [L&T vehicle loan dataset](https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction) · [OpenML 46430 ARFF](https://openml.org/data/v1/download/22121040/LT-Vehicle-Loan-Default-Prediction.arff) |
| 10 | [SBA](10_sba) | [SBAnational Kaggle archive](https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied) · [SBA FOIA 7(a) and 504 files](https://data.sba.gov/dataset/7a-504-foia) |
| 11 | [Polish bankruptcy](11_polish) | [UCI archive, use 5thYear](https://archive.ics.uci.edu/dataset/365/polish%2Bcompanies%2Bbankruptcy) · [OpenML 5thYear ARFF](https://openml.org/data/v1/download/22045657/polish-bankruptcy-5year.arff) · [FinBen task split](https://huggingface.co/datasets/TheFinAI/en-polish) |
| 12 | [US bankruptcy](12_us_bankruptcy) | [Authors’ anonymized bankruptcy dataset](https://github.com/sowide/bankruptcy_dataset) · [Kaggle copy used by FinJev](https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset) |
| 13 | [AMLWorld](13_amlworld) | [IBM AMLWorld, HI-Small, HI-Medium, LI-Small and LI-Medium](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) |
| 14 | [UK supplier payments](14_uk_payments) | [UK payment practices reports and bulk download](https://www.gov.uk/check-when-businesses-pay-invoices) |
| 15 | [U.S. bank failure](15_fdic_failure) | [FDIC BankFind financial and institution data](https://api.fdic.gov/banks/docs/) · [FDIC Failed Bank List](https://www.fdic.gov/bank-failures/failed-bank-list) |
| 16 | [Belgium and Netherlands motor TPL](16_motor_tpl_claim) | [Belgium beMTPL97 source file](https://github.com/dutangc/CASdatasets/blob/c86358f9c5439804c5deeabb1f1cee99afe9dec7/data/beMTPL97.rda) · [Netherlands MTPL source file](https://github.com/MHaringa/insurancerating/blob/69247ee79d9c398bf233f6bf61b4516bc0bd9f64/data/MTPL.rda) |
| 17 | [Feedzai BAF](17_bank_account_opening_fraud_baf) | [Feedzai BAF Dataset Suite, use Base.csv](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) |
| 18 | [Spanish home insurance](18_spanish_home_insurance) | [2014 SpanishPersonalIns.csv subset](https://github.com/OpenActTextDev/LDA_Ed2/blob/main/Data/SpanishPersonalIns.csv) · [Full source dataset](https://doi.org/10.17632/vfchtm5y7j.1) |
| 19 | [European health insurance](19_european_inpatient_claim_payment) | [CASdatasets euhealthinsurance.rda](https://github.com/dutangc/CASdatasets/blob/master/data/euhealthinsurance.rda) |
| 20 | [IEEE-CIS](20_ieee_cis_payment_fraud) | [IEEE-CIS competition data, use train_transaction.csv](https://www.kaggle.com/competitions/ieee-fraud-detection/data) |
| 21 | [Vehicle claims fraud](21_vehicle_claim_fraud) | [Vehicle Claim Fraud Detection, use fraud_oracle.csv](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) |
| 22 | [Home Credit](22_home_credit_default) | [Home Credit Credit Risk Model Stability competition data](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/data) |
| 23 | [Australian](23_australian) | [UCI Australian Credit Approval](https://doi.org/10.24432/C59012) · [FinBen task split](https://huggingface.co/datasets/TheFinAI/en-australian) |
| 24 | [German](24_german) | [UCI German Credit Data](https://doi.org/10.24432/C5NC77) · [FinBen task split](https://huggingface.co/datasets/TheFinAI/en-german) |
| 25 | [LendingClub](25_lendingclub) | [LendingClub Kaggle archive](https://www.kaggle.com/datasets/wordsforthewise/lending-club) · [FinBen task split](https://huggingface.co/datasets/TheFinAI/en-lendingclub) |
| 26 | [CCF](26_ccf) | [ULB and Worldline Credit Card Fraud data](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · [FinBen task split](https://huggingface.co/datasets/TheFinAI/en-ccf) |
| 27 | [CCFraud](27_ccfraud) | [Microsoft ccFraud source documentation](https://learn.microsoft.com/th-th/sql/machine-learning/tutorials/deepdive-create-sql-server-data-objects-using-rxsqlserverdata?view=sql-server-linux-ver17) · [FinBen ccFraud task split](https://huggingface.co/datasets/TheFinAI/en-ccfraud) |
| 28 | [Taiwan bankruptcy](28_taiwan) | [UCI Taiwanese Bankruptcy Prediction](https://doi.org/10.24432/C5004D) · [FinBen task split](https://huggingface.co/datasets/TheFinAI/en-taiwan) |
| 29 | [Porto Seguro](29_portoseguro) | [Porto Seguro Safe Driver Prediction competition data](https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/data) · [FinBen task split](https://huggingface.co/datasets/TheFinAI/en-portoseguro) |
| 30 | [TravelInsurance](30_travelinsurance) | [Travel Insurance data](https://www.kaggle.com/datasets/mhdzahier/travel-insurance) · [FinBen task split](https://huggingface.co/datasets/TheFinAI/en-travelinsurance) |
| 31 | [Corporate rating](31_corporate_rating) | [Corporate Credit Rating, OpenML 43323 ARFF](https://openml.org/data/v1/download/22102148/CorporateCreditRating.arff) · [Kaggle source](https://www.kaggle.com/datasets/agewerc/corporate-credit-rating) |
