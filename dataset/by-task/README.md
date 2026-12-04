# FinJev training and checkpoint-selection data by task

Task IDs follow the paper and the numbered JevFinBench release. The GitHub edition includes the training and checkpoint-selection cases that can be redistributed under their documented source terms.

Each task directory contains its source attribution and data terms. `train_e0.jsonl.gz`, `train_e1.jsonl.gz`, and `train_e2.jsonl.gz` are the original draws from the corresponding training epochs, retaining repeated cases across epochs and their original prompts and labels. `selection.jsonl.gz` is the portion of the original checkpoint-selection set for that task. A zero indicates the paper's frozen selector has no cases for the task. A dash indicates that access to the records is governed by the upstream source and the task folder contains the reason they are withheld.

The data in each task folder is governed by its listed source terms. The training and selection SHA-256 fingerprints and full paper counts are recorded in [MANIFEST.json](MANIFEST.json).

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
