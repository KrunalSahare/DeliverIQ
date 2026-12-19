# Local competition data

Competition data is intentionally not included in this repository. Do not commit or redistribute organizer-provided files unless their license and competition rules explicitly permit it.

## Required local files

Place the authorized files here with these exact names:

- `Data/raw/deliveriq_train.csv` — labeled training rows (`delivery_min`, `low_rating`, and checkout features).
- `Data/raw/deliveriq_test.csv` — test rows with checkout features and identifiers.
- `Data/raw/deliveriq_sample_submission.csv` — organizer submission template.

`src/data_loader.py` validates the expected schemas, row identifiers, and submission alignment. The README and source code can be used without adding these data files to Git.

## Authorized acquisition

Obtain the dataset directly from the competition organizer or another source whose terms explicitly authorize your use. Keep the files local under `Data/raw/`. Do not upload them to this repository, GitHub releases, notebooks, screenshots, or another public location without permission.
