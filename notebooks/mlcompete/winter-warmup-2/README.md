# ONIA Winter-Warmup 2

[Editorial în română](https://platform.olimpiada-ai.ro/ro/competitions/38?tab=editorial) | [English editorial](https://platform.olimpiada-ai.ro/en/competitions/38?tab=editorial)

| ML Compete | Google Colab (RO) | Google Colab (EN) |
| --- | --- | --- |
| [424](https://platform.olimpiada-ai.ro/ro/problems/424) | [Aia roșie, cu brad](https://colab.research.google.com/github/olimpiada-ai-ro/ro-oai-assets/blob/main/notebooks/mlcompete/winter-warmup-2/mittens-ro.ipynb) | [The Red One with the Tree](https://colab.research.google.com/github/olimpiada-ai-ro/ro-oai-assets/blob/main/notebooks/mlcompete/winter-warmup-2/mittens-en.ipynb) |
| [426](https://platform.olimpiada-ai.ro/ro/problems/426) | [Mai sunați o dată!](https://colab.research.google.com/github/olimpiada-ai-ro/ro-oai-assets/blob/main/notebooks/mlcompete/winter-warmup-2/doorbells-ro.ipynb) | [Ring Again, Please!](https://colab.research.google.com/github/olimpiada-ai-ro/ro-oai-assets/blob/main/notebooks/mlcompete/winter-warmup-2/doorbells-en.ipynb) |

Caietele descarcă datele publice și scriu `submission.csv` în sesiunea curentă. Pe CPU, caietul cu mănuși rulează o epocă de probă, iar cel cu sonerii folosește regresia logistică. Pentru antrenarea completă a rețelelor, alege un GPU înainte de prima celulă. Niciun caiet nu trimite fișiere la evaluare.

The notebooks fetch the public data and write `submission.csv` in the current session. On a CPU the mitten notebook runs one trial epoch and the doorbell notebook uses logistic regression. For full neural network training, select a GPU before running the first cell. Neither notebook submits predictions.

## Rulare locală / Running locally

Extrage arhivele în dosare separate. Fiecare dosar trebuie să conțină direct `train.csv` și `test.csv`.

Unzip each problem's archive into a separate directory. Each directory should contain `train.csv` and `test.csv` at its top level.

```sh
python -m pip install numpy pandas scipy scikit-learn opencv-python-headless torch
python mittens.py data-424 mittens.csv
python intervals.py data-426 bells-cpu.csv
python doorbells.py data-426 bells-cnn.csv
```

Pentru o probă rapidă, adaugă `--epochs 1` la comanda pentru `mittens.py` sau `doorbells.py`. Punctajele din editorial sunt din rulări complete.

For a quick check, add `--epochs 1` to the command for `mittens.py` or `doorbells.py`. The editorial reports results from full runs.
