# Life Expectancy Capstone — EDA + Supervised Learning + Deep Learning + Flask API + Docker + Kubernetes

This repository is a complete **Machine Learning capstone** using the **Life Expectancy (WHO)** dataset from **Kaggle**.

---

## Dataset (Kaggle)

Dataset source:
https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who

⚠️ **The dataset is NOT committed to this repository.**
You must download it locally using Kaggle credentials.

### Kaggle setup

1. Create a Kaggle account.
2. Go to **Account → API → Create New API Token**.
3. Place `kaggle.json` in:

- Linux / macOS: `~/.kaggle/kaggle.json`
- Windows: `C:\Users\<USER>\.kaggle\kaggle.json`

4. Install Kaggle API:

```bash
pip install kaggle
```

### Download dataset

```bash
python data/download_from_kaggle.py
```

This will download `Life Expectancy Data.csv` into the `data/` folder.

---

## Project structure

```
.
├─ data/
│  ├─ download_from_kaggle.py
│  └─ Life Expectancy Data.csv
├─ notebooks/
│  └─ 01_capstone_life_expectancy.ipynb
├─ models/
├─ src/
│  ├─ train.py
│  └─ infer.py
├─ k8s/
│  ├─ deployment.yaml
│  └─ service.yaml
├─ app.py
├─ requirements.txt
├─ Dockerfile
└─ README.md
```

---

## Training

### Option A — Notebook

```python
DATA_PATH = "data/Life Expectancy Data.csv"
```

Run all cells in:
`notebooks/01_capstone_life_expectancy.ipynb`

### Option B — Script

```bash
python src/train.py --data "data/Life Expectancy Data.csv" --target "Life expectancy" --out models
```

---

## API, Docker and Kubernetes

Follow the same steps described in the README sections for:
- Flask API
- Docker build & run
- Kubernetes deployment

---

## License

For Capstone 2 
