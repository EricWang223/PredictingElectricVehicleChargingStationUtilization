# Predicting Electric Vehicle Charging Station Utilization
This project aims to use a regression model to forecast real-time charging station usage based on time, weather, cost, and location. We will identify primary demand drivers, evaluate model performance, and deliver actionable recommendations.

## Setup

> Requires [Homebrew](https://brew.sh) if on macOS.

```bash
git clone <url>
brew install python@3.12
pip install uv
cd <project-directory>
uv sync
```

## Working with Notebooks

Convert a paired `.md` file to a Jupyter notebook:

```bash
uv run jupytext --to ipynb *.md
```

Sync changes from a Jupyter notebook back to its paired `.md` file:

```bash
uv run jupytext --sync EDA.md
```
