# Predicting Electric Vehicle Charging Station Utilization
This project aims to use a regression model to forecast real-time charging station usage based on time, weather, cost, and location. We will identify primary demand drivers, evaluate model performance, and deliver actionable recommendations.

To set up project:
requires brew installed- if on mac

git clone <url>
brew install python@3.12
pip install uv
-> navigate to project directory
uv sync

To generate notebook from .md file
uv run jupytext --to ipynb *.md

To save jupyter notebook;
uv run jupytext --sync EDA.md

