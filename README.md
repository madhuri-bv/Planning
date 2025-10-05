# Career, Upskilling & Retirement Planner 🎯

**Career, Upskilling & Retirement Planner** is a PySpark & Python-based interactive application that helps students, professionals, and individuals plan their careers, upskill, and prepare for retirement. It includes **ML-based career recommendations** and **financial planning tools**.

---

## Table of Contents
- [Project Highlights](#project-highlights)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Project Structure](#project-structure)
- [Metrics & Insights](#metrics--insights)
- [Future Enhancements](#future-enhancements)

---

## Project Highlights
- Personalized **career recommendations** based on interests and ML clustering of skills.
- **Upskilling plans** for professionals with suggested skills and resources.
- **Retirement planning**: calculates estimated corpus, growth over time, and top investment options.
- ML-based module recommends careers from user-provided skills.
- Saves outputs in **Parquet format** for easy dashboarding and analytics.

---

## Installation

**Installation**

Clone the repository and navigate into it: git clone git clone https://github.com/madhuri-bv/Planning.git
cd Planning

Create and activate a virtual environment: python3 -m venv venv source venv/bin/activate (macOS/Linux) OR .\venv\Scripts\activate (Windows)

Install the dependencies: pip install -r requirements.txt

## Data Preparation

The application relies on CSV datasets located in data/:

professions_skills.csv – Contains professions, recommended skills, and learning resources.

interests_career.csv – Contains interests, suggested skills, and recommended careers.

retirement_plan.csv – Optional historical data for retirement planning.

investments.csv – Investment types, expected returns, risk level, and liquidity.

Ensure proper formatting: semicolon-separated skills/resources and headers included.

## Project Structure

main.py – Main interactive application with all modules (career, upskilling, retirement, ML-based recommendations).

data/ – Contains all input CSV files.

models/ – Saved ML models (e.g., KMeans career clustering).

output/ – Saved Parquet files for recommendations, upskilling plans, and retirement corpus.

requirements.txt – Python dependencies.

## Metrics & insights

| Module                         | Metric / Output                                   |
| ------------------------------ | ------------------------------------------------- |
| Career Planning                | Recommended careers and required skills           |
| Upskilling Plan                | Recommended skills and learning resources         |
| Retirement Planning            | Estimated retirement corpus and yearly growth     |
| Retirement Planning            | Top 5 investment options                          |
| ML-Based Career Recommendation | Recommended careers based on user-provided skills |

## Future Enhancements

Expand ML career recommendations with larger datasets and NLP for free-text skills.

Integrate multiple income streams and tax-aware retirement planning.

Fetch online course links automatically for upskilling.

Add persistent user profiles for personalized multi-session recommendations.

Build Streamlit/Dash dashboard for interactive visualization of career, skill, and retirement data.