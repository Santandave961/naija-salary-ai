# NaijaSalary AI - Nigerian Salary Estimator

A data science web application that estimates monthly salaries for tech professionals in Nigeria using Random Forest and SHAP explainability.

Built with Python and Streamlit, deployed on Streamlit Community Cloud.

---

## Live Demo

[Click here to view the app](https://share.streamlit.io)

---

## Overview

This project builds an end-to-end machine learning pipeline that estimates what a tech professional should earn in the Nigerian job market based on their role, experience, industry, location, and education.

It goes beyond a simple prediction by using SHAP (SHapley Additive exPlanations) to show exactly which factors are driving the salary estimate up or down.

---

## Model Performance

| Metric | Value |
|--------|-------|
| Algorithm | Random Forest Regressor |
| Estimators | 200 trees |
| Max Depth | 8 |
| Train/Test Split | 80% / 20% |
| Explainability | SHAP TreeExplainer |

---

## Features

- Salary estimate in NGN with low and high range
- Annual salary equivalent
- SHAP chart explaining why the model gave that estimate
- Salary by Job Title chart
- Salary growth curve by Years of Experience
- Salary by Industry comparison
- Overall Feature Importance chart

---

## Input Features

| Feature | Options |
|---------|---------|
| Job Title | Software Engineer, Data Scientist, Product Manager, Data Analyst, DevOps Engineer, UI/UX Designer, Backend Engineer, Frontend Engineer, Cybersecurity Analyst, ML Engineer, Business Analyst, Mobile Developer |
| Industry | Fintech, Banking, E-commerce, Telecoms, Healthcare |
| Location | Lagos, Abuja |
| Education | BSc, MSc, MBA |
| Company Size | Small, Medium, Large |
| Experience | 0 - 20 years |

---

## Tech Stack

- **Language:** Python 3
- **Framework:** Streamlit
- **ML Library:** scikit-learn
- **Algorithm:** Random Forest Regressor
- **Explainability:** SHAP TreeExplainer
- **Data Processing:** pandas, NumPy
- **Visualisation:** Matplotlib

---

## Project Structure

```
naija-salary-ai/
    app.py              # Main Streamlit application
    requirements.txt    # Python dependencies
    README.md           # Project documentation
```

---

## How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/Santandave961/naija-salary-ai.git
cd naija-salary-ai
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the app**
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## How It Works

1. **Data** - 50 Nigerian tech salary data points across 12 job titles, 5 industries, and 2 cities
2. **Encoding** - Categorical features encoded using scikit-learn LabelEncoder
3. **Model** - Random Forest Regressor with 200 trees trained on an 80/20 split
4. **Explainability** - SHAP TreeExplainer generates per-prediction feature contributions
5. **Output** - Monthly salary in NGN with +/-15% confidence range and annual equivalent

---

## Key Insights

- **Job Title** and **Experience** are the strongest drivers of salary in the Nigerian tech market
- **Fintech** consistently pays higher than other industries
- **Lagos** salaries are on average higher than Abuja
- **MSc/MBA** holders earn noticeably more than BSc at senior levels
- Salary growth accelerates significantly between 5 and 10 years of experience

---

## Author

**Okparaji Wisdom**
Data Science Student | Fintech Portfolio Builder

- GitHub: [@Santandave961](https://github.com/Santandave961)
- LinkedIn: [Connect with me](https://linkedin.com)

---

## License

MIT License - feel free to use and modify this project.
