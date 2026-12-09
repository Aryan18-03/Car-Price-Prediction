# 🚗 Car Price Prediction

A beginner-friendly machine learning project developed as **Task 2 of my CodeAlpha Internship**. It estimates the resale price of a used car from its details using **Linear Regression**, with an interactive **Streamlit** web application.

## 🚀 Live Application

Try the deployed Car Price Prediction app here:

**[Open Car Price Prediction — Live Streamlit App](https://car-price-prediction-4ez7psgbh85w6rpqvkgfh7.streamlit.app/)**

The app lets users choose a car and enter its details. The estimated resale price refreshes automatically when the inputs are changed.

## 🎯 Project Objective

The goal of this project is to estimate a used car's selling price using information such as its manufacturing year, present price, kilometres driven, fuel type, seller type, transmission, and number of previous owners.

The predicted selling price is displayed in **lakhs**. **Important:** This project uses a historical used-car dataset with **2018 as its reference year**. Its predictions are educational estimates based on that older price context, not verified 2026 market valuations. Actual resale prices may differ significantly.

## 🧰 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Jupyter Notebook

## 📊 Dataset Information

The dataset is stored in `car_data.csv`. It contains the following columns:

| Column | Description |
|---|---|
| `Car_Name` | Name of the car |
| `Year` | Manufacturing year |
| `Selling_Price` | Selling price of the car (target variable) |
| `Present_Price` | Current ex-showroom price |
| `Driven_kms` | Distance travelled by the car in kilometres |
| `Fuel_Type` | Fuel used by the car |
| `Selling_type` | Whether the seller is a dealer or an individual |
| `Transmission` | Manual or automatic transmission |
| `Owner` | Number of previous owners |

## ⚙️ Project Workflow

1. Load the car dataset using Pandas.
2. Remove duplicate records.
3. Create a `Car_Age` feature using the historical reference year 2018.
4. Separate the input features from the target column, `Selling_Price`.
5. Convert categorical columns (`Fuel_Type`, `Selling_type`, and `Transmission`) into numerical columns using one-hot encoding.
6. Train a **Linear Regression** model.
7. Use the trained model to estimate the selling price from car details entered in the Streamlit application.

## 🖥️ Run the Project on Your Computer

### 1. Clone the repository

```bash
git clone https://github.com/Aryan18-03/Car-Price-Prediction.git
```

### 2. Open the project folder

```bash
cd Car-Price-Prediction
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser. Select a car and enter its details; the estimated selling price updates automatically as you change the inputs.

## 📁 Project Structure

```text
Car-Price-Prediction/
│
├── Car_Price_Prediction.ipynb   # Model development notebook
├── app.py                       # Streamlit application
├── car_data.csv                 # Dataset
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation
```

## 💡 Important Notes

- The Streamlit application trains the Linear Regression model from `car_data.csv` when it starts. The trained model is cached during the app session.
- A separate model file such as `.pkl` is not required.
- The app uses the full cleaned dataset for training when it starts.
- The `Car_Age` feature is calculated using 2018 as the reference year, matching the project implementation.
- The model is trained on a historical dataset using **2018 as its reference year**. It does not represent current 2026 market pricing.
- The prediction is an educational estimate based on the historical dataset and model; it is not a guaranteed or current market price.

## 🏅 Internship

- Organization: **CodeAlpha**
- Internship task: **Task 2 — Car Price Prediction**

## 👨‍💻 Author

**Aryan**

- GitHub: [Aryan18-03](https://github.com/Aryan18-03)
- LinkedIn: [Aryan - Data Analyst](https://www.linkedin.com/in/aryan-data-analyst183/)

---

If you find this project useful, feel free to explore the repository and share your feedback.
