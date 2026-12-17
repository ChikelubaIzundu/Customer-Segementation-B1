## 1. Project Overview

This project focuses on analysing customer purchasing behaviour and segmenting customers using unsupervised machine learning techniques.

The aim is to identify meaningful customer groups based on their purchasing patterns and generate business insights that can support customer relationship management, targeted marketing, customer retention, and business decision-making.

The project uses the Online Retail II dataset from the UCI Machine Learning Repository. It applies Recency, Frequency, and Monetary (RFM) analysis alongside the K-Means clustering algorithm to identify customer segments.

An interactive Streamlit dashboard is also developed to present key business metrics, visualisations, and customer segmentation results.

## 2. Project Objectives

The major objectives are to:

- Analyse historical customer transaction data.
- Clean and prepare the dataset for analysis.
- Perform exploratory data analysis (EDA) to identify purchasing trends.
- Calculate customer Recency, Frequency, and Monetary (RFM) values.
- Apply unsupervised machine learning to segment customers.
- Evaluate clustering performance using the Silhouette Score.
- Develop an interactive dashboard for business intelligence and visualisation.
- Provide insights that can support data-driven marketing strategies.

## 3. Dataset Description

The project uses the *Online Retail II dataset*, obtained from the UCI Machine Learning Repository.

The dataset contains historical online retail transactions.

### Dataset Features

| Column | Description |
|---|---|
| Invoice | Unique invoice number |
| StockCode | Product identification code |
| Description | Product description |
| Quantity | Number of products purchased |
| InvoiceDate | Date and time of transaction |
| Price | Price per unit |
| Customer ID | Unique customer identification number |
| Country | Customer's country |

## 4. Technologies and Tools Used

The project was developed using the following technologies:

- *Python:* Primary programming language.
- *Pandas:* Data manipulation and analysis.
- *NumPy:* Numerical computations.
- *Matplotlib and Seaborn:* Data visualisation.
- *Scikit-learn:* Machine learning and clustering.
- *K-Means:* Customer segmentation algorithm.
- *PCA:* Dimensionality reduction for visualising clusters.
- *Streamlit:* Interactive dashboard development.
- *Jupyter Notebook:* Data exploration, experimentation, and model development.
- *Joblib:* Saving and loading trained machine learning models.

## 5. Project Methodology

The project follows these major stages:

### 5.1 Data Loading and Exploration

The Online Retail II dataset was loaded into Python using Pandas.

Initial exploration was performed to understand:
- Dataset dimensions.
- Column names and data types.
- Missing values.
- Duplicate records.
- Transaction patterns.
- Customer and product information.

### 5.2 Data Cleaning and Preprocessing

The dataset was cleaned to improve data quality and prepare it for analysis.

The following preprocessing operations were performed:

- Removed duplicate records.
- Removed transactions with missing Customer IDs.
- Excluded cancelled invoices.
- Removed transactions with zero or negative quantities.
- Removed transactions with zero or negative prices.
- Converted Customer ID to integer format.
- Created a new TotalPrice column.

The TotalPrice column was calculated as:

TotalPrice = Quantity × Price

After cleaning, the dataset contained *400,916 transaction records* and *4,312 unique customers*.

### 5.3 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer purchasing behaviour and business performance.

The analysis included:

- Total revenue.
- Total number of customers.
- Total number of transactions.
- Average order value.
- Monthly revenue trends.
- Top-performing countries.
- Top-selling products.

### 5.4 RFM Feature Engineering

RFM analysis was used to understand customer purchasing behaviour.

Three customer-level features were calculated:

*Recency:* Measures how recently a customer made a purchase.

*Frequency:* Measures how many unique transactions a customer made.

*Monetary:* Measures the total amount spent by a customer.

The RFM formula is:

- Recency = Reference Date − Most Recent Purchase Date
- Frequency = Number of Unique Invoices
- Monetary = Total Customer Spending

The reference date was set to one day after the latest transaction date in the dataset.

### 5.5 Data Transformation and Scaling

The RFM variables showed highly skewed distributions.

To reduce the influence of extreme values, the log1p() transformation was applied to the Recency, Frequency, and Monetary features.

StandardScaler was then used to standardise the transformed features before clustering.

### 5.6 Customer Segmentation Using K-Means

K-Means clustering was applied to group customers based on their RFM characteristics.

Different cluster numbers, ranging from K=2 to K=10, were tested.

The Silhouette Score was used to evaluate the clustering results.

The best score among the tested configurations was obtained with *K=2, achieving a Silhouette Score of approximately **0.4223*.

Therefore, a two-cluster K-Means model was selected for the initial customer segmentation.

### 5.7 Model Evaluation and Visualisation

The clustering model was evaluated using the Silhouette Score.

Principal Component Analysis (PCA) was also applied to reduce the three-dimensional RFM data into two dimensions for visualisation.

This made it possible to display customer clusters in a two-dimensional scatter plot.

### 5.8 Model Saving

The trained machine learning components were saved using Joblib.

The saved files include:

- kmeans_model.pkl
- scaler.pkl
- pca_model.pkl

These files are used by the Streamlit application to generate customer segmentation results.

## 6. Key Business Metrics

The analysis of the cleaned dataset produced the following results:

| Business Metric | Result |
|---|---:|
| Total Revenue | £8,798,233.74 |
| Total Customers | 4,312 |
| Total Transactions | 19,213 |
| Average Order Value | £457.93 |
| Cleaned Transaction Records | 400,916 |

These metrics provide an overview of business performance and customer purchasing activity.

## 7. Interactive Streamlit Dashboard

An interactive dashboard was developed using Streamlit to present the results of the analysis.

The dashboard provides:

- Key business performance indicators.
- Revenue analysis.
- Monthly revenue trends.
- Top-performing countries.
- Customer cluster distribution.
- PCA-based customer segmentation visualisation.
- RFM cluster profiles.
- Customer-level segmentation results.
- CSV export of customer segmentation data.

The dashboard allows users to explore the results and understand customer behaviour through interactive visualisations.

## 8. Project Structure

The project is organised as follows:

text
Customer Segementation-B1/
│
├── data/
│   └── online_retail_II.xlsx
│
├── notebooks/
│   └── customer_segmentation.ipynb
│
├── models/
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   └── pca_model.pkl
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore


## 9. Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

bash
git clone YOUR_GITHUB_REPOSITORY_URL


### Step 2: Navigate to the Project Directory

bash
cd "Customer Segementation-B1"


### Step 3: Install Dependencies

bash
pip install -r requirements.txt


### Step 4: Run the Streamlit Application

bash
python -m streamlit run app.py


### Step 5: Open the Dashboard

Streamlit will provide a local URL, usually:

text
http://localhost:8501


Open this address in your web browser to access the dashboard.

*Note:* Ensure that the dataset and saved model files are available in their respective folders before running the application.

## 10. Results and Business Insights

The project demonstrates how transaction data can be transformed into useful customer intelligence.

By grouping customers according to their purchasing behaviour, businesses can develop more targeted strategies.

Potential applications include:

- Identifying valuable and frequent customers.
- Developing customer retention campaigns.
- Improving marketing strategies.
- Identifying customers who may need re-engagement.
- Supporting customer relationship management.
- Improving business decision-making through data analysis.

Specific customer segment names and recommendations should be assigned after reviewing the actual RFM profiles of the resulting clusters.

## 11. Limitations

The project has some limitations:

1. Transactions with missing Customer IDs were excluded because they could not be reliably associated with individual customers.
2. Cancelled invoices were excluded from the primary analysis.
3. Transactions with zero or negative quantities were excluded. Some negative quantities may represent product returns or credit adjustments.
4. The dataset covers a historical period and may not represent current customer behaviour.
5. K-Means requires the number of clusters to be specified before training.
6. The two-cluster solution was selected based on the highest Silhouette Score among the tested values, but the best mathematical score does not necessarily guarantee the most useful business segmentation.

## 12. Future Improvements

Possible improvements include:

- Experimenting with alternative clustering algorithms such as DBSCAN and Hierarchical Clustering.
- Testing additional cluster configurations.
- Developing more detailed customer segment profiles.
- Incorporating customer lifetime value analysis.
- Including customer retention and churn analysis.
- Improving the dashboard with additional interactive filters.
- Deploying the application online for wider accessibility.

## 13. Conclusion

This project demonstrates the application of unsupervised machine learning and business intelligence techniques to customer transaction data.

Through data cleaning, exploratory analysis, RFM feature engineering, and K-Means clustering, customer purchasing patterns were analysed and customers were grouped according to their behavioural characteristics.

The interactive Streamlit dashboard provides a practical way to explore the results and communicate business insights.

Overall, the project highlights how machine learning can support customer segmentation, improve marketing decisions, and help businesses develop more effective customer relationship strategies.