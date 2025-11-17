# Auto-generated Streamlit app from social_media_analysis.ipynb
# Please review and adjust paths/model names as needed.
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import pickle

st.set_page_config(page_title='Social Media Analysis', layout='wide')
st.title('Social Media Analysis — Streamlit App')

# NOTE: The following blocks are direct translations of your notebook code.
# Some notebook-specific commands were adjusted for Streamlit.



# --- notebook cells ---

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy as sts
from sklearn.preprocessing import StandardScaler,OneHotEncoder,LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import RidgeCV, LassoCV ,Lasso , Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score


df  = pd.read_csv(r"D:\youtube_ad_revenue_dataset.csv")
st.dataframe(df.head())
print(type(df))

df.info()

df.shape

df.isnull().sum()

df.describe

print(type(df))

import warnings

# Example: ignore FutureWarnings
warnings.filterwarnings("ignore", category=FutureWarning)


# list of columns to fill missing values
cols = ["likes", "comments", "watch_time_minutes"]

# fill NaN values in each column with the mean
for col in cols:
    mean_value = df[col].mean()        # calculate mean
    df[col].fillna(mean_value, inplace=True)  # fill NaN with mean

print(df.isnull().sum())  # check if nulls are filled


df['engagement_rate'] = (df["likes"] + df["comments"])/df["views"]

df["date"] = pd.to_datetime(df["date"],errors = "coerce")
df["day"] = df["date"].dt.day.astype("int64")
df['year'] = df['date'].dt.year.astype("int64")
df['month'] = df['date'].dt.month.astype("int64")
df.drop(columns = 'date',inplace = True)

st.dataframe(df.head())
df.columns.tolist()

df.shape

corr = df.select_dtypes(include = "number").corr()

plt.figure(figsize = (10,6))
sns.heatmap(corr,annot = True , cmap = "coolwarm")
plt.title("Correlation Heatmap numeric colum only")
st.pyplot()

plt.figure(figsize = (10,6))
plt.hist(df["ad_revenue_usd"],bins = 50 , density =False,color = 'green')
st.pyplot()

sns.boxplot(df["ad_revenue_usd"])


numeric_col = []
cat_col = []
for col in df.columns:
    if df[col].dtypes in ["int64","float64"]:
        numeric_col.append(col)
    else:
        cat_col.append(col)

print(numeric_col)
print(cat_col)

label_encoder={}
for col in ['video_id', 'category', 'device', 'country']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoder[col] = le

X = df.drop('ad_revenue_usd',axis = 1)
y = df["ad_revenue_usd"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.25 , random_state = 42)
linear_regression = LinearRegression().fit(X_train,y_train)
print(X_train.shape)
print(y_train.shape)

y_pred = linear_regression.predict(X_test)
print("R² Score:", r2_score(y_test, y_pred))
print("MAE:",mean_absolute_error(y_test,y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))


print("linear_coef",linear_regression.coef_,"linear_intercept",linear_regression.intercept_)

alpha = np.logspace(-4,4,1000)
ridge_cv = RidgeCV(alphas = alpha).fit(X_train,y_train)
ridge = Ridge(alpha = ridge_cv.alpha_).fit(X_train,y_train)

from sklearn.linear_model import RidgeCV, LassoCV
lasso_cv = LassoCV(cv = 5, max_iter=40000,random_state = 42 ).fit(X_train, y_train)
lasso = Lasso(alpha = lasso_cv.alpha_).fit(X_train,y_train)

print(lasso_cv.alpha_)
print(ridge_cv.alpha_)

y_pred = ridge.predict(X_test)
print("R² Score:", r2_score(y_test, y_pred))
print("MAE:",mean_absolute_error(y_test,y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

y_pred = lasso.predict(X_test)

print("R² Score:", r2_score(y_test, y_pred))
print("MAE:",mean_absolute_error(y_test,y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

coef_df = pd.DataFrame({
    'Feature': ['Intercept'] + list(X_train.columns),
    'Linear': [linear_regression.intercept_] + list(linear_regression.coef_),
    'Ridge': [ridge.intercept_] + list(ridge.coef_),
    'Lasso': [lasso.intercept_] + list(lasso.coef_)
})

# Round for better readability
coef_df = coef_df.round(6)

# Display neatly
print(coef_df)

coef_df_plot = coef_df.set_index("Feature")[["Linear", "Ridge", "Lasso"]]

# 🎨 Plot grouped bar chart
plt.figure(figsize=(14, 6))
# plotting - converted to Streamlit

plt.figure()

coef_df_plot.plot(kind='bar', figsize=(14, 6))
plt.title("Coefficient Comparison: Linear vs Ridge vs Lasso", fontsize=14)
plt.xlabel("Features", fontsize=12)
plt.ylabel("Coefficient Value", fontsize=12)
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
plt.legend(title="Model", fontsize=10)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
st.pyplot()

# Reset index so 'Feature' becomes a column again
coef_df_plot_reset = coef_df_plot.reset_index()

# Scatter + line plot for Linear model coefficients
plt.figure(figsize=(10,5))
plt.scatter(coef_df_plot_reset["Feature"], coef_df_plot_reset["Lasso"], color="red", label="Data points")
# plotting - converted to Streamlit

plt.figure()

plt.plot(coef_df_plot_reset["Feature"], coef_df_plot_reset["Lasso"], color="blue", label="Line")

plt.title("Lasso Model Coefficients")
plt.xlabel("Feature")
plt.ylabel("Coefficient Value")
plt.xticks(rotation=45, ha='right')
plt.legend()
plt.tight_layout()
st.pyplot()




# ---------------- UI section ----------------
st.sidebar.header("Prediction inputs")

# Heuristically detect columns if there's a dataframe named 'df' in the notebook.
# If present, show sample inputs; otherwise, provide generic numeric inputs.

try:
    df  # from notebook
    cols = list(df.columns[1:6])
    st.sidebar.write("Detected dataframe 'df'. Using first 6 columns as sample inputs.")
    inputs = {}
    for c in cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            inputs[c] = st.sidebar.number_input(
                c, value=float(df[c].median()) if len(df) > 0 else 0.0
            )
        else:
            unique_vals = df[c].dropna().unique()[:10].tolist() if len(df) > 0 else []
            if unique_vals:
                inputs[c] = st.sidebar.selectbox(c, unique_vals)
            else:
                inputs[c] = st.sidebar.text_input(c, value="")
except Exception as e:
    st.sidebar.warning(f"No dataframe detected. Using default input fields. ({e})")
    cols = []
    inputs = {
        "likes": st.sidebar.number_input("likes", 0),
        "shares": st.sidebar.number_input("shares", 0),
        "comments": st.sidebar.number_input("comments", 0),
    }
st.write("## Inputs")
st.write(inputs)

# Try to load a model from common filenames
model = None
for fname in ['model.pkl','model.joblib','best_model.pkl','final_model.pkl','social_media_model.pkl']:
    if os.path.exists(fname):
        try:
            model = joblib.load(fname)
            st.success(f"Loaded model from {fname}")
            break
        except Exception:
            try:
                with open(fname,'rb') as f:
                    model = pickle.load(f)
                st.success(f"Loaded model from {fname} (pickle)")
                break
            except Exception:
                pass

if model is None:
    st.warning("No model file found in the app directory. Please upload or place your model (e.g., model.pkl). Prediction will use a dummy rule.")

if st.button("Predict"):
    # Construct feature vector
    try:
        feature_vals = []
        if cols:
            for c in cols:
                val = inputs[c]
                # try to convert categorical text to numeric by mapping if possible
                if isinstance(val, str):
                    try:
                        val = float(val)
                    except:
                        val = 0
                feature_vals.append(val)
        else:
            feature_vals = [inputs['likes'], inputs['views'], inputs['comments']]
        X = np.array(feature_vals).reshape(1, -1)
        if model is not None:
            pred = model.predict(X)
            st.success(f"Predicted value: {pred[0]}")
        else:
            # simple dummy prediction rule (sum)
            st.info("Using dummy prediction (sum of numeric inputs).")
            s = sum([float(x) for x in X.flatten()])
            st.success(f"Predicted (dummy): {s}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
