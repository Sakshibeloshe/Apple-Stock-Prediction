import pandas as pd
apple=pd.read_csv("HistoricalQuotes.csv")
#print(apple.head())
print("training days =",apple.shape)
import matplotlib.pyplot as plt
import seaborn as sns

# Convert prices (remove $ and convert to float) as scikit model cannot train with $ sign
price_cols = [" Close/Last", " Open", " High", " Low"]
for col in price_cols:
    apple[col] = apple[col].str.replace("$", "", regex=False).astype(float)

#apple[" Close/Last"] = apple["Close/Last"].replace({'\$': ''}, regex=True).astype(float)
sns.set() #function in Seaborn is used to configure the default aesthetic parameters for plots. This function allows for consistent styling across multiple plots without needing to manually set parameters for each one.
plt.figure(figsize=(10, 4))
plt.title("Apple's Stock Price")
plt.xlabel("Days")
plt.ylabel("Close Price USD ($)")
plt.plot(apple[" Close/Last"])
#plt.show()
#to get closed price
#apple = apple[[" Close/Last"]]
#print(apple.head())

#creating a variable to predict X days in the future
futureDays=25

#Create a new target column shifted ‘X’ units/days up:
apple["Prediction"] = apple[[" Close/Last"]].shift(-futureDays)#pandas method,moves ahead by 25, that is stores the value of stock 25 days from now
#print(apple.head())
#print(apple.tail())

import numpy as np
# Features (all columns except "Prediction")
x = np.array(apple.drop(["Prediction","Date"], axis=1))[:-futureDays]#dropping date as well here as date is not int literal and causing problem in decision tree regressor
"""You’re converting the result to np.array → that’s fine if you need a raw NumPy array for training a model, but usually keeping it as a DataFrame is safer for debugging.
The [:-futureDays] → this slices off the last futureDays rows (because those will have NaN in the "Prediction" column). That part is correct."""
print(x)
# Target (the future price we want to predict)
y = np.array(apple["Prediction"])[:-futureDays]

#75% for training and 25% for testing
from sklearn.model_selection import train_test_split
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.25)

# Creating the decision tree regressor model
from sklearn.tree import DecisionTreeRegressor
tree = DecisionTreeRegressor().fit(xtrain, ytrain)

# creating the Linear Regression model
from sklearn.linear_model import LinearRegression
linear = LinearRegression().fit(xtrain, ytrain)

#To get the last ‘x’ rows/days of the feature dataset
xfuture = apple.drop(["Prediction", "Date"], axis=1)[:-futureDays] #had to add the date because removing date column can make the scikit train
xfuture = xfuture.tail(futureDays)
xfuture = np.array(xfuture)
#print(xfuture)

#to see model tree prediction
treePrediction = tree.predict(xfuture)
print("Decision Tree prediction =",treePrediction)

#to see linear regression prediction
linearPrediction = linear.predict(xfuture)
print("Linear regression Prediction =",linearPrediction)

"""
#visualize decision tree prediction
predictions = treePrediction
valid = apple[x.shape[0]:]
valid["Predictions"] = predictions
plt.figure(figsize=(10, 6))
plt.title("Apple's Stock Price Prediction Model(Decision Tree Regressor Model)")
plt.xlabel("Days")
plt.ylabel("Close Price USD ($)")
plt.plot(apple["Close Price"])
plt.plot(valid[["Close Price", "Predictions"]])
plt.legend(["Original", "Valid", "Predictions"])
plt.show()

#visualize linear regression prediction
predictions = linearPrediction
valid = apple[x.shape[0]:]
valid["Predictions"] = predictions
plt.figure(figsize=(10, 6))
plt.title("Apple's Stock Price Prediction Model(Linear Regression Model)")
plt.xlabel("Days")
plt.ylabel("Close Price USD ($)")
plt.plot(apple["Close Price"])
plt.plot(valid[["Close Price", "Predictions"]])
plt.legend(["Original", "Valid", "Predictions"])
plt.show()
"""