
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_squared_error
scaler = StandardScaler()
model = LinearRegression()

df = pd.read_csv('dataset_house_price.csv')

df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month

df = df.drop(['date','street','statezip','country'], axis=1)

df = pd.get_dummies(df, columns=['city'], dtype=int)


X = df.drop('price', axis=1)
y = df['price']
X_train,X_test,y_train,y_test = train_test_split(X,y , random_state=42,test_size=0.20)

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model.fit(X_train,y_train)

y_pred = model.predict(X_test)

score = r2_score(y_test,y_pred)
print('R2 Score:', score)
score2 = mean_squared_error(y_test,y_pred)
score2 = np.sqrt(score2)
print('Root Mean Squared Error:', score2)
