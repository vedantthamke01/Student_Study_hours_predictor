from sklearn.preprocessing import PolynomialFeatures
import numpy as np
from sklearn.linear_model import LinearRegression

X = [[1],[2],[3],[4],[5],[6]]
y = [20,35,50,70,90,115]

poly = PolynomialFeatures(degree=2)
X = poly.fit_transform(X)

model = LinearRegression()
model.fit(X,y)

n = int(input("Enter the number of hours you study :"))
prediction = model.predict(poly.transform([[n]]))
print("The predicted marks for study of", n, "hours is", prediction[0])

