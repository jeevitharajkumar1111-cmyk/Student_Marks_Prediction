import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read CSV file
df = pd.read_csv('student.csv')

print("Student Dataset:")
print(df)

# Step 2: Display first 5 rows
print(df.head())

# Step 3: Visualize data
plt.scatter(df['Hours'], df['Marks'])
plt.xlabel('Study Hours')
plt.ylabel('Marks')
plt.title('Student Marks Prediction')
plt.show()

# Step 4: Import ML algorithm
from sklearn.linear_model import LinearRegression

# Step 5: Separate input and output
X = df[['Hours']]
y = df['Marks']

# Step 6: Train the model
model = LinearRegression()
model.fit(X, y)

# Step 7: Predict marks
prediction = model.predict(pd.DataFrame({'Hours': [7]}))

print("Predicted Marks:", prediction)