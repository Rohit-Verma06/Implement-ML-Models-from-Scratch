import sklearn
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import time
class my_linear_regressor:
    def __init__(self,learning_rate=0.01,epoches=100):
        self.lr=learning_rate
        self.epoches=epoches
        self.coef=None
        self.intercept=None

    def fit(self,Xtrain,ytrain):
        self. loss_values=[]
        self.intercept=0
        self.coef=np.ones(Xtrain.shape[1])
        for i in range(self.epoches):
            ypred=np.dot(Xtrain,self.coef)+self.intercept
            slope_intercept=-2*np.mean(ytrain-ypred)
            self.intercept=self.intercept-self.lr*slope_intercept
            slope_coef=(-2/Xtrain.shape[0])*np.dot(ytrain-ypred,Xtrain)
            self.coef=self.coef-self.lr*slope_coef


    def predict(self,Xtest):
        return np.dot(Xtest,self.coef)+self.intercept


X,y=load_diabetes(return_X_y=True)
Xtrain,Xtest,ytrain,ytest=train_test_split(X,y,test_size=0.25,random_state=42)
scaler=StandardScaler()
Xtrain=scaler.fit_transform(Xtrain)
Xtest=scaler.transform(Xtest)
lin_reg=LinearRegression()
lin_reg.fit(Xtrain,ytrain)
predict=lin_reg.predict(Xtest)
r2score=r2_score(ytest,predict)
print("Linear regressor score : ",r2score)
print("Linear regressor intercept B0 : ",lin_reg.intercept_)
print("Linear regressor coefficients : ",lin_reg.coef_)
my_lin_reg=my_linear_regressor()
start=time.time()
my_lin_reg.fit(Xtrain,ytrain)
end=time.time()
print("THe time taken by the model to train is : ",end-start)
predictions=my_lin_reg.predict(Xtest)
My_score=r2_score(ytest,predictions)
print("My score : ",My_score)
print("My intercept B0 : ",my_lin_reg.intercept)
print("My coefficients : ",my_lin_reg.coef)