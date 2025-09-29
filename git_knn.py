import sklearn
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split,GridSearchCV
from mlxtend.plotting import plot_decision_regions
X,y=make_classification(n_samples=500,n_classes=2,n_clusters_per_class=1,n_features=2,n_informative=1,n_redundant=0,class_sep=7,hypercube=False,random_state=41)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
class KNN:
    def __init__(self,k):
        self.k=k
    def fit(self,Xtrain,ytrain):
        self.Xtrain=Xtrain
        self.ytrain=ytrain

    def predict(self,Xtest):
        cols=self.Xtrain.shape[1]
        final_ans=[]
        for i in range(Xtest.shape[0]):
            distance=[]
            count=0
            for j in range(self.Xtrain.shape[0]):
                add=0
                for col in range(cols):
                    add=add+(Xtest[i,col]-self.Xtrain[j,col])**2
                distance.append((np.sqrt(add),count))
                count=count+1
            sorted_distance_list=sorted(distance)
            ans=sorted_distance_list[0:self.k]
            labels=[]
            for i in ans:
                labels.append(self.ytrain[i[1]])
            count=Counter(labels)
            most_common_label=count.most_common(1)[0][0]
            final_ans.append(most_common_label)
        return final_ans
            
Xtrain,Xtest,ytrain,ytest=train_test_split(X,y,test_size=0.2,random_state=41)
my_knn=KNN(11)
my_knn.fit(Xtrain,ytrain)
predictions=my_knn.predict(Xtest)
print("My score : ",accuracy_score(ytest,predictions))