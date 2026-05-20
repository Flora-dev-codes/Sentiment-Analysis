import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

train = pd.read_csv('train.csv',sep=",")
#test = pd.read_csv('test.csv',sep=",") #With the setup below, the Regression achieves F1 of .5314

test = train.sample(frac=0.1) #random sample -> alternates in the region between 49 and 59 for macro F1
train = train.drop(test.index)

count_vect = CountVectorizer()

trainLabels = np.array(train["label"])
testLabels = np.array(test["label"])

trainInputs = count_vect.fit_transform(train["full_text"])
testInputs = count_vect.transform(test["full_text"])

lr = LogisticRegression(penalty="l1", solver="saga", tol=0.01,random_state=218) # define the model
lr.fit(trainInputs,trainLabels) # fit the model to the training data
testPredict = lr.predict(testInputs) # use the model to make predictions

print ("Results - Sklearn - LogisticRegression:")
print (confusion_matrix(testLabels,testPredict))
print (f1_score(testLabels,testPredict,average='macro'))