import pandas as pd
import seaborn as sb
import numpy as np
import matplotlib as mt
import matplotlib.pyplot as pt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score,GridSearchCV,train_test_split



#1.Loading  data
train=pd.read_csv('train1.csv')
test=pd.read_csv('test1.csv')

#2.View our data
#print(train1.info())
#print(test1.info())
#print(train1.describe())
#print(test1.describe())


#3.Handle missing values
print(train.isnull().sum()) #There missing values at train dataset in each column
print(train['Tenure'].isnull().idxmax()) #position the missing value at tenure
print(train['Age'].isnull().idxmax()) #position the missing value at age and it seemes it is the all of row 199295
train.drop(index=199295,inplace=True)#so we delete the row

print (test.isnull().sum())  #no missing values at test dataset

#4.Visualize our train data
    #A)Categorical datase
     # gender
pt.figure(figsize=(8,6))
sb.countplot(data=train,x='Gender',hue='Churn')
pt.title('GENDER DISTRIBUTION')
pt.xlabel('gender')

#contract length
pt.figure(figsize=(8,6))
sb.countplot(data=train,x='Contract Length',hue='Churn')
pt.title('GENDER DISTRIBUTION')
pt.xlabel('contract length')



   #SUB_TYPE
pt.figure(figsize=(8,6))
sb.countplot(data=train,x='Subscription Type',hue='Churn')
pt.title('SUB_TYPE DISTRIBUTION')
pt.xlabel('SUBSCRIPTION TYPE')

# Numerical dataset
#LAST INTERACTION TYPE
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Last Interaction',hue='Churn')
pt.title('LAST INTERACTION  DISTRIBUTION')
pt.xlabel('last int_type')

     #age
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Age',bins=10,hue='Churn')
pt.title('AGE DISTRIBUTION')
pt.xlabel('AGE')


     #Tenure
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Tenure',bins=10,hue='Churn')
pt.title('TENURE')
pt.xlabel('tenure')


     #Total usage
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Usage Frequency',bins=10,hue='Churn')
pt.title('TOTAL USAGE FREQUENCY')
pt.xlabel('frequency')


     #SUPPORT CALLS
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Support Calls',bins=10,hue='Churn')
pt.title('SUPPORT CALLS')
pt.xlabel('SUPPORT CALLS')


     #PAYMENTS DELAY
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Payment Delay',bins=10,hue='Churn')
pt.title('LATE PAYMENT DISTRIBUTION')
pt.xlabel('LATE PAYMENT')


     #TOTAL SPEND
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Total Spend',bins=10,hue='Churn')
pt.title('STREAMING USAGE DISTRIBUTION')
pt.xlabel('STREAM USAGE')


   #DATA PROCESSING
#a)create our churn data from train data and combining our train and test data while dropping
#churn column from train data dfor easier manipulation of data
churn=train['Churn']
print(churn.value_counts())
train=train.drop(labels='Churn',axis=1)
alldata=pd.concat([train,test],axis=0)

all=alldata[['Age','Last Interaction','Total Spend','Usage Frequency','Support Calls','Payment Delay']]
sq=StandardScaler()
scaled=sq.fit_transform(all)
scaled_data=pd.DataFrame(scaled,columns=all.columns,index=all.index)

#print(scaled_data.head(2))
#b)-creating a variables to represents our categorical data and likewise for numerical data from our combined data
#  -converting our categorical data to numeric using one hot encoding
#  -scaling our numerical data to be uniform
cat_features=['Gender','Subscription Type','Contract Length']
num_features=['Age', 'Last Interaction', 'Total Spend', 'Usage Frequency', 'Support Calls', 'Payment Delay']
alldata_cat=pd.get_dummies(alldata[cat_features])

alldata_num=alldata[num_features]
#print(alldata_cat.info)

#c) combining our preprocessed numerical and categorical data
all_train_data=pd.concat([alldata_num,alldata_cat],axis=1)

#d)Splitting our combined data to train and test dataset
trainsplit=all_train_data.iloc[:len(train)]
testsplit=all_train_data.iloc[len(train):]
#e)splitting our train data to produce validation and training data
train_x,val_x,train_y,val_y=train_test_split(trainsplit,churn,random_state=42,shuffle=True,test_size=0.2)




   #CORRELATION
corr_matrix= all_train_data.corr()
sb.heatmap(corr_matrix,annot=False)
pt.title('CORRELATION OF TRAIN DATA')
#pt.show()


#MODEL CREATION
 #1.Random forest classifier
model=RandomForestClassifier(n_estimators=100,random_state=42,max_depth=5)
model.fit(X=train_x,y=train_y)
prediction=model.predict(val_x)
 #print(prediction)
 #validating our model
accuracy=accuracy_score(val_y,prediction)
print(f'accuracy score:{accuracy*100}')
confusion=confusion_matrix(val_y,prediction)
print(f'confusion matrix:{confusion}')

#grisearch under ranom forest
#param_grid={'n_estimators':[50,150,250],'max_features':['sqrt','log2'],
#            'max_depth':[4,6,8,10,None],'min_samples_split':[2,5,10]
#            ,'min_samples_leaf':[1,2,4],'criterion':['gini','entropy']}
#grid_search=GridSearchCV(estimator=RandomForestClassifier(random_state=42)
#            ,param_grid=param_grid,cv=5,n_jobs=-1,verbose=2,scoring='accuracy')
#grid_search.fit(train,churn)
#print(grid_search.best_score_)
#best_model= grid_search.best_estimator_
#y_test=best_model.predict(test)



#2.logistic regression
 #a)model creation
modello=LogisticRegression(solver='liblinear',random_state=42)
modello.fit(X=train_x,y=train_y)
 #b)validating our model
predictionlo=modello.predict(val_x)
accuracy=accuracy_score(val_y,predictionlo)
print(f"accuracy:{accuracy*100}")
confusionm=confusion_matrix(val_y,predictionlo)

#gridsearch under logistic regression
#param_Grid={'solver':['saga','liblinear']#optimazation algorthm
#            ,'penalty':['l1','l2','elasticnet']#TYPE OF REGULARAZATION
#            ,'C':[0.1,10,100]# inverse OF REGULARAZATION strength
#            }
#grid_sea=GridSearchCV(estimator=LogisticRegression(random_state=42,max_iter=5000),scoring='accuracy',
#                      verbose=2,param_grid=param_Grid,cv=6,n_jobs=-1)
#grid_sea.fit(X=train,y=churn)
#print(grid_sea.best_score_)
#print(grid_sea.best_params_)
#better=grid_sea.best_estimator_
#prediction_log=better.predict(test)
