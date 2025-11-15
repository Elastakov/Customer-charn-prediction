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
train=pd.read_csv('train.csv')
test=pd.read_csv('test.csv')

#2.View our data
#print(train.info())
#print(test.info())
#print(train.describe())
#print(test.describe())

#pt.show()
#3.Handle missing values
print(train.isnull().sum()) #no missing values at train dataset
print (test.isnull().sum())  #no missing values at test dataset

#4.Visualize our train data
    #A)Categorical datase
     # gender
pt.figure(figsize=(8,6))
sb.countplot(data=train,x='Gender',hue='Churn')
pt.title('GENDER DISTRIBUTION')
pt.xlabel('gender')

   #LOCATION
pt.figure(figsize=(8,6))
sb.countplot(data=train,x='Location',hue='Churn')
pt.title('LOCATION DISTRIBUTION')
pt.xlabel('LOCATION')

   #SUB_TYPE
pt.figure(figsize=(8,6))
sb.countplot(data=train,x='Subscription_Type',hue='Churn')
pt.title('SUB_TYPE DISTRIBUTION')
pt.xlabel('SUBSCRIPTION TYPE')

   #LAST INTERACTION TYPE
pt.figure(figsize=(8,6))
sb.countplot(data=train,x='Last_Interaction_Type',hue='Churn')
pt.title('LAST INTERACTION TYPES DISTRIBUTION')
pt.xlabel('last int_type')
    #Numerical dataset
     #age
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Age',bins=10,hue='Churn')
pt.title('AGE DISTRIBUTION')
pt.xlabel('AGE')


     #Account_Age_Months
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Account_Age_Months',bins=10,hue='Churn')
pt.title('ACCOUNT AGE MONTHS DISTRIBUTION')
pt.xlabel('AGE')


     #Total usage hours
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Total_Usage_Hours',bins=10,hue='Churn')
pt.title('TOTAL USAGE HOURS DISTRIBUTION')
pt.xlabel('HOURS')


     #SUPPORT CALLS
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Support_Calls',bins=10,hue='Churn')
pt.title('SUPPORT CALLS')
pt.xlabel('SUPPORT CALLS')


     #LATE PAYMENTS
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Late_Payments',bins=10,hue='Churn')
pt.title('LATE PAYMENT DISTRIBUTION')
pt.xlabel('LATE PAYMENT')


     #STREAMING USAGE
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Streaming_Usage',bins=10,hue='Churn')
pt.title('STREAMING USAGE DISTRIBUTION')
pt.xlabel('STREAM USAGE')


     #DISCOUNT USED
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Discount_Used',bins=10,hue='Churn')
pt.title('DISCOUNT USED DISTRIBUTION')
pt.xlabel('DISCOUNT')


     #SATISFACTION SCORE
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Satisfaction_Score',bins=10,hue='Churn')
pt.title('SATISFACTION SCORE DISTRIBUTION')
pt.xlabel('SATISFACTION SCORE')


     #COMPLAINT TICKETS
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Complaint_Tickets',bins=10,hue='Churn')
pt.title('COMPLAINT TICKETS DISTRIBUTION')
pt.xlabel('complaint tickets')


     #PROMO OPTED IN
pt.figure(figsize=(8,6))
sb.histplot(data=train,x='Promo_Opted_In',bins=10,hue='Churn')
pt.title('PROMO OPTED IN DISTRIBUTION')
pt.xlabel('PROMO OPTED IN')


#DATA PROCESSING
#a)create our churn data from train data and combining our train and test data while dropping
#churn column from train data dfor easier manipulation of data
churn=train['Churn']
train=train.drop(labels='Churn',axis=1)
alldata=pd.concat([train,test],axis=0)

StandardScaler().fit_transform(alldata[['Account_Age_Months','Monthly_Spending','Total_Usage_Hours','Support_Calls','Late_Payments',"Streaming_Usage",'Discount_Used','Satisfaction_Score','Complaint_Tickets','Promo_Opted_In']
])
#b)-creating a variables to represents our categorical data and likewise for numerical data from our combined data
#  -converting our categorical data to numeric using one hot encoding
#  -scaling our numerical data to be uniform
cat_features=['Gender','Location','Subscription_Type','Last_Interaction_Type']
num_features=[#'Account_Age_Months',#
     'Monthly_Spending','Total_Usage_Hours','Support_Calls','Late_Payments',"Streaming_Usage",'Discount_Used','Satisfaction_Score','Complaint_Tickets','Promo_Opted_In']
alldata_num=pd.get_dummies(alldata[cat_features])

alldata_cat=alldata[num_features]
#c) combining our preprocessed numerical and categorical data
all_train_data=pd.concat([alldata_num,alldata_cat],axis=1)

#d)Splitting our combined data to train and test dataset
train=all_train_data.iloc[:len(train)]
test=all_train_data.iloc[len(train):]
#e)splitting our train data to produce validation and training data
train_x,val_x,train_y,val_y=train_test_split(train,churn,random_state=42,shuffle=True,test_size=0.2)




   #CORRELATION
#corr_matrix= all_train_data.corr()
#sb.heatmap(corr_matrix,annot=False)
#pt.title('CORRELATION OF TRAIN DATA')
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
param_grid={'n_estimators':[50,150,250],'max_features':['sqrt','log2'],
            'max_depth':[4,6,8,10,None],'min_samples_split':[2,5,10]
            ,'min_samples_leaf':[1,2,4],'criterion':['gini','entropy']}
grid_search=GridSearchCV(estimator=RandomForestClassifier(random_state=42)
            ,param_grid=param_grid,cv=5,n_jobs=-1,verbose=2,scoring='accuracy')
grid_search.fit(train,churn)
print(grid_search.best_score_)
best_model= grid_search.best_estimator_
y_test=best_model.predict(test)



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
param_Grid={'solver':['saga','liblinear']#optimazation algorthm
            ,'penalty':['l1','l2','elasticnet']#TYPE OF REGULARAZATION
            ,'c':[0.001,0.1,10,100]# inverse OF REGULARAZATION strength
            }
grid_sea=GridSearchCV(estimator=LogisticRegression(random_state=42),scoring=accuracy,
                      verbose=2,param_grid=param_Grid,cv=6,n_jobs=-1)
grid_sea.fit(X=train,y=churn)
print(grid_sea.best_score_)
print(grid_sea.best_params_)
better=grid_sea.best_estimator_
prediction_log=better.predict(test)























