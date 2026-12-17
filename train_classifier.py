import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

data_dict = pickle.load(open(r'sign language\data.pickle','rb'))


data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])


x_train,x_test,y_train,y_test=train_test_split(data,labels,test_size=0.2,shuffle=True,stratify=labels)

model =  RandomForestClassifier()
model.fit(x_train,y_train)
y_predict = model.predict(x_test)

score = accuracy_score(y_test, y_predict)
print("Accuracy:", score)

f = open(r'sign language\model.p','wb')
pickle.dump({'model':model},f)
f.close()