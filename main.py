import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split


database = pd.read_excel('./data/squeezing data.xlsx')
from sklearn.preprocessing import LabelEncoder

X=database.values[:,1:6].astype('float')
y=database.values[:,6].astype('int')
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, stratify=y, random_state=18)

#==================================================================

from imblearn.over_sampling import BorderlineSMOTE
from sklearn.preprocessing import MinMaxScaler,StandardScaler

borderline_smote = BorderlineSMOTE(sampling_strategy='auto', random_state=0)
X_train,y_train = borderline_smote.fit_resample(X_train,y_train)

scale=StandardScaler()
X_train=scale.fit_transform(X_train)
X_test=scale.transform(X_test)

#==================================================================

# Import libraries 
import numpy as np
import pandas as pd
from mealpy import ARO 
from deepforest import CascadeForestClassifier
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


def fitness_function(solution):
    n_estimators = int(solution[0])  
    n_trees = int(solution[1])    
    max_layers = int(solution[2]) 
    
    cascade_forest = CascadeForestClassifier(n_estimators=n_estimators, n_trees=n_trees, max_layers=max_layers,random_state=48)
    cascade_forest.fit(X_train, y_train)

    y_pred_proba = cascade_forest.predict_proba(X_train)
    cross_entropy = log_loss(y_train, y_pred_proba)
    
    return cross_entropy


n_estimators_range = (1, 10) 
n_trees_range = (10, 100)   
max_layers_range = (10, 30)  


problem_dict = {
    "fit_func": fitness_function,
    "lb": [n_estimators_range[0], n_trees_range[0], max_layers_range[0]],  
    "ub": [n_estimators_range[1], n_trees_range[1], max_layers_range[1]], 
    "minmax": "min", 
}

pop_size_all = [10, 30, 50, 70, 90, 110]
total = len(pop_size_all)
done = 0

for pop_size in pop_size_all:
    epoch = 100
    
    model = ARO.IARO(epoch, pop_size)
    best_position, best_fitness = model.solve(problem_dict)
    fitness_all=model.history.list_global_best_fit
    
    print(f"Optimal deep forest parameters: {best_position}")
    print(f"Fitness value: {best_fitness}")
    print(f"fitness all: {fitness_all}")
    
    history = model.history.list_global_best_fit
    plt.figure()
    plt.plot(history)
    plt.title('Fitness over iterations')
    plt.xlabel('Iteration')
    plt.ylabel('Fitness')
    plt.show()
  
    n_estimators = int(best_position[0])
    n_trees= int(best_position[1])
    max_layers = int(best_position[2])

    
    cascade_forest = CascadeForestClassifier(
        n_estimators=n_estimators, 
        n_trees = n_trees,
        max_layers = max_layers, 
        random_state=48
    )
    cascade_forest.fit(X_train, y_train)
    
    y_train_pred = cascade_forest.predict(X_train)
    y_test_pred = cascade_forest.predict(X_test)
    
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    print("train accuracy:", train_accuracy)
    print("test accuracy:", test_accuracy)
    

    print("training confusion_matrix:")
    print(confusion_matrix(y_train, y_train_pred))
    print("testing confusion_matrix:")
    print(confusion_matrix(y_test, y_test_pred))
    
    done += 1
    print(f'The loop for the population size of {pop_size} has been completed, and there are still {total - done} loops remaining that have not been finished.')

#==================================================================

from deepforest import CascadeForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

# Create deep forest classifier
clf_DF_IARO_30 = CascadeForestClassifier(n_estimators=1, 
                              n_trees=62, 
                              max_layers=13,  
                              random_state=48)

# Fit the model on training set
clf_DF_IARO_30.fit(X_train, y_train)

# Predict on training set and test set
y_train_pre_DF_IARO_30 = clf_DF_IARO_30.predict(X_train)
y_test_pre_DF_IARO_30 = clf_DF_IARO_30.predict(X_test)

# Calculate accuracy
train_accuracy_DF_IARO_30 = accuracy_score(y_train, y_train_pre_DF_IARO_30)
test_accuracy_DF_IARO_30 = accuracy_score(y_test, y_test_pre_DF_IARO_30)

# Calculate confusion matrix
cm_train_DF_IARO_30 = confusion_matrix(y_train, y_train_pre_DF_IARO_30)
cm_test_DF_IARO_30 = confusion_matrix(y_test, y_test_pre_DF_IARO_30)

print("Training accuracy of deep forest model:", train_accuracy_DF_IARO_30)
print("Test accuracy of deep forest model:", test_accuracy_DF_IARO_30)

print("Training confusion matrix of deep forest model:")
print(cm_train_DF_IARO_30)
print("Test confusion matrix of deep forest model:")
print(cm_test_DF_IARO_30)

y_val_pre_DF = clf_DF_IARO_30.predict(X_val)
val_accuracy_DF = accuracy_score(y_val, y_val_pre_DF)
print(val_accuracy_DF)

