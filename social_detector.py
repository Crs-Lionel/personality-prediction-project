import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint
from sklearn.metrics import accuracy_score,confusion_matrix

df = pd.read_csv(r"personality_dataset.csv")

print(df.head())
print(df.info())
print(df.describe(include='all'))

target_column_name = 'Personality'
X = df.drop(target_column_name, axis=1)
y = df[target_column_name]

le_y = LabelEncoder()
y = le_y.fit_transform(y)

print(X.isnull().sum())

n_c=X.select_dtypes(include=np.number).columns
c_c=X.select_dtypes(include='object').columns

n_imputer=SimpleImputer(strategy='median')
if not n_c.empty:
    X[n_c]=n_imputer.fit_transform(X[n_c])

c_imputer=SimpleImputer(strategy='most_frequent')
if not c_c.empty:
    X[c_c]=c_imputer.fit_transform(X[c_c])

print(X.isnull().sum())

c_c_new=X.select_dtypes(include='object').columns
bin_c_c=[]
multi_c_c=[]
for col in c_c_new:
    if X[col].nunique()==2:
        bin_c_c.append(col)
    elif X[col].nunique()>2:
        multi_c_c.append(col)

for col in bin_c_c:
    le_1=LabelEncoder()
    X[col]=le_1.fit_transform(X[col])

if multi_c_c:
    ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoded_features=ohe.fit_transform(X[multi_c_c])
    feature_names=ohe.get_feature_names_out(multi_c_c)
    n_df=pd.DataFrame(data=encoded_features, columns=feature_names, index=X.index)
    X=X.drop(columns=multi_c_c)
    X=pd.concat([X, n_df], axis=1)

n_c=X.select_dtypes(include=np.number).columns
if not n_c.empty:
    scaler=StandardScaler()
    X[n_c]=scaler.fit_transform(X[n_c])
    X.info()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf_model=RandomForestClassifier(random_state=42)

param_dist={
    'n_estimators': randint(low=60, high=150),
    'max_features': randint(low=1, high=X_train.shape[1]+1),
    'max_depth': randint(low=3, high=20),
    'min_samples_split': randint(low=2,high=10),
    'criterion': ['entropy']
}

random_search = RandomizedSearchCV(
    estimator=rf_model,
    n_iter=50,
    cv=5,
    param_distributions=param_dist,
    n_jobs=-1,
    random_state=42,
    scoring='accuracy',
    verbose=1
)

random_search.fit(X_train,y_train)
best_param=random_search.best_params_
print(best_param)
best_rf_model=RandomForestClassifier(random_state=42, **best_param)
best_rf_model.fit(X_train,y_train)

pred=best_rf_model.predict(X_test)
print("\nAccuracy score: ",accuracy_score(y_test, pred))
print("\nConfusion matrix: ", confusion_matrix(y_test,pred))