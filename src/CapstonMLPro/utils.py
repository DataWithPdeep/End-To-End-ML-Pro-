import os
import sys
from src.CapstonMLPro.exception import CustomException
from src.CapstonMLPro.logger import logging
import pandas as pd 
from sklearn.model_selection import GridSearchCV
import pickle
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score
from dotenv import load_dotenv
import pymysql

load_dotenv()

host=os.getenv("host")
user=os.getenv("user")
password=os.getenv("password")
db=os.getenv("db")

def read_sql_data():
    logging.info("Reading SQL database started")
    try:
        mydb=pymysql.connect(

           host = os.getenv("DB_HOST"),
           user = os.getenv("DB_USER"),
           password = os.getenv("DB_PASSWORD"),
           db = os.getenv("DB_NAME")
        )
        logging.info("Connection Established", {mydb})
        df=pd.read_sql_query('Select * from raw',mydb)
        print(df.head())

        return df



    except Exception as ex:
        raise CustomException(ex)
    
def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)

def evaluate_models(X_train, y_train, X_test, y_test, models, param):
    try:
        report = {}
        trained_models = {}

        for i in range(len(models)):
            model = list(models.values())[i]
            para = param[list(models.keys())[i]]

            gs = GridSearchCV(model, para, cv=3)
            gs.fit(X_train, y_train)

            best_model = gs.best_estimator_

            # 🔥 Store trained model
            trained_models[list(models.keys())[i]] = best_model

            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)

            train_score = r2_score(y_train, y_train_pred)
            test_score = r2_score(y_test, y_test_pred)

            report[list(models.keys())[i]] = test_score

        return report, trained_models

    except Exception as e:
        raise CustomException(e, sys)