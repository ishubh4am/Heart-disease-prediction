# ============================
# Project 21: Heart Disease Prediction (PySpark)
# ============================

# 📦 Imports
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, desc
from pyspark.sql.types import DoubleType, StringType
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, Imputer
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
import os
from pyspark.ml.functions import vector_to_array

# 1️⃣ Start Spark Session
spark = SparkSession.builder.appName("HeartDiseasePrediction").getOrCreate()

# 2️⃣ Load Dataset
data_path = r"C:\Users\ASUS\Downloads\int 315 project\data\heart.csv"   # <-- update path if needed
out_dir = r"C:\Users\ASUS\Downloads\int 315 project\outputs"  # adjust if you want
os.makedirs(out_dir, exist_ok=True)
df = (spark.read.option("header", "true")
              .option("inferSchema", "true")
              .csv(data_path))

# Normalize column names
df = df.toDF(*[c.strip().lower() for c in df.columns])

# Expected columns (UCI Heart dataset)
expected = ["age","sex","cp","trestbps","chol","fbs","restecg",
            "thalach","exang","oldpeak","slope","ca","thal","target"]
present = [c for c in expected if c in df.columns]
df = df.select(*present)

# 3️⃣ Handle Missing or Placeholder Values (Simplified)
# Replaces "?", "NA", "NaN", "", "null" with actual nulls
placeholders = ["?", "NA", "NaN", "", "null"]
for c in df.columns:
    df = df.withColumn(c, when(col(c).isin(placeholders), None).otherwise(col(c)))

# 4️⃣ Type Casting
numeric_cols = ["age","trestbps","chol","thalach","oldpeak"]
for c in numeric_cols:
    if c in df.columns:
        df = df.withColumn(c, col(c).cast(DoubleType()))

if "ca" in df.columns:
    df = df.withColumn("ca", col("ca").cast(StringType()))
if "thal" in df.columns:
    df = df.withColumn("thal", col("thal").cast(StringType()))

# Label Column
df = df.withColumnRenamed("target", "label").withColumn("label", col("label").cast(DoubleType()))

# 5️⃣ Missing Value Imputation
# Numeric → median imputation
numeric_for_imputer = [c for c in numeric_cols if c != "label"]
imputer = Imputer(strategy="median", inputCols=numeric_for_imputer,
                  outputCols=[c + "_imp" for c in numeric_for_imputer])

# Mode imputation for categorical columns
cat_cols = ["sex","cp","fbs","restecg","exang","slope","ca","thal"]
cat_cols = [c for c in cat_cols if c in df.columns]

def mode_impute(df_in, col_name):
    non_null = df_in.na.drop(subset=[col_name])
    if non_null.count() == 0:
        return df_in
    mode_value = (non_null.groupBy(col_name)
                           .count()
                           .orderBy(desc("count"))
                           .first()[0])
    return df_in.na.fill({col_name: mode_value})

for c in cat_cols:
    df = mode_impute(df, c)

# 6️⃣ Pipeline: Encode → Assemble → Logistic Regression
stages = [imputer]

# Encode categoricals
index_output_cols = [f"{c}_idx" for c in cat_cols]
ohe_output_cols    = [f"{c}_ohe" for c in cat_cols]

if cat_cols:
    indexers = [StringIndexer(handleInvalid="keep", inputCol=c, outputCol=f"{c}_idx") for c in cat_cols]
    encoder  = OneHotEncoder(handleInvalid="keep", inputCols=index_output_cols, outputCols=ohe_output_cols)
    stages.extend(indexers)
    stages.append(encoder)

# Assemble numeric + categorical features
final_numeric_cols = [c + "_imp" for c in numeric_for_imputer]
feature_cols = final_numeric_cols + ohe_output_cols

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
stages.append(assembler)

# Logistic Regression Model
lr = LogisticRegression(featuresCol="features",
                        labelCol="label",
                        predictionCol="prediction",
                        probabilityCol="probability",
                        rawPredictionCol="rawPrediction",
                        maxIter=100)
stages.append(lr)

pipeline = Pipeline(stages=stages)

# 7️⃣ Train/Test Split (80/20)
train, test = df.randomSplit([0.8, 0.2], seed=42)

# Fit & Predict
model = pipeline.fit(train)
preds = model.transform(test).cache()

# 8️⃣ Evaluate Metrics
acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
f1_eval  = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
roc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")

accuracy = acc_eval.evaluate(preds)
f1       = f1_eval.evaluate(preds)
roc_auc  = roc_eval.evaluate(preds)

print(f"\n📊 Model Evaluation Metrics:")
print(f"Accuracy : {accuracy:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

# 9️⃣ Confusion Matrix
cm_df = (preds.groupBy(col("label").cast("int").alias("actual"),
                       col("prediction").cast("int").alias("predicted"))
                .count()
                .orderBy("actual", "predicted"))
cm_df.show(truncate=False)

# 10️⃣ Save predictions for the dashboard
preds_to_save = preds.select(
    col("label").cast("int").alias("actual"),
    col("prediction").cast("int").alias("predicted"),
    vector_to_array(col("probability")).getItem(1).alias("prob_1")  # class=1 probability
)

(preds_to_save
 .coalesce(1)  # single CSV part for convenience
 .write.mode("overwrite")
 .option("header", True)
 .csv(os.path.join(out_dir, "predictions_csv"))
)

# 11️⃣ Save metrics for the dashboard (Windows-safe)
metrics_dir = os.path.join(out_dir, "metrics_csv")
os.makedirs(metrics_dir, exist_ok=True)
with open(os.path.join(metrics_dir, "metrics.csv"), "w", newline="") as f:
    f.write("accuracy,f1,roc_auc\n")
    f.write(f"{accuracy:.6f},{f1:.6f},{roc_auc:.6f}\n")

print(f"\n✅ Saved predictions to: {os.path.join(out_dir, 'predictions_csv')}")
print(f"✅ Saved metrics to:     {os.path.join(out_dir, 'metrics_csv', 'metrics.csv')}")