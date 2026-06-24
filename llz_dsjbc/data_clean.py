import os
os.environ["JAVA_HOME"] = "D:\\Java\\jdk17"
os.environ["SPARK_LOCAL_DIRS"] = "D:\\works\\llz_dsjbc\\spark_tmp"

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, year, month, quarter, lag, mean, lit, coalesce
from pyspark.sql.window import Window
import pandas as pd

# 创建Spark会话
spark = SparkSession.builder \
    .master("local[*]") \
    .appName("AmazonStockClean") \
    .config("spark.local.dir", "D:\\works\\llz_dsjbc\\spark_tmp") \
    .config("spark.sql.adaptive.enabled", "false") \
    .getOrCreate()

# 读取CSV文件
df_raw = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .csv("Amazon.csv")

print("====原始数据前10行====")
df_raw.show(10)

# 缺失值填充
window_all = Window.partitionBy(lit(1))
fill_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
for c in fill_cols:
    avg_col = mean(col(c)).over(window_all)
    df_raw = df_raw.withColumn(c, coalesce(col(c), avg_col))

# 过滤异常数据
df_filter = df_raw.filter((col("Volume") > 0) & (col("Open") > 0) & (col("Close") > 0))

# 衍生时间特征
df_time = df_filter \
    .withColumn("Year", year(col("Date"))) \
    .withColumn("Month", month(col("Date"))) \
    .withColumn("Quarter", quarter(col("Date")))

# 窗口金融特征
win_order = Window.partitionBy(lit(1)).orderBy("Date")
win_5day = Window.partitionBy(lit(1)).orderBy("Date").rowsBetween(-4, 0)

df_feature = df_time \
    .withColumn("prev_close", lag("Adj Close", 1).over(win_order)) \
    .withColumn("change_rate", (col("Adj Close") - col("prev_close")) / col("prev_close")) \
    .withColumn("ma5", mean("Adj Close").over(win_5day))

# 预览数据
print("====清洗+特征后数据====")
df_feature.select("Date","Year","Quarter","Adj Close","Volume","change_rate","ma5").show(15)

pdf = df_feature.toPandas()
pdf.to_parquet(r"D:\works\llz_dsjbc\stock_clean.parquet", engine="pyarrow")
print("数据清洗完成，已保存至 stock_clean.parquet")

spark.stop()