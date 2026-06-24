from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .master("local[*]") \
    .appName("AmazonStockAnalysis") \
    .getOrCreate()

# 读取清洗好的parquet数据
df = spark.read.parquet("D:\\works\\llz_dsjbc\\stock_clean.parquet")
# 注册临时表，支持SQL查询
df.createOrReplaceTempView("stock")

print("=========1. 按年度统计：均价、总成交量、平均涨跌幅========")
sql_year = """
SELECT Year,
       ROUND(AVG(`Adj Close`),2) AS avg_price,
       SUM(Volume) AS total_volume,
       ROUND(AVG(change_rate)*100,4) AS avg_change_pct
FROM stock
GROUP BY Year
ORDER BY Year;
"""
spark.sql(sql_year).show()

print("\n=========2. 按季度统计最高最低价========")
sql_quarter = """
SELECT Year,Quarter,
       ROUND(MAX(High),2) AS max_price,
       ROUND(MIN(Low),2) AS min_price,
       ROUND(AVG(`Adj Close`),2) AS quarter_avg
FROM stock
GROUP BY Year,Quarter
ORDER BY Year,Quarter;
"""
spark.sql(sql_quarter).show(20)

print("\n=========3. 波动最大的10个月份（涨跌幅绝对值排序）========")
sql_vol = """
SELECT Year,Month,
       ROUND(ABS(change_rate)*100,4) AS abs_change_pct,
       `Adj Close`,Volume
FROM stock
ORDER BY abs_change_pct DESC
LIMIT 10;
"""
spark.sql(sql_vol).show()

spark.stop()