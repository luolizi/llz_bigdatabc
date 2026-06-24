import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import LambdaCallback

# 1 Spark读取数据
spark = SparkSession.builder.master("local[*]").appName("StockLSTM").getOrCreate()
df_spark = spark.read.parquet("D:\\works\\llz_dsjbc\\stock_clean.parquet")
df = df_spark.orderBy("Date").toPandas()
spark.stop()

# 2 数据归一化
scaler = MinMaxScaler(feature_range=(0,1))
close_data = df["Adj Close"].values.reshape(-1,1)
scaled = scaler.fit_transform(close_data)

# 3 构造时序样本
time_step = 30
X, y = [], []
for i in range(time_step, len(scaled)):
    X.append(scaled[i-time_step:i,0])
    y.append(scaled[i,0])
X, y = np.array(X), np.array(y)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# 4 划分训练集、测试集
split = int(len(X)*0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split].reshape(-1,1), y[split:].reshape(-1,1)

# 5 搭建LSTM模型
model = Sequential()
model.add(LSTM(units=64, return_sequences=True, input_shape=(X_train.shape[1],1)))
model.add(Dropout(0.2))
model.add(LSTM(units=32, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(16))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mean_squared_error")

def print_loss_log(epoch, logs):
    train_loss = logs.get("loss")
    val_loss = logs.get("val_loss")
    print(f"Epoch {epoch+1:2d} | 训练损失: {train_loss:.6f} | 验证损失: {val_loss:.6f}")
loss_callback = LambdaCallback(on_epoch_end=print_loss_log)

print("====开始训练LSTM模型====")
history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_test,y_test),
    callbacks=[loss_callback],
    verbose=0
)

# 6 预测+反归一化
train_pred = model.predict(X_train, verbose=0)
test_pred = model.predict(X_test, verbose=0)
train_pred = scaler.inverse_transform(train_pred)
test_pred = scaler.inverse_transform(test_pred)
y_train_real = scaler.inverse_transform(y_train)
y_test_real = scaler.inverse_transform(y_test)

# 7 评估指标格式化输出
from sklearn.metrics import mean_absolute_error, mean_squared_error
mae = mean_absolute_error(y_test_real, test_pred)
rmse = np.sqrt(mean_squared_error(y_test_real, test_pred))
print(f"\n====模型最终评估指标====")
print(f"平均绝对误差MAE: {mae:.4f}")
print(f"均方根误差RMSE: {rmse:.4f}")

# 保存文件
import pickle
with open("D:/works/llz_dsjbc/train_history.pkl","wb") as f:
    pickle.dump(history.history, f)
with open("D:/works/llz_dsjbc/predict_result.pkl","wb") as f:
    pickle.dump([y_test_real, test_pred], f)
with open("D:/works/llz_dsjbc/original_price.pkl","wb") as f:
    pickle.dump(df, f)

print("\n模型训练完成，结果已保存用于可视化")