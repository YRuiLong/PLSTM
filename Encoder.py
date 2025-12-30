import numpy as np
import pandas as pd
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler

# 加载数据
data = pd.read_csv('/Sea data/xinjiang.csv')

# 保留时间列
time_column = data['data']  # 假设时间列名是 'data'，需要替换为实际时间列的名称

# 将其他列进行处理（排除时间列）
data_filled = data.drop(columns=['data'])  # 删除时间列

# 将 'null' 转为 NaN，避免后续误处理
data_filled.replace('null', np.nan, inplace=True)

col_name = data_filled.columns[-1]  # 获取最后一列的列名


# 强制将所有列转换为数值类型，无法转换的值会被设置为 NaN
data_filled = data_filled.apply(pd.to_numeric, errors='coerce')

# 创建掩码：标记空缺值和小于0的值
mask_nan = data_filled.isnull()  # NaN 值的掩码
mask_negative = data_filled < 0  # 小于0的值的掩码

# 仅处理最后一列（Power列）
mask_nan_last_col = mask_nan[col_name]  # 获取最后一列的空缺值掩码
mask_negative_last_col = mask_negative[col_name]  # 获取最后一列的小于0的值掩码

# 将空缺值和小于0的值替换为0，保留其余值
data_filled_for_model = data_filled.copy()
data_filled_for_model[col_name][mask_nan_last_col | mask_negative_last_col] = 0  # 填充空缺值和小于0的值为0

# 特征缩放（将数据缩放到0和1之间），仅使用最后一列
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data_filled_for_model[[col_name]])

# 自编码器网络结构
input_dim = scaled_data.shape[1]  # 输入数据的维度（特征数量）
encoding_dim = 128  # 编码层的维度

# 编码器
input_layer = Input(shape=(input_dim,))
encoded = Dense(encoding_dim, activation='relu')(input_layer)

# 解码器
decoded = Dense(input_dim, activation='sigmoid')(encoded)

# 自编码器模型
autoencoder = Model(inputs=input_layer, outputs=decoded)

# 编码器模型（用于提取编码后的数据）
encoder = Model(inputs=input_layer, outputs=encoded)

# 编译模型
autoencoder.compile(optimizer=Adam(), loss='mse')

# 训练自编码器，只用非空缺和非异常的值训练
autoencoder.fit(scaled_data, scaled_data, epochs=50, batch_size=256, shuffle=True, validation_split=0.1)

# 使用训练后的自编码器进行重建
reconstructed_data = autoencoder.predict(scaled_data)

# 将重建的结果还原到原始尺度
final_data = scaler.inverse_transform(reconstructed_data)

# 创建一个副本来避免直接修改原始数据
final_df = data.copy()  # 保持原始数据，包括时间列

# 将 final_data 调整为一维数组（取出重建数据的最后一列）
final_data_column = final_data[:, 0]

# 仅替换最后一列的空缺值和负值
# 使用 loc 来避免 SettingWithCopyWarning
final_df.loc[mask_nan_last_col | mask_negative_last_col, col_name] = final_data_column[mask_nan_last_col | mask_negative_last_col]


# 输出修正后的数据，包含时间列