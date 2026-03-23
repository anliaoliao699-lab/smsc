import pandas as pd

df = pd.read_csv("C:/Users/24191/Desktop/smsc/cleaned_data.csv")

# 查看所有列名
print("字段总览:")
print(df.columns.tolist())

# 判断哪些列是字符串型（可能是元数据）
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
print("\n可能的元数据字段（字符串型）:")
print(categorical_cols)

# 如果你还保留了某些编码字段（如 one-hot），也可以进一步筛查
