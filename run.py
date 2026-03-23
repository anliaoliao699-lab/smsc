import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, LSTM, Input, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import gc
import os
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
import random
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)
os.environ['PYTHONHASHSEED'] = '42'

def load_data(file_path='cleaned_data.csv'):
    """
    加载清理后的数据
    """
    print("正在加载数据...")
    df = pd.read_csv(file_path)
    print(f"数据加载完成，共 {df.shape[0]} 行，{df.shape[1]} 列")
    return df

def preprocess_data(df, target_cols=['location', 'device_used', 'payment_channel']):
    """
    数据预处理：目标编码和特征提取
    """
    print("正在预处理数据...")
    
    # 检查目标列是否存在
    missing_cols = [col for col in target_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"目标列 {missing_cols} 不存在于数据集中")
    
    # 1. 目标编码
    label_encoders = {}
    encoded_targets = {}
    
    for col in target_cols:
        le = LabelEncoder()
        encoded_targets[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"'{col}' 类别数量: {len(le.classes_)}")
    
    # 2. 特征提取（去除目标列）
    feature_cols = [col for col in df.columns if col not in target_cols]
    
    # 3. 处理特征
    X = df[feature_cols].copy()
    
    # 处理无穷和NaN值
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    # 转换为数值型
    for col in X.columns:
        if X[col].dtype == 'object':
            try:
                X[col] = pd.to_numeric(X[col])
            except:
                # 如果无法转换为数值，则删除该列
                X = X.drop(columns=[col])
                print(f"删除了非数值列 '{col}'")
    
    print(f"特征数量: {X.shape[1]}")
    
    return X, encoded_targets, label_encoders

def train_random_forest(X_train, y_train_dict, target_cols, n_estimators=30, max_depth=8):
    """
    训练随机森林分类器（每个目标字段一个模型）
    """
    print("\n训练随机森林分类器...")
    rf_models = {}
    
    for col in target_cols:
        print(f"训练 '{col}' 的随机森林模型")
        # 减少树的数量和深度以节省内存
        rf = RandomForestClassifier(
            n_estimators=n_estimators, 
            max_depth=max_depth,
            min_samples_split=50,  # 增加最小分割样本数，减少树的复杂度
            min_samples_leaf=20,   # 增加叶节点最小样本数
            max_features='sqrt',   # 使用特征的平方根数量
            n_jobs=1,              # 避免并行处理导致的内存问题
            random_state=42
        )
        # 使用小批量训练来减少内存占用
        chunk_size = 500000  # 根据可用内存调整
        n_chunks = (len(X_train) + chunk_size - 1) // chunk_size
        
        if n_chunks > 1:
            # 如果训练集很大，使用小批量训练
            for i in range(n_chunks):
                start_idx = i * chunk_size
                end_idx = min(start_idx + chunk_size, len(X_train))
                print(f"  训练批次 {i+1}/{n_chunks}...")
                
                X_chunk = X_train.iloc[start_idx:end_idx]
                y_chunk = y_train_dict[col][start_idx:end_idx]
                
                if i == 0:
                    rf.fit(X_chunk, y_chunk)
                else:
                    # 在现有模型上继续训练
                    rf.n_estimators += n_estimators // n_chunks
                    rf.fit(X_chunk, y_chunk)
                
                # 手动清理内存
                del X_chunk, y_chunk
                gc.collect()
        else:
            # 如果训练集较小，直接训练
            rf.fit(X_train, y_train_dict[col])
        
        rf_models[col] = rf
        
    return rf_models

def evaluate_random_forest(rf_models, X_test, y_test_dict, target_cols, label_encoders):
    """
    评估随机森林模型性能
    """
    print("\n随机森林模型评估结果:")
    
    results = {}
    
    for col in target_cols:
        # 分批预测以减少内存使用
        chunk_size = 200000  # 根据可用内存调整
        n_chunks = (len(X_test) + chunk_size - 1) // chunk_size
        all_preds = []
        
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min(start_idx + chunk_size, len(X_test))
            print(f"  预测批次 {i+1}/{n_chunks} for {col}...")
            
            X_chunk = X_test.iloc[start_idx:end_idx]
            chunk_preds = rf_models[col].predict(X_chunk)
            all_preds.extend(chunk_preds)
            
            # 手动清理内存
            del X_chunk, chunk_preds
            gc.collect()
        
        y_pred = np.array(all_preds)
        
        accuracy = accuracy_score(y_test_dict[col], y_pred)
        f1 = f1_score(y_test_dict[col], y_pred, average='weighted')
        
        # 使用简化的分类报告来节省内存
        report = classification_report(
            y_test_dict[col], 
            y_pred, 
            target_names=label_encoders[col].classes_, 
            zero_division=0,
            output_dict=True  # 返回字典而不是字符串
        )
        
        results[col] = {
            'accuracy': accuracy,
            'f1_score': f1,
            'report': report,
            'predictions': y_pred
        }
        
        print(f"\n--- {col} 评估结果 ---")
        print(f"准确率: {accuracy:.4f}")
        print(f"F1分数: {f1:.4f}")
        
        # 打印简化版分类报告
        print("分类报告摘要:")
        for class_name in label_encoders[col].classes_:
            if class_name in report:
                class_metrics = report[class_name]
                print(f"  {class_name}: 精确率={class_metrics['precision']:.3f}, 召回率={class_metrics['recall']:.3f}")
        
        # 计算前5个最重要特征，更安全的方式
        try:
            if hasattr(rf_models[col], 'feature_importances_'):
                # 获取特征名称
                feature_names = X_test.columns.tolist()
                
                # 获取特征重要性，但避免创建额外的大数组
                importances = rf_models[col].feature_importances_
                
                # 找出前5个最重要特征的索引
                top_indices = np.argsort(importances)[-5:][::-1]
                
                print("\n前5个重要特征:")
                for i in top_indices:
                    print(f"  {feature_names[i]}: {importances[i]:.6f}")
                
                # 不保存特征重要性到结果字典，以节省内存
        except Exception as e:
            print(f"警告: 计算特征重要性时出错: {str(e)}")
            print("跳过特征重要性分析...")
        
    return results

def prepare_lstm_data(X, y_dict, seq_length=5):
    """
    准备LSTM模型的序列数据
    """
    X_array = X.values
    n_samples = len(X) - seq_length + 1
    n_features = X.shape[1]
    
    # 创建输出数组
    X_sequences = np.zeros((n_samples, seq_length, n_features), dtype=np.float32)
    y_sequences = {k: np.zeros(n_samples, dtype=np.int32) for k in y_dict.keys()}
    
    # 填充序列数据
    for i in range(n_samples):
        X_sequences[i] = X_array[i:i+seq_length]
        for k in y_dict.keys():
            y_sequences[k][i] = y_dict[k][i+seq_length-1]
    
    return X_sequences, y_sequences

def train_lstm_model(X_train, y_train_dict, X_test, y_test_dict, target_cols, epochs=8, batch_size=512):
    """
    训练LSTM模型，使用小批量训练以减少内存使用
    修复了EarlyStopping回调的问题
    """
    # 获取每个目标变量的输出维度
    output_dims = {}
    for col in target_cols:
        output_dims[col] = len(np.unique(y_train_dict[col]))
    
    # 定义序列长度
    seq_length = 5  # 减少序列长度以节省内存
    print(f"\n准备LSTM训练, 序列长度={seq_length}, 批次大小={batch_size}")
    
    # 构建LSTM模型
    print("\n构建LSTM多输出分类模型...")
    
    # 共享输入层
    inputs = Input(shape=(seq_length, X_train.shape[1]))
    
    # 共享LSTM层
    x = LSTM(48, return_sequences=True)(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    
    x = LSTM(24)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    
    # 共享全连接层
    shared_dense = Dense(24, activation='relu')(x)
    shared_dense = BatchNormalization()(shared_dense)
    shared_dense = Dropout(0.2)(shared_dense)
    
    # 每个目标的单独输出头
    outputs = []
    output_names = []
    
    for target_name, dim in output_dims.items():
        output_layer = Dense(16, activation='relu')(shared_dense)
        output_layer = Dense(dim, activation='softmax', name=target_name)(output_layer)
        outputs.append(output_layer)
        output_names.append(target_name)
    
    # 创建模型
    model = Model(inputs=inputs, outputs=outputs)
    
    # 编译模型（每个输出一个损失函数）
    losses = {name: 'sparse_categorical_crossentropy' for name in output_names}
    metrics = {name: ['accuracy'] for name in output_names}
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=losses,
        metrics=metrics
    )
    
    print(model.summary())
    
    # 分批处理数据
    # 使用小批量进行训练，减少内存占用
    chunk_size = 200000  # 根据可用内存调整
    n_train_chunks = (len(X_train) - seq_length + 1 + chunk_size - 1) // chunk_size
    
    print(f"\n开始训练LSTM模型... 数据将分为 {n_train_chunks} 个块处理")
    
    # 不再使用早停策略的方式，转而实现更简单的方式
    best_loss = float('inf')
    patience = 2  # 早停耐心
    wait = 0
    
    # 手动训练循环
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        epoch_loss = 0
        batch_count = 0
        
        # 循环处理每个数据块
        for chunk_idx in range(n_train_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size + seq_length - 1, len(X_train))
            
            print(f"  处理数据块 {chunk_idx+1}/{n_train_chunks}...")
            
            # 准备当前块的序列数据
            X_chunk = X_train.iloc[start_idx:end_idx]
            y_chunk = {col: y_train_dict[col][start_idx:end_idx] for col in target_cols}
            
            X_seq, y_seq = prepare_lstm_data(X_chunk, y_chunk, seq_length)
            
            # 训练模型
            history = model.fit(
                X_seq, y_seq,
                batch_size=batch_size,
                epochs=1,
                verbose=1
            )
            
            # 更新epoch损失
            if isinstance(history.history['loss'], list):
                epoch_loss += history.history['loss'][0] * len(X_seq)
            batch_count += len(X_seq)
            
            # 清理内存
            del X_chunk, y_chunk, X_seq, y_seq
            gc.collect()
            tf.keras.backend.clear_session()
        
        # 计算整个epoch的平均损失
        epoch_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"Epoch {epoch+1}/{epochs} 完成, 平均损失: {epoch_loss:.4f}")
        
        # 早停检查 - 修复的早停逻辑
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"提前停止训练! 连续 {patience} 个epoch没有改善。")
                break
    
    return model

def evaluate_lstm_model(model, X_test, y_test_dict, target_cols, label_encoders, seq_length=5, batch_size=512):
    """
    评估LSTM模型性能
    """
    print("\nLSTM模型评估结果:")
    
    # 分批处理测试数据
    chunk_size = 200000  # 根据可用内存调整
    n_test_chunks = (len(X_test) - seq_length + 1 + chunk_size - 1) // chunk_size
    
    # 收集所有预测结果
    all_preds = {col: [] for col in target_cols}
    all_true = {col: [] for col in target_cols}
    
    for chunk_idx in range(n_test_chunks):
        start_idx = chunk_idx * chunk_size
        end_idx = min(start_idx + chunk_size + seq_length - 1, len(X_test))
        
        print(f"  评估数据块 {chunk_idx+1}/{n_test_chunks}...")
        
        # 准备当前块的序列数据
        X_chunk = X_test.iloc[start_idx:end_idx]
        y_chunk = {col: y_test_dict[col][start_idx:end_idx] for col in target_cols}
        
        X_seq, y_seq = prepare_lstm_data(X_chunk, y_chunk, seq_length)
        
        # 预测
        if len(X_seq) > 0:
            y_pred_batch = model.predict(X_seq, batch_size=batch_size, verbose=0)
            
            # 处理每个目标的预测结果
            for i, col in enumerate(target_cols):
                if isinstance(y_pred_batch, list):
                    batch_preds = np.argmax(y_pred_batch[i], axis=1)
                else:
                    batch_preds = np.argmax(y_pred_batch, axis=1)
                
                # 存储预测和真实标签
                all_preds[col].extend(batch_preds)
                all_true[col].extend(y_seq[col])
        
        # 清理内存
        del X_chunk, y_chunk, X_seq, y_seq
        gc.collect()
        tf.keras.backend.clear_session()
    
    # 计算评估指标
    results = {}
    
    for col in target_cols:
        y_true = np.array(all_true[col])
        y_pred = np.array(all_preds[col])
        
        if len(y_true) > 0 and len(y_pred) > 0:
            accuracy = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='weighted')
            
            # 使用简化的分类报告以节省内存
            report = classification_report(
                y_true, y_pred,
                target_names=label_encoders[col].classes_,
                zero_division=0,
                output_dict=True
            )
            
            results[col] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'report': report,
                'predictions': y_pred
            }
            
            print(f"\n--- {col} 评估结果 ---")
            print(f"准确率: {accuracy:.4f}")
            print(f"F1分数: {f1:.4f}")
            
            # 打印简化版分类报告
            print("分类报告摘要:")
            for class_name in label_encoders[col].classes_:
                if class_name in report:
                    class_metrics = report[class_name]
                    print(f"  {class_name}: 精确率={class_metrics['precision']:.3f}, 召回率={class_metrics['recall']:.3f}")
        else:
            print(f"\n警告: {col} 没有足够的预测结果进行评估")
            results[col] = {
                'accuracy': 0,
                'f1_score': 0,
                'report': {},
                'predictions': np.array([])
            }
    
    return results

def visualize_results(rf_results, lstm_results, target_cols):
    """
    可视化比较两种模型的性能（使用更少的图表）
    """
    print("\n可视化模型比较结果...")
    
    # 准备数据
    plt.figure(figsize=(12, 8))
    
    # 准备条形图数据
    x = np.arange(len(target_cols))
    width = 0.35
    
    rf_acc = [rf_results[col]['accuracy'] for col in target_cols]
    lstm_acc = [lstm_results[col]['accuracy'] for col in target_cols]
    
    rf_f1 = [rf_results[col]['f1_score'] for col in target_cols]
    lstm_f1 = [lstm_results[col]['f1_score'] for col in target_cols]
    
    # 绘制组合条形图
    plt.subplot(2, 1, 1)
    plt.bar(x - width/2, rf_acc, width, label='随机森林', color='skyblue')
    plt.bar(x + width/2, lstm_acc, width, label='LSTM', color='salmon')
    plt.ylabel('准确率')
    plt.title('模型准确率比较')
    plt.xticks(x, target_cols)
    plt.legend()
    plt.ylim(0, 1)
    
    plt.subplot(2, 1, 2)
    plt.bar(x - width/2, rf_f1, width, label='随机森林', color='skyblue')
    plt.bar(x + width/2, lstm_f1, width, label='LSTM', color='salmon')
    plt.ylabel('F1分数')
    plt.title('模型F1分数比较')
    plt.xticks(x, target_cols)
    plt.legend()
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('C:/Users/24191/Desktop/smsc/model_comparison.png')
    plt.show()

def save_results(rf_results, lstm_results, target_cols, save_path='C:/Users/24191/Desktop/smsc/results.csv'):
    """
    保存模型评估结果到CSV
    """
    print(f"\n保存模型评估结果到 {save_path}")
    results_data = []
    
    for col in target_cols:
        results_data.append({
            '目标字段': col,
            '随机森林_准确率': rf_results[col]['accuracy'],
            '随机森林_F1分数': rf_results[col]['f1_score'],
            'LSTM_准确率': lstm_results[col]['accuracy'],
            'LSTM_F1分数': lstm_results[col]['f1_score'],
            '最佳模型': '随机森林' if rf_results[col]['accuracy'] > lstm_results[col]['accuracy'] else 'LSTM'
        })
    
    results_df = pd.DataFrame(results_data)
    results_df.to_csv(save_path, index=False, encoding='utf-8-sig')
    
    print("结果已保存")

def main():
    # 1. 加载数据
    df = load_data()
    
    # 2. 数据预处理和特征提取
    target_cols = ['location', 'device_used', 'payment_channel']
    X, encoded_targets, label_encoders = preprocess_data(df, target_cols)
    
    # 3. 数据集分割
    print("\n分割数据集...")
    indices = np.arange(len(X))
    train_indices, test_indices = train_test_split(indices, test_size=0.2, random_state=42)
    
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    
    y_train_dict = {}
    y_test_dict = {}
    for col in target_cols:
        y_train_dict[col] = encoded_targets[col][train_indices]
        y_test_dict[col] = encoded_targets[col][test_indices]
    
    print(f"训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}")
    
    # 清理不再需要的内存
    del encoded_targets
    gc.collect()
    
    # 4. 训练和评估随机森林模型
    rf_models = train_random_forest(X_train, y_train_dict, target_cols)
    rf_results = evaluate_random_forest(rf_models, X_test, y_test_dict, target_cols, label_encoders)
    
    # 清理不再需要的内存
    del rf_models
    gc.collect()
    
    # 5. 训练LSTM模型 - 使用修复后的函数
    lstm_model = train_lstm_model(
        X_train, y_train_dict, 
        X_test, y_test_dict, 
        target_cols, 
        epochs=6,
        batch_size=512
    )
    
    # 6. 评估LSTM模型
    lstm_results = evaluate_lstm_model(
        lstm_model, X_test, y_test_dict, 
        target_cols, label_encoders
    )
    
    # 7. 可视化比较结果
    visualize_results(rf_results, lstm_results, target_cols)
    
    # 8. 保存结果到CSV
    save_results(rf_results, lstm_results, target_cols)
    
    # 9. 保存模型
    try:
        model_save_path = 'C:/Users/24191/Desktop/smsc/lstm_model'
        print(f"\n保存LSTM模型到 {model_save_path}")
        lstm_model.save(model_save_path)
        print("模型保存成功")
    except Exception as e:
        print(f"模型保存失败: {str(e)}")
    
    print("\n==== 模型性能总结 ====")
    for col in target_cols:
        print(f"\n{col} 预测:")
        print(f"随机森林准确率: {rf_results[col]['accuracy']:.4f}, F1分数: {rf_results[col]['f1_score']:.4f}")
        print(f"LSTM准确率: {lstm_results[col]['accuracy']:.4f}, F1分数: {lstm_results[col]['f1_score']:.4f}")
        
        winner = "随机森林" if rf_results[col]['accuracy'] > lstm_results[col]['accuracy'] else "LSTM"
        print(f"最佳模型: {winner}")

if __name__ == "__main__":
    main()