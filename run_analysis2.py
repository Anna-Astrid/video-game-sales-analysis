# ================================================================
# 视频游戏销量数据分析 - 修正版（无数据泄露 + 交叉验证）
# 适用：课程论文《大数据与商业智能》
# 运行：与 vgsales.csv 同目录，python run_analysis_advanced.py
# ================================================================

# %% 1. 导入依赖
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import cross_val_score, train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

# 中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
os.makedirs('outputs_advanced', exist_ok=True)

print("✅ 环境准备完成，开始高级分析...\n")

# %% 2. 加载与清洗（与之前一致）
df = pd.read_csv('vgsales.csv')
print("="*60)
print("【原始数据概况】")
print("="*60)
print(f"行数: {df.shape[0]}, 列数: {df.shape[1]}")
print(f"缺失值:\n{df.isnull().sum()}")

# 清洗
df['Year'] = df['Year'].fillna(df['Year'].median())
df['Publisher'] = df['Publisher'].fillna('Unknown')
df['Year'] = df['Year'].astype(int)
df = df.drop_duplicates()
print("\n✅ 清洗完成，缺失值已处理。")

# %% 3. 特征工程（无数据泄露版本）
print("\n" + "="*60)
print("【特征工程（仅使用游戏属性，不含区域销量）】")
print("="*60)

# 只选取属性特征，不包含任何销量字段（NA_Sales, EU_Sales, JP_Sales, Other_Sales, Global_Sales）
# 我们预测 Global_Sales，但特征中不包含任何销售数据（避免数据泄露）
df_feat = df[['Year', 'Platform', 'Genre', 'Publisher', 'Name']].copy()

# ---- 构造新特征 ----
# 1. 是否续作（名称末尾有数字）
df_feat['Is_Sequel'] = df_feat['Name'].str.contains(r'\d+$', regex=True).astype(int)

# 2. 游戏名称长度
df_feat['Name_Length'] = df_feat['Name'].str.len()

# 3. 年代分组（将年份分为几个时期）
bins = [1979, 1990, 2000, 2005, 2010, 2017]
labels = ['80s', '90s', '00-05', '06-10', '11-16']
df_feat['Era'] = pd.cut(df_feat['Year'], bins=bins, labels=labels, right=False)

# 4. 平台世代（粗略划分，可选）
handheld = ['DS', '3DS', 'PSP', 'PS Vita', 'GB', 'GBA']
home = ['PS', 'PS2', 'PS3', 'PS4', 'X360', 'XB', 'XOne', 'Wii', 'WiiU', 'GC', 'N64', 'SNES', 'NES']
df_feat['Is_Handheld'] = df_feat['Platform'].isin(handheld).astype(int)

# 删除原 Name（不参与编码）
df_feat = df_feat.drop('Name', axis=1)

# ---- 编码分类变量 ----
le_platform = LabelEncoder()
le_genre = LabelEncoder()
le_publisher = LabelEncoder()
le_era = LabelEncoder()

df_feat['Platform_Enc'] = le_platform.fit_transform(df_feat['Platform'])
df_feat['Genre_Enc'] = le_genre.fit_transform(df_feat['Genre'])
df_feat['Publisher_Enc'] = le_publisher.fit_transform(df_feat['Publisher'])
df_feat['Era_Enc'] = le_era.fit_transform(df_feat['Era'])

# 删除原始文本列
df_feat = df_feat.drop(['Platform', 'Genre', 'Publisher', 'Era'], axis=1)

# 目标变量 y
y = df['Global_Sales']

print(f"✅ 最终特征数: {df_feat.shape[1]}")
print(f"特征列表: {df_feat.columns.tolist()}\n")

# %% 4. 描述性统计与探索性图表（使用原始 df 绘图，不影响建模）
# 保留之前的 EDA 图表，但调整部分

# ---- 4.1 单变量图（与之前类似，但略精简） ----
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
df['Platform'].value_counts().head(10).plot.bar(ax=axes[0,0], color='steelblue')
axes[0,0].set_title('Top 10 平台')
df['Genre'].value_counts().plot.bar(ax=axes[0,1], color='coral')
axes[0,1].set_title('品类分布')
df['Year'].value_counts().sort_index().plot.bar(ax=axes[0,2], color='lightgreen')
axes[0,2].set_title('年份分布')
df['Global_Sales'].hist(bins=50, ax=axes[1,0], color='steelblue', edgecolor='black')
axes[1,0].set_title('全球销量直方图')
df.boxplot(column='Global_Sales', ax=axes[1,1])
axes[1,1].set_title('全球销量箱线图')
df[['NA_Sales','EU_Sales','JP_Sales','Other_Sales']].sum().plot.bar(ax=axes[1,2], color=['#1f77b4','#ff7f0e','#2ca02c','#d62728'])
axes[1,2].set_title('各地区总销量')
plt.tight_layout()
plt.savefig('outputs_advanced/fig1_eda_univariate.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ 图1（单变量EDA）已保存")

# ---- 4.2 交叉分析图（多变量） ----
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
df.groupby('Platform')['Global_Sales'].mean().sort_values(ascending=False).head(10).plot.barh(ax=axes[0,0], color='teal')
axes[0,0].set_title('各平台平均销量')
df.groupby('Genre')['Global_Sales'].mean().sort_values(ascending=False).plot.barh(ax=axes[0,1], color='coral')
axes[0,1].set_title('各品类平均销量')
df.groupby('Publisher')['Global_Sales'].mean().sort_values(ascending=False).head(15).plot.barh(ax=axes[1,0], color='purple')
axes[1,0].set_title('发行商平均销量 (Top 15)')
df.groupby('Year')['Global_Sales'].sum().plot(ax=axes[1,1], marker='o', color='darkblue')
axes[1,1].set_title('年度总销量趋势')
axes[1,1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs_advanced/fig2_eda_multivariate.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ 图2（多变量EDA）已保存")

# %% 5. 模型训练：使用5折交叉验证（解决过拟合评估）
print("\n" + "="*60)
print("【5折交叉验证模型对比（无数据泄露）】")
print("="*60)

X = df_feat.values  # 全部特征
y = y.values

# 标准化（只对数值特征标准化，分类已编码）
# 为了演示，先简单标准化全部特征（实际项目中可按需）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 定义模型
models = {
    '线性回归': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=0.01),
    '决策树': DecisionTreeRegressor(max_depth=10, random_state=42),
    '随机森林': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=4),
    '梯度提升': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, n_jobs=4)
}

cv_results = []
for name, model in models.items():
    # 交叉验证（返回R²数组）
    scores = cross_val_score(model, X_scaled, y, cv=5, scoring='r2')
    mean_r2 = scores.mean()
    std_r2 = scores.std()
    cv_results.append({
        '模型': name,
        '平均 R²': round(mean_r2, 4),
        '标准差': round(std_r2, 4)
    })
    print(f"{name:10} | 平均 R² = {mean_r2:.4f} (±{std_r2:.4f})")

cv_df = pd.DataFrame(cv_results)
print("\n📊 交叉验证汇总表:")
print(cv_df.to_string(index=False))

# 选出最优模型（这里以XGBoost为候选，也可根据平均R²选择）
best_model_name = cv_df.loc[cv_df['平均 R²'].idxmax(), '模型']
print(f"\n✅ 最佳模型（按平均R²）: {best_model_name}")

# %% 6. 对最优模型进行调参（这里以XGBoost为例）
print("\n" + "="*60)
print("【XGBoost 调参优化（使用GridSearchCV）】")
print("="*60)

# 使用训练/测试拆分来做调参，并报告测试集结果（为了公平，我们拆分一次）
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [3, 5],
    'learning_rate': [0.05, 0.1]
}
xgb_base = XGBRegressor(random_state=42, n_jobs=4)
grid_search = GridSearchCV(xgb_base, param_grid, cv=3, scoring='r2', n_jobs=4)
grid_search.fit(X_train, y_train)

print(f"✅ 最佳参数: {grid_search.best_params_}")
best_xgb = grid_search.best_estimator_
y_pred = best_xgb.predict(X_test)
test_r2 = r2_score(y_test, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)
test_mape = mean_absolute_percentage_error(y_test, y_pred) * 100

print(f"调参后 XGBoost 测试集表现:")
print(f"  R²   = {test_r2:.4f}")
print(f"  RMSE = {test_rmse:.4f} (百万份)")
print(f"  MAE  = {test_mae:.4f} (百万份)")
print(f"  MAPE = {test_mape:.2f}%")

# %% 7. 特征重要性分析（基于调参后的XGBoost）
print("\n" + "="*60)
print("【特征重要性（商业洞察）】")
print("="*60)
importance = best_xgb.feature_importances_
feat_names = df_feat.columns
imp_df = pd.DataFrame({'特征': feat_names, '重要性': importance}).sort_values('重要性', ascending=False)
print(imp_df.to_string(index=False))

# 绘图
plt.figure(figsize=(10, 6))
plt.barh(imp_df['特征'][:10], imp_df['重要性'][:10], color='steelblue')
plt.xlabel('重要性分数')
plt.title('XGBoost 特征重要性 (Top 10)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('outputs_advanced/fig3_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ 图3（特征重要性）已保存")

# %% 8. 区域市场差异分析（使用原始df绘制，不依赖模型）
print("\n" + "="*60)
print("【区域市场品类偏好分析】")
print("="*60)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
regions = ['NA_Sales', 'EU_Sales', 'JP_Sales']
region_names = ['北美市场', '欧洲市场', '日本市场']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

for i, (region, name) in enumerate(zip(regions, region_names)):
    genre_region = df.groupby('Genre')[region].sum().sort_values(ascending=False).head(8)
    axes[i].barh(genre_region.index, genre_region.values, color=colors[i])
    axes[i].set_title(f'{name} 品类销量排名')
    axes[i].set_xlabel('销量 (百万份)')
plt.tight_layout()
plt.savefig('outputs_advanced/fig4_regional_genre.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ 图4（区域品类偏好）已保存")

# 发行商市场份额饼图
publisher_share = df.groupby('Publisher')['Global_Sales'].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(10, 8))
plt.pie(publisher_share, labels=publisher_share.index, autopct='%1.1f%%', startangle=90)
plt.title('Top 10 发行商全球市场份额')
plt.tight_layout()
plt.savefig('outputs_advanced/fig5_publisher_market_share.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ 图5（发行商份额）已保存")

# %% 9. 额外商业洞察：畅销游戏特征总结
print("\n" + "="*60)
print("【畅销游戏（销量前5%）特征总结】")
print("="*60)
top_games = df.nlargest(int(len(df)*0.05), 'Global_Sales')
print(f"销量前5%的游戏数量: {len(top_games)}")
print("\n最常出现的平台:")
print(top_games['Platform'].value_counts().head(3))
print("\n最常出现的品类:")
print(top_games['Genre'].value_counts().head(3))
print("\n最常出现的发行商:")
print(top_games['Publisher'].value_counts().head(3))
print(f"\n平均发行年份: {top_games['Year'].mean():.1f}")

# %% 10. 最终总结
print("\n" + "="*60)
print("🎉 所有高级分析执行完毕！")
print("📁 输出图表保存在 outputs_advanced 文件夹中。")
print("📋 交叉验证表格和特征重要性可复制到论文。")
print("="*60)