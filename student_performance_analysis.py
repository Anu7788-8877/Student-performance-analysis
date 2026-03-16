import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import os

os.makedirs('/home/claude/plots', exist_ok=True)
np.random.seed(42)

# ── 1. GENERATE SYNTHETIC DATASET ────────────────────────────
# Mimics UCI Student Performance (student-mat.csv)
# 395 students, features: studytime, failures, absences,
# Medu, Fedu, freetime, goout, health, sex, age,
# internet, higher, romantic, activities → target: G3

n = 395

studytime  = np.random.choice([1, 2, 3, 4], n, p=[0.25, 0.45, 0.20, 0.10])
failures   = np.random.choice([0, 1, 2, 3], n, p=[0.67, 0.18, 0.09, 0.06])
absences   = np.random.randint(0, 40, n)
Medu       = np.random.choice([0,1,2,3,4], n, p=[0.05,0.15,0.25,0.30,0.25])
Fedu       = np.random.choice([0,1,2,3,4], n, p=[0.07,0.20,0.28,0.28,0.17])
freetime   = np.random.choice([1,2,3,4,5], n)
goout      = np.random.choice([1,2,3,4,5], n)
health     = np.random.choice([1,2,3,4,5], n)
sex        = np.random.randint(0, 2, n)
age        = np.random.randint(15, 22, n)
internet   = np.random.randint(0, 2, n)
higher     = np.random.choice([0,1], n, p=[0.10, 0.90])
romantic   = np.random.randint(0, 2, n)
activities = np.random.randint(0, 2, n)

# Build G3 with realistic relationships + noise
G3 = (
    2.5 * studytime
    - 2.0 * failures
    - 0.05 * absences
    + 0.6 * Medu
    + 0.4 * Fedu
    - 0.3 * goout
    + 0.2 * internet
    + 1.2 * higher
    + np.random.normal(0, 2.5, n)
    + 8
)
G3 = np.clip(np.round(G3).astype(int), 0, 20)

df = pd.DataFrame({
    'studytime': studytime, 'failures': failures, 'absences': absences,
    'Medu': Medu, 'Fedu': Fedu, 'freetime': freetime, 'goout': goout,
    'health': health, 'sex': sex, 'age': age,
    'internet': internet, 'higher': higher,
    'romantic': romantic, 'activities': activities, 'G3': G3
})

print("Dataset shape:", df.shape)
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())
print("\nBasic statistics (G3):")
print(df['G3'].describe())

# ── 2. EDA ────────────────────────────────────────────────────

sns.set_theme(style="whitegrid", palette="muted")

# 2.1 Grade distribution
fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(df['G3'], bins=21, kde=True, color='steelblue', ax=ax)
ax.set_title('Distribution of Final Grades (G3)', fontsize=14, fontweight='bold')
ax.set_xlabel('Final Grade (0–20)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
plt.tight_layout()
plt.savefig('/home/claude/plots/fig1_grade_distribution.png', dpi=150)
plt.close()
print("Saved fig1")

# 2.2 G3 by Gender
fig, ax = plt.subplots(figsize=(7, 5))
sex_labels = df['sex'].map({0: 'Female', 1: 'Male'})
plot_df = df.copy(); plot_df['Gender'] = sex_labels
sns.boxplot(x='Gender', y='G3', data=plot_df, palette='pastel', ax=ax)
ax.set_title('Final Grade Distribution by Gender', fontsize=14, fontweight='bold')
ax.set_xlabel('Gender', fontsize=12); ax.set_ylabel('Final Grade (G3)', fontsize=12)
plt.tight_layout()
plt.savefig('/home/claude/plots/fig2_grade_by_gender.png', dpi=150)
plt.close()
print("Saved fig2")

# 2.3 Average G3 by Study Time
avg_grade = df.groupby('studytime')['G3'].mean()
avg_grade.index = ['<2 hrs', '2–5 hrs', '5–10 hrs', '>10 hrs']
fig, ax = plt.subplots(figsize=(8, 5))
avg_grade.plot(kind='bar', color='coral', edgecolor='black', ax=ax)
ax.set_title('Average Final Grade by Weekly Study Time', fontsize=14, fontweight='bold')
ax.set_ylabel('Average Grade (G3)', fontsize=12)
ax.set_xlabel('Study Time Category', fontsize=12)
ax.tick_params(axis='x', rotation=0)
for i, v in enumerate(avg_grade):
    ax.text(i, v + 0.1, f'{v:.1f}', ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/fig3_grade_by_studytime.png', dpi=150)
plt.close()
print("Saved fig3")

# 2.4 Correlation Heatmap
corr_cols = ['studytime','failures','absences','Medu','Fedu','freetime','goout','health','G3']
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(df[corr_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f',
            linewidths=0.5, ax=ax)
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/fig4_heatmap.png', dpi=150)
plt.close()
print("Saved fig4")

# 2.5 Scatter plots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].scatter(df['studytime'], df['G3'], alpha=0.4, color='steelblue')
axes[0].set_title('G3 vs Study Time', fontweight='bold')
axes[0].set_xlabel('Study Time (1–4)'); axes[0].set_ylabel('Final Grade (G3)')

axes[1].scatter(df['absences'], df['G3'], alpha=0.4, color='tomato')
axes[1].set_title('G3 vs Absences', fontweight='bold')
axes[1].set_xlabel('Number of Absences'); axes[1].set_ylabel('Final Grade (G3)')

axes[2].scatter(df['failures'], df['G3'], alpha=0.4, color='mediumseagreen')
axes[2].set_title('G3 vs Past Failures', fontweight='bold')
axes[2].set_xlabel('Number of Past Failures'); axes[2].set_ylabel('Final Grade (G3)')

plt.tight_layout()
plt.savefig('/home/claude/plots/fig5_scatter_plots.png', dpi=150)
plt.close()
print("Saved fig5")

# 2.6 PCA Scree Plot
pca_cols = ['studytime','failures','absences','Medu','Fedu','freetime','goout','health']
scaler0 = StandardScaler()
X_pca = scaler0.fit_transform(df[pca_cols])
pca = PCA(); pca.fit(X_pca)
eigenvalues = pca.explained_variance_
proportions = eigenvalues / sum(eigenvalues)
cumulative  = np.cumsum(proportions)

print("\nPCA Variance:")
for i,(p,c) in enumerate(zip(proportions, cumulative)):
    print(f"  PC{i+1}: {p*100:.2f}%  cumulative: {c*100:.2f}%")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, len(eigenvalues)+1), eigenvalues, 'bo-', linewidth=2, markersize=8)
ax.axhline(y=1, color='r', linestyle='--', label='Kaiser Criterion (λ=1)')
ax.set_title('Scree Plot', fontsize=14, fontweight='bold')
ax.set_xlabel('Principal Component', fontsize=12)
ax.set_ylabel('Eigenvalue (Explained Variance)', fontsize=12)
ax.legend(); ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig('/home/claude/plots/fig6_scree_plot.png', dpi=150)
plt.close()
print("Saved fig6")

# ── 3. ML MODELS ─────────────────────────────────────────────

feature_cols = ['studytime','failures','absences','Medu','Fedu',
                'freetime','goout','health','sex','age',
                'internet','higher','romantic','activities']
X = df[feature_cols]; y = df['G3']

scaler_ml = StandardScaler()
X_scaled = scaler_ml.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42)

# 3.1 Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_r2  = r2_score(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_mse = mean_squared_error(y_test, lr_pred)
print(f"\nLinear Regression  → R²={lr_r2:.4f}  MAE={lr_mae:.4f}  MSE={lr_mse:.4f}")

# 3.2 Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_r2  = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
print(f"Random Forest      → R²={rf_r2:.4f}  MAE={rf_mae:.4f}  MSE={rf_mse:.4f}")

# Feature importance
feat_imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values()
fig, ax = plt.subplots(figsize=(9, 6))
feat_imp.plot(kind='barh', color='steelblue', ax=ax)
ax.set_title('Random Forest – Feature Importances', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score', fontsize=12)
plt.tight_layout()
plt.savefig('/home/claude/plots/fig7_feature_importance.png', dpi=150)
plt.close()
print("Saved fig7")

# 3.3 Neural Network (MLPRegressor)
nn = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=300,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.15
)
nn.fit(X_train, y_train)
nn_pred = nn.predict(X_test)
nn_r2  = r2_score(y_test, nn_pred)
nn_mae = mean_absolute_error(y_test, nn_pred)
nn_mse = mean_squared_error(y_test, nn_pred)
print(f"Neural Network     → R²={nn_r2:.4f}  MAE={nn_mae:.4f}  MSE={nn_mse:.4f}")

# NN loss curve
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(nn.loss_curve_, label='Training Loss', color='steelblue')
if nn.validation_scores_ is not None:
    val_loss = [1 - s for s in nn.validation_scores_]
    ax.plot(val_loss, label='Validation Loss (1 - R²)', color='tomato', linestyle='--')
ax.set_title('Neural Network – Training Loss Curve', fontsize=14, fontweight='bold')
ax.set_xlabel('Epoch / Iteration', fontsize=12)
ax.set_ylabel('Loss (MSE)', fontsize=12)
ax.legend(); ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig('/home/claude/plots/fig8_nn_training.png', dpi=150)
plt.close()
print("Saved fig8")

# ── 4. MODEL COMPARISON BAR CHART ────────────────────────────
models = ['Linear Regression', 'Random Forest', 'Neural Network']
r2_vals  = [lr_r2,  rf_r2,  nn_r2]
mae_vals = [lr_mae, rf_mae, nn_mae]
mse_vals = [lr_mse, rf_mse, nn_mse]

x = np.arange(len(models))
width = 0.25
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].bar(x, r2_vals, width*2, color=['steelblue','coral','mediumseagreen'], edgecolor='black')
axes[0].set_title('R² Score (higher = better)', fontweight='bold')
axes[0].set_xticks(x); axes[0].set_xticklabels(['LR','RF','NN'])
for i,v in enumerate(r2_vals): axes[0].text(i, v+0.005, f'{v:.3f}', ha='center', fontsize=11)

axes[1].bar(x, mae_vals, width*2, color=['steelblue','coral','mediumseagreen'], edgecolor='black')
axes[1].set_title('MAE (lower = better)', fontweight='bold')
axes[1].set_xticks(x); axes[1].set_xticklabels(['LR','RF','NN'])
for i,v in enumerate(mae_vals): axes[1].text(i, v+0.01, f'{v:.3f}', ha='center', fontsize=11)

axes[2].bar(x, mse_vals, width*2, color=['steelblue','coral','mediumseagreen'], edgecolor='black')
axes[2].set_title('MSE (lower = better)', fontweight='bold')
axes[2].set_xticks(x); axes[2].set_xticklabels(['LR','RF','NN'])
for i,v in enumerate(mse_vals): axes[2].text(i, v+0.05, f'{v:.3f}', ha='center', fontsize=11)

plt.suptitle('Model Performance Comparison', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/plots/fig9_model_comparison.png', dpi=150)
plt.close()
print("Saved fig9")

print("\n✅ All plots saved to /home/claude/plots/")
print(f"\n── Final Model Results ──")
print(f"Linear Regression  → R²={lr_r2:.4f}  MAE={lr_mae:.4f}  MSE={lr_mse:.4f}")
print(f"Random Forest      → R²={rf_r2:.4f}  MAE={rf_mae:.4f}  MSE={rf_mse:.4f}")
print(f"Neural Network     → R²={nn_r2:.4f}  MAE={nn_mae:.4f}  MSE={nn_mse:.4f}")
