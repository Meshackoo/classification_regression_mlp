# APPLY MLP TO CLASSIFICATION REGRESSION PROBLEM 

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    mean_squared_error, mean_absolute_error, r2_score
)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PART A: MLP FOR CLASSIFICATION (Iris Dataset)
# ─────────────────────────────────────────────

print("=" * 60)
print("PART A: MLP CLASSIFICATION — IRIS DATASET")
print("=" * 60)

# Load data
iris = load_iris()
X_cls, y_cls = iris.data, iris.target
class_names = iris.target_names
feature_names = iris.feature_names

# Split
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

# Scale
scaler_c = StandardScaler()
X_train_c_sc = scaler_c.fit_transform(X_train_c)
X_test_c_sc  = scaler_c.transform(X_test_c)

# MLP Classifier
mlp_cls = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    learning_rate_init=0.001
)
mlp_cls.fit(X_train_c_sc, y_train_c)

y_pred_c = mlp_cls.predict(X_test_c_sc)
acc = (y_pred_c == y_test_c).mean() * 100

print(f"\nArchitecture  : Input(4) → Hidden(64) → Hidden(32) → Output(3)")
print(f"Activation    : ReLU (hidden), Softmax (output)")
print(f"Optimizer     : Adam  |  Epochs: {mlp_cls.n_iter_}")
print(f"Test Accuracy : {acc:.2f}%")
print(f"\nClassification Report:\n")
print(classification_report(y_test_c, y_pred_c, target_names=class_names))

# ─────────────────────────────────────────────
# PART B: MLP FOR REGRESSION (California Housing)
# ─────────────────────────────────────────────

print("=" * 60)
print("PART B: MLP REGRESSION — DIABETES DATASET")
print("=" * 60)

housing = load_diabetes()
X_reg, y_reg = housing.data, housing.target

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

scaler_r = StandardScaler()
X_train_r_sc = scaler_r.fit_transform(X_train_r)
X_test_r_sc  = scaler_r.transform(X_test_r)

mlp_reg = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    learning_rate_init=0.001
)
mlp_reg.fit(X_train_r_sc, y_train_r)

y_pred_r = mlp_reg.predict(X_test_r_sc)
mse  = mean_squared_error(y_test_r, y_pred_r)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test_r, y_pred_r)
r2   = r2_score(y_test_r, y_pred_r)

print(f"\nArchitecture  : Input(10) → Hidden(128) → Hidden(64) → Hidden(32) → Output(1)")
print(f"Activation    : ReLU (hidden), Linear (output)")
print(f"Optimizer     : Adam  |  Epochs: {mlp_reg.n_iter_}")
print(f"MSE           : {mse:.4f}")
print(f"RMSE          : {rmse:.4f}")
print(f"MAE           : {mae:.4f}")
print(f"R² Score      : {r2:.4f}")

# ─────────────────────────────────────────────
# FIGURES
# ─────────────────────────────────────────────

fig = plt.figure(figsize=(16, 20))
fig.patch.set_facecolor('#0f1117')
gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.5, wspace=0.35)

DARK  = '#0f1117'
CARD  = '#1a1d27'
ACCENT= '#7c6af7'
GREEN = '#4ade80'
ORANGE= '#fb923c'
TEXT  = '#e2e8f0'
MUTED = '#64748b'

def style_ax(ax, title):
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_edgecolor('#2d3748')
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=10)

# ── Fig 1: MLP Architecture Diagram ──
ax0 = fig.add_subplot(gs[0, :])
style_ax(ax0, "MLP Architecture — Classification (Iris) vs Regression (California Housing)")
ax0.set_xlim(0, 10); ax0.set_ylim(0, 1); ax0.axis('off')

layers_cls = [("Input\n4 neurons", 1.0), ("Hidden\n64 neurons", 3.2), ("Hidden\n32 neurons", 5.4), ("Output\n3 neurons", 7.6)]
layers_reg = [("Input\n10 neurons", 1.0), ("Hidden\n128 neurons", 3.2), ("Hidden\n64 neurons", 5.4), ("Hidden\n32 neurons", 7.0), ("Output\n1 neuron", 8.8)]

for (lbl, x) in layers_cls:
    ax0.add_patch(FancyBboxPatch((x-0.55, 0.55), 1.1, 0.38, boxstyle="round,pad=0.05",
                  fc=ACCENT, ec='white', alpha=0.85, lw=1.2))
    ax0.text(x, 0.74, lbl, ha='center', va='center', color='white', fontsize=8, fontweight='bold')
for i in range(len(layers_cls)-1):
    x1 = layers_cls[i][1] + 0.55
    x2 = layers_cls[i+1][1] - 0.55
    ax0.annotate("", xy=(x2, 0.74), xytext=(x1, 0.74),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5))

for (lbl, x) in layers_reg:
    ax0.add_patch(FancyBboxPatch((x-0.55, 0.08), 1.1, 0.38, boxstyle="round,pad=0.05",
                  fc=ORANGE, ec='white', alpha=0.85, lw=1.2))
    ax0.text(x, 0.27, lbl, ha='center', va='center', color='white', fontsize=8, fontweight='bold')
for i in range(len(layers_reg)-1):
    x1 = layers_reg[i][1] + 0.55
    x2 = layers_reg[i+1][1] - 0.55
    ax0.annotate("", xy=(x2, 0.27), xytext=(x1, 0.27),
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5))

ax0.text(5, 0.97, "Classification (Iris)", ha='center', color=ACCENT, fontsize=10, fontweight='bold')
ax0.text(5, 0.50, "Regression (Diabetes Dataset)", ha='center', color=ORANGE, fontsize=10, fontweight='bold')

# ── Fig 2: Confusion Matrix ──
ax1 = fig.add_subplot(gs[1, 0])
style_ax(ax1, "Confusion Matrix — Iris Classification")
cm = confusion_matrix(y_test_c, y_pred_c)
im = ax1.imshow(cm, cmap='Purples')
ax1.set_xticks([0,1,2]); ax1.set_yticks([0,1,2])
ax1.set_xticklabels(class_names, color=MUTED, fontsize=9)
ax1.set_yticklabels(class_names, color=MUTED, fontsize=9)
ax1.set_xlabel("Predicted", color=MUTED); ax1.set_ylabel("Actual", color=MUTED)
for i in range(3):
    for j in range(3):
        ax1.text(j, i, str(cm[i,j]), ha='center', va='center',
                 color='white' if cm[i,j] > cm.max()/2 else TEXT, fontsize=14, fontweight='bold')

# ── Fig 3: Classification Loss Curve ──
ax2 = fig.add_subplot(gs[1, 1])
style_ax(ax2, "Training Loss Curve — Classification")
ax2.plot(mlp_cls.loss_curve_, color=ACCENT, lw=2)
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
ax2.fill_between(range(len(mlp_cls.loss_curve_)), mlp_cls.loss_curve_, alpha=0.15, color=ACCENT)
ax2.text(len(mlp_cls.loss_curve_)*0.6, max(mlp_cls.loss_curve_)*0.8,
         f"Final Loss: {mlp_cls.loss_curve_[-1]:.4f}", color=GREEN, fontsize=9)

# ── Fig 4: Regression — Actual vs Predicted ──
ax3 = fig.add_subplot(gs[2, 0])
style_ax(ax3, "Actual vs Predicted — Regression")
ax3.scatter(y_test_r, y_pred_r, alpha=0.3, s=10, color=ORANGE)
lims = [min(y_test_r.min(), y_pred_r.min()), max(y_test_r.max(), y_pred_r.max())]
ax3.plot(lims, lims, 'w--', lw=1.5, label='Perfect fit')
ax3.set_xlabel("Actual Disease Progression"); ax3.set_ylabel("Predicted Disease Progression")
ax3.text(0.05, 0.9, f"R² = {r2:.3f}", transform=ax3.transAxes, color=GREEN, fontsize=10, fontweight='bold')
ax3.legend(facecolor=CARD, labelcolor=TEXT, fontsize=8)

# ── Fig 5: Regression Loss Curve ──
ax4 = fig.add_subplot(gs[2, 1])
style_ax(ax4, "Training Loss Curve — Regression")
ax4.plot(mlp_reg.loss_curve_, color=ORANGE, lw=2)
ax4.fill_between(range(len(mlp_reg.loss_curve_)), mlp_reg.loss_curve_, alpha=0.15, color=ORANGE)
ax4.set_xlabel("Epoch"); ax4.set_ylabel("Loss (MSE)")
ax4.text(len(mlp_reg.loss_curve_)*0.6, max(mlp_reg.loss_curve_)*0.8,
         f"Final Loss: {mlp_reg.loss_curve_[-1]:.4f}", color=GREEN, fontsize=9)

# ── Fig 6: Residual Plot ──
ax5 = fig.add_subplot(gs[3, 0])
style_ax(ax5, "Residual Plot — Regression")
residuals = y_test_r - y_pred_r
ax5.scatter(y_pred_r, residuals, alpha=0.3, s=10, color=ACCENT)
ax5.axhline(0, color='white', lw=1.5, ls='--')
ax5.set_xlabel("Predicted"); ax5.set_ylabel("Residual")

# ── Fig 7: Metrics Summary ──
ax6 = fig.add_subplot(gs[3, 1])
style_ax(ax6, "Performance Metrics Summary")
ax6.axis('off')
metrics_data = [
    ["Metric", "Classification", "Regression"],
    ["Task", "Iris Species", "Disease Progression"],
    ["Dataset Size", "150 samples", "442 samples"],
    ["Architecture", "4→64→32→3", "10→128→64→32→1"],
    ["Accuracy / R²", f"{acc:.1f}%", f"{r2:.3f}"],
    ["Loss (final)", f"{mlp_cls.loss_curve_[-1]:.4f}", f"{mlp_reg.loss_curve_[-1]:.4f}"],
    ["RMSE", "—", f"{rmse:.4f}"],
    ["MAE", "—", f"{mae:.4f}"],
]
table = ax6.table(cellText=metrics_data[1:], colLabels=metrics_data[0],
                  loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.6)
for (row, col), cell in table.get_celld().items():
    cell.set_facecolor('#1e2235' if row % 2 == 0 else CARD)
    cell.set_text_props(color=TEXT if row > 0 else ACCENT)
    cell.set_edgecolor('#2d3748')
    if row == 0:
        cell.set_facecolor('#2d1f6e')

fig.suptitle("MLP Applied to Classification & Regression\nMeshack Otieno Ouma | SCT211-0765/2022",
             color=TEXT, fontsize=14, fontweight='bold', y=0.98)

plt.savefig('/home/claude/mlp_figures.png', dpi=150, bbox_inches='tight',
            facecolor=DARK)
plt.close()
print("\n[OK] Figures saved.")
