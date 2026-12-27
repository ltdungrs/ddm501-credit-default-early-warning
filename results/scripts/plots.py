"""Draw every chart of the report from the saved tables and predictions. Labels are Vietnamese, as in the report."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from common import DEV, LOCAL, RESULTS, TEST, Y  # noqa: E402
from credit.features import FEATURES  # noqa: E402
from credit.quality import LABEL  # noqa: E402
from pipeline.groups import GROUP_ORDER  # noqa: E402

BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#a9b4c2", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "axes.titlesize": 10.5,
    "legend.frameon": False, "xtick.color": MUTED, "ytick.color": MUTED, "figure.constrained_layout.use": True,
})
S = json.loads((RESULTS / "selection.json").read_text())
F = json.loads((RESULTS / "final_test.json").read_text())
Y_TEST = TEST[LABEL].to_numpy()
OOF, HELD = np.load(LOCAL / "oof.npz"), np.load(LOCAL / "test.npz")
VI = {"male": "nam", "female": "nữ", "graduate": "sau đại học", "university": "đại học", "high school": "trung học", "other": "khác/không rõ",
      "married": "đã kết hôn", "single": "độc thân", "21-29": "21–29", "30-39": "30–39", "40-49": "40–49", "50+": "từ 50",
      "sex": "Giới tính", "age": "Tuổi", "education": "Học vấn", "marital": "Hôn nhân"}


def comma(x, digits=3):
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def comma_axis(axis, digits=2):
    axis.set_major_formatter(lambda v, _: comma(v, digits))


def save(fig, name):
    fig.savefig(RESULTS / "figures" / name, dpi=200, facecolor="white")
    plt.close(fig)
    print(name)


# 1. Data: default rate by latest repayment status
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
status = DEV.PAY_0.clip(upper=4)
g = DEV.groupby(status)[LABEL].agg(["mean", "size"])
labels = ["−2", "−1", "0", "1", "2", "3", "≥4"]
axes[0].bar(labels, g["size"], color=GREY, width=0.65)
axes[0].set(title="Số khách hàng", xlabel="Tình trạng trả nợ tháng gần nhất", ylabel="Số khách hàng (tập phát triển)")
axes[0].yaxis.set_major_formatter(lambda v, _: f"{int(v):,}".replace(",", "."))
axes[1].bar(labels, g["mean"], color=[GREY] * 3 + [ORANGE] * 4, width=0.65)
axes[1].axhline(Y.mean(), color=INK, ls="--", lw=1.2, label=f"Trung bình {comma(100 * Y.mean(), 1)}%")
[axes[1].text(i, v + 0.012, f"{comma(100 * v, 0)}%", ha="center", fontsize=8.5, color=INK) for i, v in enumerate(g["mean"])]
axes[1].set(title="Tỉ lệ vỡ nợ tháng sau", xlabel="Tình trạng trả nợ tháng gần nhất", ylabel="Tỉ lệ vỡ nợ", ylim=(0, 0.88))
axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[1].legend(loc="upper left", fontsize=8.5)
save(fig, "01_data.png")

# 2. Cross-validation
s = pd.read_csv(RESULTS / "cv_summary.csv", index_col="model")
rows = s[s.index.str.startswith(("lgbm", "logistic", "rule"))].sort_values("pr_auc_mean")
fig, ax = plt.subplots(figsize=(7.4, 6.4))
ticks = []
for y, (name, row) in enumerate(rows.iterrows()):
    kind = name.split("_")[0]
    color, marker, text = {"lgbm": (BLUE, "o", "LightGBM"), "logistic": (ORANGE, "s", "Hồi quy logistic"), "rule": (AQUA, "^", "Luật “đang trễ hạn”")}[kind]
    first = name == rows.index[rows.index.str.startswith(kind)][0]
    ax.errorbar(row.pr_auc_mean, y, xerr=row.pr_auc_std, fmt=marker, ms=6.5, lw=1.2, color=color, label=text if first else None)
    if kind == "lgbm":
        leaves, trees, least = (int(t[1:]) for t in name.split("_")[1:])
        label = f"{leaves} lá, {trees} cây, ≥{least} dòng/lá"
    else:
        label = f"C = {name.split('_C')[1].replace('.', ',')}" if kind == "logistic" else "luật"
    ticks.append(label + ("  (được chọn)" if name == S["selected"] else ""))
ax.axvline(Y.mean(), color=INK, ls="--", lw=1.2, label=f"Đoán như nhau cho mọi người: {comma(Y.mean())}")
ax.set_yticks(range(len(ticks)), ticks, fontsize=8.5)
ax.set(title="PR-AUC kiểm chéo của 23 cách làm", xlabel="PR-AUC, ±1 độ lệch chuẩn (25 lượt đo; cao hơn là tốt)")
comma_axis(ax.xaxis)
ax.legend(loc=(0.16, 0.45), fontsize=9)
save(fig, "02_cross_validation.png")

# 3. Learning curves
c = pd.read_csv(RESULTS / "learning_curve_trees.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.3), width_ratios=[1, 1, 1.05])
big = "31 lá, ≥50 dòng/lá"
small = f"{S['config']['num_leaves']} lá, ≥{S['config']['min_data_in_leaf']} dòng/lá (chọn)"
for ax, key, title in zip(axes, ("selected", "largest"), (small, big), strict=False):
    part = c[c.config == key]
    for column, color, style, text in (("train", ORANGE, "--", "Huấn luyện"), ("validation", BLUE, "-", "Kiểm định")):
        mean, sd = part[f"{column}_log_loss_mean"], part[f"{column}_log_loss_std"]
        ax.plot(part.trees, mean, color=color, ls=style, lw=2, label=text)
        ax.fill_between(part.trees, mean - sd, mean + sd, color=color, alpha=0.18, lw=0)
    best = part.loc[part.validation_log_loss_mean.idxmin()]
    ax.plot(best.trees, best.validation_log_loss_mean, "o", ms=7, color=BLUE, mec="white")
    ax.annotate(f"đáy: {int(best.trees)} cây", (best.trees, best.validation_log_loss_mean), xytext=(6, 9), textcoords="offset points", fontsize=8, color=INK)
    if key == "selected":
        ax.axvline(S["config"]["trees"], color=MUTED, lw=1, ls=":")
        ax.annotate(f"dừng ở {S['config']['trees']}", (S["config"]["trees"], 0.505), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK)
    ax.set(title=title, xlabel="Số cây", ylim=(0.24, 0.53))
    ax.title.set_fontsize(9)
    comma_axis(ax.yaxis)
axes[0].set_ylabel("Log loss (thấp hơn là tốt)")
axes[0].legend(loc="lower left", fontsize=8.5)
z = pd.read_csv(RESULTS / "learning_curve_size.csv").assign(rows=lambda d: (d.share * 19178).round()).groupby(["model", "rows"]).pr_auc.agg(["mean", "std"])
for key, color, marker, text in (("selected", BLUE, "o", "LightGBM"), ("logistic", ORANGE, "s", "Logistic")):
    axes[2].errorbar(z.loc[key].index, z.loc[key]["mean"], yerr=z.loc[key]["std"], color=color, marker=marker, ms=5, lw=1.8, label=text)
axes[2].set(title="Theo số khách để học", xlabel="Số khách hàng", ylabel="PR-AUC kiểm định")
axes[2].title.set_fontsize(9)
axes[2].xaxis.set_major_formatter(lambda v, _: f"{int(v / 1000)}k")
comma_axis(axes[2].yaxis)
axes[2].legend(fontsize=8.5, loc="lower right")
save(fig, "03_learning_curves.png")

# 4. Test: ROC, PR
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
for key, color, style, text in (("selected", BLUE, "-", "LightGBM"), ("logistic", ORANGE, "--", "Logistic"), ("late", AQUA, ":", "Luật “đang trễ hạn”")):
    p = HELD[key]
    fpr, tpr, _ = roc_curve(Y_TEST, p)
    precision, recall, _ = precision_recall_curve(Y_TEST, p)
    axes[0].plot(fpr, tpr, color=color, ls=style, lw=2, label=f"{text}: {comma(roc_auc_score(Y_TEST, p))}")
    axes[1].plot(recall[:-1], precision[:-1], color=color, ls=style, lw=2, label=f"{text}: {comma(average_precision_score(Y_TEST, p))}")
axes[0].plot([0, 1], [0, 1], color=MUTED, lw=1)
axes[1].axhline(Y_TEST.mean(), color=MUTED, lw=1)
d = F["scores_seed_42"]["selected"]
axes[0].plot(d["false_alarm"], d["recall"], "o", ms=8, color=INK, label="Ngưỡng đang dùng")
axes[1].plot(d["recall"], d["precision"], "o", ms=8, color=INK, label="Ngưỡng đang dùng")
axes[0].set(title="Đường ROC (số ghi: ROC-AUC)", xlabel="Tỉ lệ báo nhầm", ylabel="Tỉ lệ bắt đúng (recall)")
axes[1].set(title="Đường precision–recall (số ghi: PR-AUC)", xlabel="Tỉ lệ bắt đúng (recall)", ylabel="Độ chính xác (precision)", ylim=(0, 1))
for ax in axes:
    ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "upper right")
    comma_axis(ax.xaxis, 1)
    comma_axis(ax.yaxis, 1)
save(fig, "04_test_curves.png")

# 5. Calibration and cost
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
for key, color, marker, text in (("selected", BLUE, "o", "LightGBM"), ("logistic", ORANGE, "s", "Logistic")):
    p = HELD[key]
    parts = np.array_split(np.argsort(p), 10)
    axes[0].plot([p[i].mean() for i in parts], [Y_TEST[i].mean() for i in parts], color=color, marker=marker, lw=1.6, ms=6, label=text)
axes[0].plot([0, 0.8], [0, 0.8], color=MUTED, lw=1, label="Khớp hoàn toàn")
axes[0].set(title="Hiệu chỉnh trên tập thi (10 nhóm bằng nhau)", xlabel="Xác suất dự đoán trung bình", ylabel="Tỉ lệ vỡ nợ thật")
axes[0].legend(fontsize=8.5)
curves = pd.read_csv(RESULTS / "cost_curves.csv", index_col="threshold")
for key, color, style, text in ((S["final"], BLUE, "-", "LightGBM"), (S["logistic"], ORANGE, "--", "Logistic")):
    axes[1].plot(curves.index, curves[f"{key}|5"], color=color, ls=style, lw=2, label=text)
axes[1].axvline(S["threshold"], color=INK, lw=1.2, ls=":", label=f"Ngưỡng chọn: {comma(S['threshold'], 2)}")
axes[1].axhline(1000 * (1 - Y.mean()), color=MUTED, lw=1.2, ls="-.", label="Xem xét tất cả")
axes[1].set(title="Chi phí theo ngưỡng (giả định 5:1)", xlabel="Ngưỡng xác suất", ylabel="Đơn vị chi phí / 1.000 khách")
axes[1].legend(fontsize=8.5)
comma_axis(axes[0].xaxis, 1)
comma_axis(axes[0].yaxis, 1)
comma_axis(axes[1].xaxis, 1)
save(fig, "05_calibration_cost.png")

# 6. Error analysis
e = pd.read_csv(RESULTS / "error_groups.csv", dtype={"group": str})
e = e[e.dimension == "latest_status"].set_index("group").loc[["-2", "-1", "0", "1", "2", "3+"]]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
names = ["−2", "−1", "0", "1", "2", "≥3"]
axes[0].bar(names, e.defaulters, color=GREY, width=0.65, label="Số người vỡ nợ")
axes[0].bar(names, e.defaulters * e.recall, color=BLUE, width=0.65, label="Trong đó mô hình bắt được")
axes[0].set(title="Người vỡ nợ và số bắt được", xlabel="Tình trạng trả nợ tháng gần nhất", ylabel="Số khách hàng")
axes[0].yaxis.set_major_formatter(lambda v, _: f"{int(v):,}".replace(",", "."))
axes[0].set_ylim(0, 2000)
axes[0].legend(fontsize=8.5, loc="upper left")
axes[1].bar(names, e.recall, color=BLUE, width=0.65)
[axes[1].text(i, v + 0.02, f"{comma(100 * v, 0)}%", ha="center", fontsize=8.5, color=INK) for i, v in enumerate(e.recall)]
axes[1].set(title="Tỉ lệ bắt đúng theo nhóm", xlabel="Tình trạng trả nợ tháng gần nhất", ylabel="Recall", ylim=(0, 1.1))
comma_axis(axes[1].yaxis, 1)
save(fig, "06_error_analysis.png")

# 7. SHAP
z = np.load(LOCAL / "shap.npz")
values, x = z["values"], z["x"]
order = np.abs(values).mean(axis=0).argsort()[::-1][:12][::-1]
NAMES = {"late_1": "Trễ tháng gần nhất", "late_max": "Trễ dài nhất 6 tháng", "late_months": "Số tháng bị trễ", "limit": "Hạn mức", "paid_total": "Tổng trả / hạn mức",
         "usage_1": "Tỉ lệ dùng hạn mức", "usage_mean": "Tỉ lệ dùng TB 6 tháng", "bill_trend": "Dư nợ tăng/giảm", "paid_share": "Phần dư nợ đã trả"}
for m in range(1, 7):
    NAMES |= {f"bill_{m}": f"Dư nợ tháng −{m}", f"paid_{m}": f"Số trả tháng −{m}", f"status_{m}": f"Mã không trễ tháng −{m}"}
    NAMES.setdefault(f"late_{m}", f"Trễ tháng −{m}")
NAMES |= {"bill_1": "Dư nợ tháng gần nhất", "paid_1": "Số trả tháng gần nhất"}
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.2), width_ratios=[1, 1.25], sharey=True)
axes[0].barh(range(12), np.abs(values).mean(axis=0)[order], color=BLUE, height=0.6)
axes[0].set_yticks(range(12), [NAMES[FEATURES[i]] for i in order], fontsize=8.5)
axes[0].set(title="Mức ảnh hưởng trung bình", xlabel="Trung bình |SHAP| (log-odds)")
comma_axis(axes[0].xaxis, 1)
rng = np.random.default_rng(0)
for y, i in enumerate(order):
    rank = pd.Series(x[:, i]).rank(pct=True)
    dots = axes[1].scatter(values[:, i], y + rng.uniform(-0.28, 0.28, len(x)), c=rank, cmap="coolwarm", vmin=0, vmax=1, s=3, alpha=0.6, linewidths=0, rasterized=True)
axes[1].axvline(0, color=INK, lw=1)
axes[1].set(title="Từng khách hàng (2.000 người)", xlabel="SHAP (log-odds; phải = tăng rủi ro)")
comma_axis(axes[1].xaxis, 1)
bar = fig.colorbar(dots, ax=axes[1], ticks=[0.05, 0.95], aspect=30)
bar.ax.set_yticklabels(["thấp", "cao"], fontsize=8.5)
bar.set_label("Giá trị của đặc trưng", fontsize=8.5)
save(fig, "07_shap.png")

# 8. Fairness
f = pd.read_csv(RESULTS / "fairness.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.4, 4.6), sharey=True)
order = [(a, g) for a in GROUP_ORDER for g in GROUP_ORDER[a]][::-1]
places = {k: i + 0.7 * (len(GROUP_ORDER) - 1 - list(GROUP_ORDER).index(k[0])) for i, k in enumerate(order)}
for ax, measure, title in zip(axes, ("review_rate", "recall", "false_alarm"), ("Tỉ lệ bị đưa vào xem xét", "Tỉ lệ bắt đúng (recall)", "Tỉ lệ báo nhầm"), strict=True):
    for part, color, marker, shift, text in (("development", BLUE, "o", 0.14, "Tập phát triển"), ("test", ORANGE, "s", -0.16, "Tập thi")):
        t = f[(f.set == part) & (f.measure == measure)].set_index(["attribute", "group"])
        for n, (k, y) in enumerate(places.items()):
            r = t.loc[k]
            ax.errorbar(r.value, y + shift, xerr=[[max(r.value - r.low, 0)], [max(r.high - r.value, 0)]], fmt=marker, color=color, ms=4.5, lw=1.2, label=text if n == 0 else None)
    ax.set_title(title, fontsize=9.5)
    comma_axis(ax.xaxis, 1)
axes[0].set_yticks(list(places.values()), [f"{VI[k[0]]}: {VI[k[1]]}" for k in places], fontsize=8.5)
handles, texts = axes[0].get_legend_handles_labels()
fig.legend(handles, texts, loc="outside lower center", ncols=2, fontsize=9)
save(fig, "08_fairness.png")

# 9. Mitigation
m = pd.read_csv(RESULTS / "mitigation.csv").set_index("method")
attribute = m.attribute.iloc[0]
groups = [g for g in GROUP_ORDER[attribute] if g != "other"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), width_ratios=[1.6, 1])
for i, (name, color, text) in enumerate((("none", GREY, "Hiện tại"), ("M1 reweighing", ORANGE, "M1: cân lại trọng số"), ("M2 group thresholds", BLUE, "M2: ngưỡng riêng"))):
    v = [m.loc[name, f"recall {g}"] for g in groups]
    axes[0].bar(np.arange(len(groups)) + (i - 1) * 0.27, v, width=0.24, color=color, label=text)
    axes[1].bar(i, m.loc[name, "cost_per_1000"], width=0.6, color=color)
    axes[1].text(i, m.loc[name, "cost_per_1000"] + 6, comma(m.loc[name, "cost_per_1000"], 0), ha="center", fontsize=9, color=INK)
axes[0].set_xticks(range(len(groups)), [VI[g] for g in groups])
axes[0].set(title=f"Recall theo {VI[attribute].lower()} (tập thi)", ylabel="Recall", ylim=(0, 1))
axes[0].legend(fontsize=8.5, ncols=3, loc="upper center", columnspacing=1, handlelength=1.2)
axes[1].set_xticks(range(3), ["Hiện tại", "M1", "M2"])
axes[1].set(title="Chi phí / 1.000 khách (tập thi)", ylabel="Đơn vị chi phí", ylim=(0, 720))
comma_axis(axes[0].yaxis, 1)
save(fig, "09_mitigation.png")

# 10. Latency
t = pd.read_csv(RESULTS / "latency.csv")
fig, ax = plt.subplots(figsize=(7.4, 3.4))
names = [f"/predict\n{r.clients} luồng" if r.path == "/predict" else "/explain\n1 luồng" if r.path == "/explain" else f"batch\n{r.rows} khách" for r in t.itertuples()]
for column, color, shift, text in (("p50_ms", GREY, -0.26, "p50"), ("p95_ms", BLUE, 0, "p95"), ("p99_ms", ORANGE, 0.26, "p99")):
    bars = ax.bar(np.arange(len(t)) + shift, t[column], width=0.24, color=color, label=text)
    ax.bar_label(bars, [comma(v, 1) for v in t[column]], fontsize=7, padding=2, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
ax.axhline(50, color=INK, ls="--", lw=1.2, zorder=0, label="Mục tiêu p95: 50 ms")
ax.set_yscale("log")
ax.set_xticks(range(len(t)), names, fontsize=8.5)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
ax.set(title="Thời gian trả lời một yêu cầu (trung vị của 5 vòng)", ylabel="Mili giây (thang log)")
ax.set_ylim(1, 400)
ax.legend(fontsize=8.5, ncols=4, loc="upper left")
save(fig, "10_latency.png")
