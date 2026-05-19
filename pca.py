import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D



labels_df = pd.read_csv(
    "class.tsv",
    sep="\t",
    header=None
)
labels_df.columns = ["label"]

expr_df = pd.read_csv(
    "filtered.tsv.gz",
    sep="\t",
    index_col=0,
    compression="gzip"
)

gene_map = pd.read_csv(
    "columns.tsv.gz",
    sep="\t",
    header=None,
    comment="#",
    skiprows=1,
    compression="gzip"
)

gene_map = gene_map[[0, 4]]
gene_map.columns = ["gene_id", "gene_name"]

print("Labels :", labels_df.shape)
print("Expression Matrix :", expr_df.shape)



xbp1_id = gene_map.loc[
    gene_map["gene_name"] == "XBP1",
    "gene_id"
].values[0]

gata3_id = gene_map.loc[
    gene_map["gene_name"] == "GATA3",
    "gene_id"
].values[0]

print("XBP1 Gene ID :", xbp1_id)
print("GATA3 Gene ID:", gata3_id)

# ---------------- EXTRACT GENE VALUES ---------------- #

xbp1_vals = expr_df[
    str(xbp1_id).rjust(len(expr_df.columns[0]))
].values

gata3_vals = expr_df[
    str(gata3_id).rjust(len(expr_df.columns[0]))
].values

labels = labels_df["label"].to_numpy()

colors = np.where(labels == 1, "crimson", "dimgray")


plt.figure(figsize=(6.5, 6))

plt.scatter(
    gata3_vals,
    xbp1_vals,
    c=colors,
    s=35,
    marker="o",
    edgecolors="white",
    linewidths=0.4
)

plt.xlabel("GATA3 Expression", fontsize=12)
plt.ylabel("XBP1 Expression", fontsize=12)
plt.title("Figure 1a : Gene Expression Scatter")

legend_items = [
    Line2D([0], [0], marker='o', color='w',
           markerfacecolor='crimson', markersize=8, label='ER+'),

    Line2D([0], [0], marker='o', color='w',
           markerfacecolor='dimgray', markersize=8, label='ER-')
]

plt.legend(handles=legend_items)
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("Modified_Figure_1a.png", dpi=150)
plt.show()



scaler = StandardScaler()

scaled_data = scaler.fit_transform(expr_df)

pca_model = PCA(n_components=2)

principal_components = pca_model.fit_transform(scaled_data)

PC1 = principal_components[:, 0]
PC2 = principal_components[:, 1]

print(f"Variance explained by PC1 : {pca_model.explained_variance_ratio_[0] * 100:.2f}%")
print(f"Variance explained by PC2 : {pca_model.explained_variance_ratio_[1] * 100:.2f}%")



fig, axis = plt.subplots(figsize=(8, 4))

er_negative = np.where(labels == 0)[0]
er_positive = np.where(labels == 1)[0]

# all samples
axis.scatter(
    PC1,
    np.full(len(PC1), 2),
    c=colors,
    marker="D",
    s=28
)

# ER-
axis.scatter(
    PC1[er_negative],
    np.ones(len(er_negative)),
    c="dimgray",
    marker="D",
    s=28
)

# ER+
axis.scatter(
    PC1[er_positive],
    np.zeros(len(er_positive)),
    c="crimson",
    marker="D",
    s=28
)

axis.set_yticks([0, 1, 2])
axis.set_yticklabels(["ER+", "ER-", "Combined"])

axis.set_xlabel("PC1 Projection")
axis.set_title("Figure 1c : Distribution Along PC1")

for line in [0, 1, 2]:
    axis.axhline(line, linestyle="--", linewidth=0.6, alpha=0.5)

plt.tight_layout()
plt.savefig("Modified_Figure_1c.png", dpi=150)
plt.show()


plt.figure(figsize=(6.5, 6))

plt.scatter(
    PC1,
    PC2,
    c=colors,
    marker="D",
    s=35,
    alpha=0.85
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Scatter Plot")

plt.grid(alpha=0.25)

plt.tight_layout()
plt.savefig("Modified_PCA.png", dpi=150)
plt.show()