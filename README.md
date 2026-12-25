# Identifying Outlier Reviewers on TripAdvisor

**Author:** Prithujit Ghosh

---

## 📌 Problem Definition

Identifying Outlier Reviewers on TripAdvisor is an **unsupervised anomaly detection and cluster-based outlier profiling** task aimed at isolating user accounts whose rating behaviors significantly deviate from the majority baseline.

Because user-generated reviews directly influence consumer trust, platform credibility, and venue visibility, online travel platforms struggle to differentiate between genuine mainstream reviewers and non-standard users. These non-standard profiles may represent:
- Fraudulent spammers
- Users with extreme bias (e.g., rating every experience 1 or 5 stars)
- Hyper-niche reviewers

The primary objective of this project is to apply unsupervised learning techniques—specifically **Isolation Forest** (an ensemble tree-based isolation model) and **DBSCAN** (a density-based spatial clustering technique)—to multi-dimensional category ratings. By flagging anomalous user profiles without relying on labeled ground-truth data, platform administrators can transition from manual review audits to automated risk scoring, content moderation, and fraud detection workflows.

---

## 🧠 Concepts Used

- **Unsupervised Anomaly Detection:** Identifying rare data points, observations, or behaviors that differ significantly from the expectation of normal points without prior ground-truth labels.
- **Isolation-Based Outlier Detection (Isolation Forest):** Isolating anomalies by randomly partitioning feature space; anomalies require fewer recursive splits to isolate due to their low density and extreme values.
- **Density-Based Clustering & Noise Detection (DBSCAN):** Grouping points based on local density (defined by parameters epsilon and min_samples. Points located in low-density regions that cannot be reach-connected to a core point are classified as noise (`Label -1`).
- **Feature Scaling & Distance Metrics:** Standardizing continuous rating distributions (using Z-score standardization via `StandardScaler`) to prevent distance-calculated algorithms (DBSCAN) from favoring dominant feature magnitudes.
- **Dimensionality Reduction & Projection:** Employing Principal Component Analysis (PCA) or t-SNE to map multi-dimensional rating vectors (`avg_museum_rating`, `avg_park_rating`, etc.) into 2D/3D space for outlier boundary visualization.
- **Cross-Model Comparative Evaluation:** Benchmarking tree-partitioning anomaly sets against density-noise anomaly sets to measure overlap, precision, and boundary consistency.

---

## 🛠️ Tech Stack Used

- **Language:** Python
- **Data Manipulation & Analysis:** `pandas`, `numpy`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Machine Learning & Preprocessing:** `scikit-learn` (`IsolationForest`, `DBSCAN`, `StandardScaler`, `PCA`)
- **Development Environment:** Jupyter Notebook / Google Colab

---

## 🔄 Implementation Workflow

1. **Import Necessary Libraries**
   Load core modules for matrix computations (`pandas`, `numpy`), visual analytics (`matplotlib`, `seaborn`), preprocessing (`StandardScaler`), and unsupervised algorithms (`IsolationForest`, `DBSCAN`, `PCA`).

2. **Import the Dataset**
   Load TripAdvisor user summary records containing the unique user identifier (`user_id`) and average category rating metrics.

3. **Initial Inspection & Data Sanitation**
   - Inspect distributions, missing values, and data types using `df.info()` and `df.describe()`.
   - Isolate the categorical identifier (`user_id`) from the continuous feature matrix.

4. **Data Preprocessing & Scaling**
   - Extract continuous category columns (`avg_museum_rating`, `avg_park_rating`, `avg_restaurant_rating`, `avg_nightlife_rating`).
   - Apply `StandardScaler` to ensure zero-mean and unit-variance across rating features for distance-based clustering routines.

5. **Isolation Forest Implementation**
   - Fit the `IsolationForest` estimator on the feature set.
   - Tune the `contamination` parameter (e.g., setting `0.01` to target the top 1\% extreme anomalies).
   - Generate decision scores and binary anomaly flags (`-1` for outliers, `1` for normal instances).

6. **DBSCAN Implementation**
   - Perform parameter tuning for eps (Epsilon) and min_samples using k-distance graph evaluation.
   - Fit `DBSCAN` on the scaled rating matrix.
   - Extract cluster labels and assign points labeled `-1` as the secondary set of density-based anomalies.

7. **Dimensionality Reduction & Outlier Visualization**
   - Reduce feature dimensionality to 2D using PCA.
   - Construct scatter plots color-coded by Isolation Forest anomaly flags and DBSCAN cluster/noise assignments to inspect structural separation.

8. **Comparative Profiling & Insight Generation**
   - Calculate statistical summaries (mean, standard deviation, min, max) for normal vs. anomalous user groups across both models.
   - Measure the set overlap between Isolation Forest flags and DBSCAN noise labels to categorize extreme rating patterns (e.g., uniform 1-star raters, extreme polarity raters, high variance raters).
   - Formulate actionable recommendations for platform moderation and spam detection.

---

## 📊 Dataset Description

| Feature | Type | Description |
| :--- | :--- | :--- |
| `user_id` | String / Numeric | Unique identifier assigned to each TripAdvisor user. |
| `avg_museum_rating` | Float (Continuous) | Average rating score assigned by the user for museum attractions. |
| `avg_park_rating` | Float (Continuous) | Average rating score assigned by the user for park and outdoor attractions. |
| `avg_restaurant_rating` | Float (Continuous) | Average rating score assigned by the user for dining and restaurant establishments. |
| `avg_nightlife_rating` | Float (Continuous) | Average rating score assigned by the user for nightlife and evening entertainment venues. |

---

## 🚀 Getting Started

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd <repository-name>
   ```
2. Install the required dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Open the project notebook in Jupyter Notebook or Google Colab and run the cells sequentially.
