import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import seaborn as sns

class KMeansClustering:
    """K-Means clustering on gaming study data."""
    
    def __init__(self, processed_data_path='processed_data.csv'):
        """
        Initialize the clustering model.
        
        Args:
            processed_data_path: Path to the processed data CSV file
        """
        self.processed_data_path = processed_data_path
        self.df = None
        self.df_selected = None
        self.scaler = StandardScaler()
        self.df_scaled = None
        self.kmeans = None
        self.clusters = None
        
    def load_data(self):
        """Load the processed data."""
        print("Loading processed data...")
        self.df = pd.read_csv(self.processed_data_path)
        print(f"Data loaded: {self.df.shape}")
        print(f"Columns available: {list(self.df.columns)}")
        
    def select_features(self):
        """
        Select specific features for clustering.
        Features: Hours, Age, earnings, whyplay, Gender, Work, Degree, Playstyle
        """
        print("\n Selecting features for clustering...")
        
        # Features to select (handle different naming conventions)
        feature_names = ['Hours', 'Age', 'earnings', 'whyplay', 'Gender', 'Work', 'Degree', 'Playstyle']
        
        # Find which columns match these features (accounting for one-hot encoding)
        selected_cols = []
        
        # Numerical features
        for col in ['Hours', 'Age']:
            if col in self.df.columns:
                selected_cols.append(col)
                print(f"  [+] Found: {col}")
        
        # Categorical features (one-hot encoded)
        for feature_base in ['earnings', 'whyplay', 'Gender', 'Work', 'Degree', 'Playstyle']:
            matching_cols = [col for col in self.df.columns if col.startswith(feature_base + '_') or col == feature_base]
            if matching_cols:
                selected_cols.extend(matching_cols)
                print(f"  [+] Found {feature_base}: {matching_cols}")
        
        self.df_selected = self.df[selected_cols]
        print(f"\nSelected features shape: {self.df_selected.shape}")
        print(f"Selected columns: {list(self.df_selected.columns)}")
        
        return self.df_selected
    
    def scale_features(self):
        """Scale the features using StandardScaler."""
        print("\nScaling features...")
        self.df_scaled = self.scaler.fit_transform(self.df_selected)
        print(f"Scaled data shape: {self.df_scaled.shape}")
        
    def find_optimal_k(self, k_range=range(2, 11)):
        """
        Find optimal number of clusters using Elbow method and Silhouette score.
        
        Args:
            k_range: Range of k values to test
        """
        print("\nFinding optimal number of clusters...")
        
        inertias = []
        silhouette_scores = []
        davies_bouldin_scores = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.df_scaled)
            
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.df_scaled, kmeans.labels_))
            davies_bouldin_scores.append(davies_bouldin_score(self.df_scaled, kmeans.labels_))
        
        # Plot results
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Elbow plot
        axes[0].plot(k_range, inertias, 'bo-')
        axes[0].set_xlabel('Number of Clusters (k)')
        axes[0].set_ylabel('Inertia')
        axes[0].set_title('Elbow Method')
        axes[0].grid(True)
        
        # Silhouette score plot
        axes[1].plot(k_range, silhouette_scores, 'go-')
        axes[1].set_xlabel('Number of Clusters (k)')
        axes[1].set_ylabel('Silhouette Score')
        axes[1].set_title('Silhouette Score (higher is better)')
        axes[1].grid(True)
        
        # Davies-Bouldin Index plot
        axes[2].plot(k_range, davies_bouldin_scores, 'ro-')
        axes[2].set_xlabel('Number of Clusters (k)')
        axes[2].set_ylabel('Davies-Bouldin Index')
        axes[2].set_title('Davies-Bouldin Index (lower is better)')
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.savefig('optimal_k_analysis.png', dpi=300, bbox_inches='tight')
        print("[+] Saved optimal k analysis to 'optimal_k_analysis.png'")
        plt.show()
        
        # Print metrics
        print("\nMetrics for different k values:")
        print(f"{'k':<5} {'Inertia':<15} {'Silhouette':<15} {'Davies-Bouldin':<15}")
        print("-" * 50)
        for i, k in enumerate(k_range):
            print(f"{k:<5} {inertias[i]:<15.2f} {silhouette_scores[i]:<15.4f} {davies_bouldin_scores[i]:<15.4f}")
        
        return inertias, silhouette_scores, davies_bouldin_scores
    
    def fit(self, n_clusters=3):
        """
        Fit K-Means clustering model.
        
        Args:
            n_clusters: Number of clusters
        """
        print(f"\nFitting K-Means with {n_clusters} clusters...")
        
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.clusters = self.kmeans.fit_predict(self.df_scaled)
        
        # Add cluster labels to original selected dataframe
        self.df_selected['Cluster'] = self.clusters
        
        print(f"[+] K-Means fitted")
        print(f"\nCluster distribution:")
        print(self.df_selected['Cluster'].value_counts().sort_index())
        
        # Calculate metrics
        silhouette = silhouette_score(self.df_scaled, self.clusters)
        davies_bouldin = davies_bouldin_score(self.df_scaled, self.clusters)
        
        print(f"\nClustering Metrics:")
        print(f"  Silhouette Score: {silhouette:.4f} (range: -1 to 1, higher is better)")
        print(f"  Davies-Bouldin Index: {davies_bouldin:.4f} (lower is better)")
        
        return self.clusters
    
    def analyze_clusters(self):
        """Analyze cluster characteristics."""
        print("\n" + "=" * 70)
        print("CLUSTER ANALYSIS")
        print("=" * 70)
        
        # Analyze each cluster
        for cluster_id in sorted(self.df_selected['Cluster'].unique()):
            cluster_data = self.df_selected[self.df_selected['Cluster'] == cluster_id]
            print(f"\n{'='*70}")
            print(f"Cluster {cluster_id} (Size: {len(cluster_data)} players, {len(cluster_data)/len(self.df_selected)*100:.1f}%)")
            print(f"{'='*70}")
            
            # Numerical features
            print("\nNumerical Features:")
            for col in ['Hours', 'Age']:
                if col in cluster_data.columns:
                    mean_val = cluster_data[col].mean()
                    std_val = cluster_data[col].std()
                    print(f"  • {col:15} Mean: {mean_val:7.2f}  |  Std Dev: {std_val:7.2f}")
            
            # Categorical features
            print("\nMost Frequent Categories:")
            
            # Map of feature base names to their one-hot encoded columns
            feature_mapping = {
                'earnings': [col for col in cluster_data.columns if col.startswith('earnings_')],
                'whyplay': [col for col in cluster_data.columns if col.startswith('whyplay_')],
                'Gender': [col for col in cluster_data.columns if col.startswith('Gender_')],
                'Work': [col for col in cluster_data.columns if col.startswith('Work_')],
                'Degree': [col for col in cluster_data.columns if col.startswith('Degree_')],
                'Playstyle': [col for col in cluster_data.columns if col.startswith('Playstyle_')]
            }
            
            for feature_name, cols in feature_mapping.items():
                if cols:
                    # Find most frequent category
                    # Sum the one-hot encoded values to find which is most common
                    max_col = None
                    max_count = 0
                    max_pct = 0
                    
                    for col in cols:
                        count = cluster_data[col].sum()
                        if count > max_count:
                            max_count = count
                            max_col = col
                            max_pct = (count / len(cluster_data)) * 100
                    
                    if max_col:
                        # Extract category name from column
                        category_name = max_col.replace(feature_name + '_', '')
                        print(f"  • {feature_name:15} {category_name:40} ({max_pct:5.1f}%)")
    
    def label_clusters(self):
        """
        Assign meaningful labels to clusters based on their characteristics.
        """
        print("\n" + "=" * 70)
        print("ASSIGNING CLUSTER LABELS")
        print("=" * 70)
        
        cluster_labels = {}
        label_descriptions = {}
        
        for cluster_id in sorted(self.df_selected['Cluster'].unique()):
            cluster_data = self.df_selected[self.df_selected['Cluster'] == cluster_id]
            avg_hours = cluster_data['Hours'].mean()
            avg_age = cluster_data['Age'].mean()
            
            # Find Work status
            work_cols = [col for col in cluster_data.columns if col.startswith('Work_')]
            max_work = None
            max_work_pct = 0
            for col in work_cols:
                pct = (cluster_data[col].sum() / len(cluster_data)) * 100
                if pct > max_work_pct:
                    max_work = col.replace('Work_', '')
                    max_work_pct = pct
            
            # Assign labels based on characteristics
            if 'Unemployed' in max_work:
                label = "Focused Players"
                description = "Dedicated gamers between jobs, high playtime, skill-focused"
            elif 'college' in max_work.lower():
                label = "College Gamers"
                description = "College students, moderate playtime, balanced lifestyle"
            elif 'school' in max_work.lower():
                label = "Young Students"
                description = "High school students, youngest demographic, consistent engagement"
            else:
                label = f"Group {cluster_id}"
                description = "Gaming community segment"
            
            cluster_labels[cluster_id] = label
            label_descriptions[cluster_id] = description
            
            print(f"\nCluster {cluster_id}: {label}")
            print(f"  Description: {description}")
            print(f"  Characteristics: {avg_hours:.1f} hrs/week, Age {avg_age:.1f} yrs, {max_work} ({max_work_pct:.0f}%)")
        
        # Add labels to dataframe
        self.df_selected['Cluster_Label'] = self.df_selected['Cluster'].map(cluster_labels)
        
        print("\n[+] Cluster labels assigned")
        
        return cluster_labels, label_descriptions
    
    def save_results(self, output_file='clustering_results.csv'):
        """Save clustering results."""
        self.df_selected.to_csv(output_file, index=False)
        print(f"\n[+] Clustering results saved to '{output_file}'")
    
    def run_full_pipeline(self, n_clusters=3):
        """
        Run the complete clustering pipeline.
        
        Args:
            n_clusters: Number of clusters for K-Means
        """
        print("=" * 70)
        print("K-MEANS CLUSTERING PIPELINE")
        print("=" * 70)
        
        self.load_data()
        self.select_features()
        self.scale_features()
        self.find_optimal_k()
        self.fit(n_clusters=n_clusters)
        self.analyze_clusters()
        self.label_clusters()
        self.save_results()
        
        print("\n" + "=" * 70)
        print("[+] CLUSTERING PIPELINE COMPLETE")
        print("=" * 70)


if __name__ == "__main__":
    # Initialize and run clustering
    clusterer = KMeansClustering(processed_data_path='processed_data.csv')
    
    # Run full pipeline with 3 clusters (you can adjust this)
    clusterer.run_full_pipeline(n_clusters=3)
