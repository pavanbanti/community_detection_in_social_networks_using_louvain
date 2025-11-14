"""
run_community_detection.py
Community detection pipeline using Louvain method.

Place your CSV in the same folder and name it 'live.csv' (or change DATA_PATH below).
"""

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import networkx as nx
import matplotlib.pyplot as plt
import community as community_louvain  # python-louvain


def load_data(path):
    df = pd.read_csv(path)
    # Keep only required columns, change if your csv has different names
    cols = ['status_id', 'status_type', 'num_reactions', 'num_comments', 'num_shares',
            'num_likes', 'num_loves', 'num_wows', 'num_hahas', 'num_sads', 'num_angrys']
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    return df[cols].copy()


def preprocess(df):
    # encode status_type
    df['status_type_encoded'] = df['status_type'].astype('category').cat.codes
    features = df[['status_type_encoded', 'num_reactions', 'num_comments', 'num_shares',
                   'num_likes', 'num_loves', 'num_wows', 'num_hahas', 'num_sads', 'num_angrys']].fillna(0)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    return scaled


def build_graph_threshold(df, scaled_features, threshold=0.9):
    """Build full similarity graph using threshold. Use only for small N (N \u2264 2000)."""
    sim = cosine_similarity(scaled_features)
    G = nx.Graph()
    for _, row in df.iterrows():
        G.add_node(row['status_id'], status_type=row['status_type'])
    n = sim.shape[0]
    for i in range(n):
        for j in range(i+1, n):
            if sim[i, j] > threshold:
                G.add_edge(df.at[i, 'status_id'], df.at[j, 'status_id'], weight=float(sim[i, j]))
    return G


def build_graph_knn(df, scaled_features, k=10):
    """Build k-NN graph: each node connects to its top-k most similar neighbors.
    This scales much better (O(N log N) for neighbor search with proper algorithm).
    """
    n = scaled_features.shape[0]
    nbrs = NearestNeighbors(n_neighbors=min(k+1, n), metric='cosine').fit(scaled_features)
    distances, indices = nbrs.kneighbors(scaled_features)  # distances are cosine distances
    G = nx.Graph()
    for _, row in df.iterrows():
        G.add_node(row['status_id'], status_type=row['status_type'])
    for i in range(n):
        for idx_j, dist in zip(indices[i, 1:], distances[i, 1:]):  # skip self (first)
            j = int(idx_j)
            sim = 1 - float(dist)  # cosine similarity = 1 - cosine_distance
            u = df.at[i, 'status_id']
            v = df.at[j, 'status_id']
            # add edge with max weight if multiple entries appear (undirected)
            if G.has_edge(u, v):
                if G[u][v].get('weight', 0) < sim:
                    G[u][v]['weight'] = sim
            else:
                G.add_edge(u, v, weight=sim)
    return G


def run_louvain(G, weight='weight', resolution=1.0):
    # returns dict: node -> community_id
    partition = community_louvain.best_partition(G, weight=weight, resolution=resolution)
    return partition


def save_partition(df, partition, out_csv='partition_assignments.csv'):
    # create dataframe of assignments
    assign = pd.DataFrame(list(partition.items()), columns=['status_id', 'community_id'])
    assign.to_csv(out_csv, index=False)
    print(f"Saved community assignments to {out_csv}")


def plot_graph(G, partition, out_png='communities.png', max_nodes_plot=500):
    # If graph is large, sample nodes for plotting
    n = G.number_of_nodes()
    if n > max_nodes_plot:
        print(f"Graph has {n} nodes; plotting a sampled subgraph of {max_nodes_plot} nodes.")
        sampled_nodes = np.random.choice(list(G.nodes()), size=max_nodes_plot, replace=False)
        H = G.subgraph(sampled_nodes).copy()
        # map partition for H
        part_list = [partition.get(n, -1) for n in H.nodes()]
    else:
        H = G
        part_list = [partition.get(n, -1) for n in H.nodes()]

    pos = nx.spring_layout(H, seed=42)
    plt.figure(figsize=(12, 8))
    unique_comms = list(set(part_list))
    # color by community id
    cmap = plt.get_cmap('tab20')
    colors = [unique_comms.index(partition.get(n, -1)) for n in H.nodes()]
    nx.draw_networkx_nodes(H, pos, node_size=50, node_color=colors, cmap=cmap)
    nx.draw_networkx_edges(H, pos, alpha=0.3)
    plt.title("Louvain Communities (sampled view)" if n > max_nodes_plot else "Louvain Communities")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Saved graph visualization to {out_png}")


def main(args):
    print("Loading data:", args.data)
    df = load_data(args.data)
    print("Rows loaded:", len(df))
    scaled = preprocess(df)

    if args.method == 'threshold':
        print(f"Building graph using threshold={args.threshold} (works best for small datasets)")
        G = build_graph_threshold(df, scaled, threshold=args.threshold)
    else:
        print(f"Building k-NN graph with k={args.k}")
        G = build_graph_knn(df, scaled, k=args.k)

    print("Graph:", G.number_of_nodes(), "nodes,", G.number_of_edges(), "edges")

    if G.number_of_nodes() == 0:
        print("Graph has no nodes. Exiting.")
        return

    print("Running Louvain method...")
    partition = run_louvain(G, resolution=args.resolution)
    n_comms = len(set(partition.values()))
    print("Detected communities:", n_comms)

    save_partition(df, partition, out_csv=args.out_csv)
    plot_graph(G, partition, out_png=args.out_png, max_nodes_plot=args.max_plot)

    # show sample assignments
    print("Sample assignments (first 10):")
    for i, (node, comm) in enumerate(partition.items()):
        print(node, comm)
        if i >= 9:
            break

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='live.csv', help='CSV file path (default: live.csv)')
    parser.add_argument('--method', choices=['threshold', 'knn'], default='knn', help='Graph construction method')
    parser.add_argument('--threshold', type=float, default=0.9, help='Similarity threshold (for threshold method)')
    parser.add_argument('--k', type=int, default=10, help='k for k-NN graph (for knn method)')
    parser.add_argument('--resolution', type=float, default=1.0, help='Louvain resolution parameter')
    parser.add_argument('--out-csv', type=str, default='partition_assignments.csv', help='output csv for partitions')
    parser.add_argument('--out-png', type=str, default='communities.png', help='output image for graph')
    parser.add_argument('--max-plot', type=int, default=500, help='max nodes to plot (sample if larger)')
    args = parser.parse_args()
    main(args)
