import os
import json
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    print("=== STARTING GVLiD FINALIZATION ===")
    
    # Paths
    dataset_dir = os.path.abspath("datasets/GLVID")
    reports_dir = os.path.abspath("dataset/reports")
    manifests_dir = os.path.abspath("dataset/manifests")
    vis_dir = os.path.abspath("dataset/visualizations")
    
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(manifests_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    
    # 1. Load existing data
    print("Loading all_images.csv and duplicates...")
    df_all = pd.read_csv(os.path.join(manifests_dir, "all_images.csv"))
    df_near_dups = pd.read_csv(os.path.join(reports_dir, "near_duplicates.csv"))
    
    # We will derive folder_class directly from file_path to be absolutely sure
    class_mapping = {
        'black rot': 'Black Rot',
        'esca': 'ESCA',
        'leaf blight': 'Leaf Blight',
        'healthy': 'Healthy'
    }
    
    def get_folder_class(path):
        folder_name = path.split(os.sep)[0].lower()
        return class_mapping.get(folder_name, folder_name.title())
        
    df_all['folder_class'] = df_all['original_path'].apply(get_folder_class)
    
    # 2. Identify Exact Duplicates
    print("Analyzing exact duplicates...")
    sha_groups = df_all.groupby('sha256')['original_path'].apply(list).to_dict()
    
    exact_dup_clusters = []
    cross_class_exact_dups = []
    canonical_map = {}
    is_canonical = {}
    
    dup_cluster_id_counter = 1
    for sha, paths in sha_groups.items():
        # Sort paths for deterministic canonical selection
        paths = sorted(paths)
        canonical_img = paths[0]
        
        for p in paths:
            canonical_map[p] = canonical_img
            is_canonical[p] = (p == canonical_img)
            
        if len(paths) > 1:
            cluster_id = f"DUP_EXACT_{dup_cluster_id_counter:04d}"
            dup_cluster_id_counter += 1
            
            # Check folder classes
            classes_in_group = set(df_all[df_all['original_path'].isin(paths)]['folder_class'])
            
            if len(classes_in_group) > 1:
                cross_class_exact_dups.append({
                    'cluster_id': cluster_id,
                    'image_paths': " | ".join(paths),
                    'folder_labels': " | ".join(classes_in_group),
                    'chosen_label': 'NONE',
                    'decision': 'EXCLUDED_AMBIGUOUS_LABEL',
                    'reason': 'Contradictory folder labels for identical image content'
                })
                
            for p in paths:
                if p != canonical_img:
                    exact_dup_clusters.append({
                        'cluster_id': cluster_id,
                        'canonical_image': canonical_img,
                        'duplicate_image': p,
                        'class': df_all[df_all['original_path'] == p]['folder_class'].iloc[0],
                        'duplicate_count': len(paths)
                    })
                    
    df_exact_clusters = pd.DataFrame(exact_dup_clusters)
    if df_exact_clusters.empty:
        df_exact_clusters = pd.DataFrame(columns=['cluster_id', 'canonical_image', 'duplicate_image', 'class', 'duplicate_count'])
    df_exact_clusters.to_csv(os.path.join(manifests_dir, "exact_duplicate_clusters.csv"), index=False)
    
    df_cross_class_exact = pd.DataFrame(cross_class_exact_dups)
    if df_cross_class_exact.empty:
        df_cross_class_exact = pd.DataFrame(columns=['cluster_id', 'image_paths', 'folder_labels', 'chosen_label', 'decision', 'reason'])
    df_cross_class_exact.to_csv(os.path.join(reports_dir, "cross_class_duplicates.csv"), index=False)
    
    # 3. Analyze Near Duplicates and build graph
    print("Building final content clusters...")
    G = nx.Graph()
    for p in df_all['original_path']:
        G.add_node(p, folder_class=get_folder_class(p))
        
    # Add exact duplicate edges
    for sha, paths in sha_groups.items():
        if len(paths) > 1:
            for i in range(len(paths)):
                for j in range(i+1, len(paths)):
                    G.add_edge(paths[i], paths[j], edge_type='exact')
                    
    # Add near duplicate edges
    cross_class_near_dups = []
    near_dup_cluster_counter = 1
    
    # To assign near_duplicate_cluster_id
    G_near_only = nx.Graph()
    for p in df_all['original_path']:
        G_near_only.add_node(p)
        
    for _, r in df_near_dups.iterrows():
        p1, p2 = r['image1'], r['image2']
        G.add_edge(p1, p2, edge_type='near')
        G_near_only.add_edge(p1, p2)
        
        c1 = get_folder_class(p1)
        c2 = get_folder_class(p2)
        if c1 != c2:
            cross_class_near_dups.append({
                'image_A': p1,
                'image_B': p2,
                'similarity': r.get('threshold_used', 'pHash <= 6'),
                'class_A': c1,
                'class_B': c2,
                'decision': 'EXCLUDED_AMBIGUOUS_LABEL',
                'reason': 'Near-duplicate images have conflicting folder labels'
            })
            
    df_cross_class_near = pd.DataFrame(cross_class_near_dups)
    if df_cross_class_near.empty:
        df_cross_class_near = pd.DataFrame(columns=['image_A', 'image_B', 'similarity', 'class_A', 'class_B', 'decision', 'reason'])
    df_cross_class_near.to_csv(os.path.join(reports_dir, "cross_class_near_duplicates.csv"), index=False)
    
    # Identify near-duplicate cluster IDs
    near_dup_components = list(nx.connected_components(G_near_only))
    near_dup_map = {}
    for cid, comp in enumerate(near_dup_components):
        if len(comp) > 1:
            c_id_str = f"NEAR_DUP_{cid:04d}"
            for p in comp:
                near_dup_map[p] = c_id_str
                
    # 4. Final Content Clusters
    content_components = list(nx.connected_components(G))
    content_cluster_map = {}
    final_classes = {}
    status_map = {}
    reason_map = {}
    
    eligible_canonical_images = []
    
    for cid, comp in enumerate(content_components):
        c_id_str = f"CONTENT_CLUSTER_{cid:05d}"
        classes_in_comp = set([get_folder_class(p) for p in comp])
        
        if len(classes_in_comp) > 1:
            # Conflicting labels in cluster (exact or near)
            cluster_final_class = 'UNKNOWN'
            cluster_status = 'EXCLUDED'
            cluster_reason = 'EXCLUDED_AMBIGUOUS_LABEL: Cross-class duplicate conflict'
        else:
            cluster_final_class = list(classes_in_comp)[0]
            cluster_status = 'ELIGIBLE'
            cluster_reason = 'VALID'
            
        for p in comp:
            content_cluster_map[p] = c_id_str
            final_classes[p] = cluster_final_class
            
            # Image specific status
            if cluster_status == 'EXCLUDED':
                status_map[p] = 'EXCLUDED'
                reason_map[p] = cluster_reason
            elif not is_canonical[p]:
                status_map[p] = 'EXCLUDED'
                reason_map[p] = 'EXCLUDED_DUPLICATE: Non-canonical exact duplicate'
            else:
                status_map[p] = 'ELIGIBLE'
                reason_map[p] = 'VALID'
                eligible_canonical_images.append(p)
                
    # 5. Build Final Manifests
    # Better mapping for exact duplicate cluster ID
    exact_dup_id_map = {}
    for entry in exact_dup_clusters:
        exact_dup_id_map[entry['canonical_image']] = entry['cluster_id']
        exact_dup_id_map[entry['duplicate_image']] = entry['cluster_id']
        
    df_all['duplicate_cluster_id'] = df_all['original_path'].map(exact_dup_id_map)
    df_all['near_duplicate_cluster_id'] = df_all['original_path'].map(near_dup_map)
    df_all['content_cluster_id'] = df_all['original_path'].map(content_cluster_map)
    df_all['final_class'] = df_all['original_path'].map(final_classes)
    df_all['status'] = df_all['original_path'].map(status_map)
    df_all['reason'] = df_all['original_path'].map(reason_map)
    
    out_all_cols = ['image_id', 'original_path', 'folder_class', 'sha256', 'duplicate_cluster_id', 'near_duplicate_cluster_id', 'final_class', 'status', 'reason']
    df_all[out_all_cols].to_csv(os.path.join(manifests_dir, "all_images.csv"), index=False)
    
    df_final_images = df_all[df_all['status'] == 'ELIGIBLE'].copy()
    df_final_images['canonical_path'] = df_final_images['original_path']
    df_final_images['source_folder'] = df_final_images['folder_class']
    out_final_cols = ['image_id', 'canonical_path', 'final_class', 'content_cluster_id', 'source_folder', 'status']
    df_final_images[out_final_cols].to_csv(os.path.join(manifests_dir, "final_images.csv"), index=False)
    
    # 6. Group-Aware Splitting
    print("Creating group-aware splits...")
    # Group eligible images by content_cluster_id
    cluster_groups = []
    for cid, group in df_final_images.groupby('content_cluster_id'):
        cluster_groups.append({
            'cluster_id': cid,
            'size': len(group),
            'class_counts': group['final_class'].value_counts().to_dict(),
            'paths': list(group['original_path'])
        })
        
    # Sort descending by size
    cluster_groups.sort(key=lambda x: x['size'], reverse=True)
    np.random.seed(42)
    # Shuffle all clusters first, then stable sort by size.
    np.random.shuffle(cluster_groups)
    cluster_groups.sort(key=lambda x: x['size'], reverse=True)
    
    class_totals = df_final_images['final_class'].value_counts().to_dict()
    target_ratios = {'train': 0.70, 'val': 0.15, 'test': 0.15}
    split_counts = {cls: {'train': 0, 'val': 0, 'test': 0} for cls in class_totals}
    split_assignments = {}
    
    for c in cluster_groups:
        best_split = None
        best_score = float('inf')
        for s in ['train', 'val', 'test']:
            score = 0.0
            for cls, tot in class_totals.items():
                cnt = c['class_counts'].get(cls, 0)
                curr = split_counts[cls][s]
                targ = tot * target_ratios[s]
                if targ > 0:
                    diff = ((curr + cnt) - targ) / targ
                else:
                    diff = 0
                score += diff ** 2
            if score < best_score:
                best_score = score
                best_split = s
                
        for p in c['paths']:
            split_assignments[p] = best_split
        for cls, cnt in c['class_counts'].items():
            split_counts[cls][best_split] += cnt
            
    df_final_images['split'] = df_final_images['original_path'].map(split_assignments)
    
    df_train = df_final_images[df_final_images['split'] == 'train']
    df_val = df_final_images[df_final_images['split'] == 'val']
    df_test = df_final_images[df_final_images['split'] == 'test']
    
    df_train[out_final_cols].to_csv(os.path.join(manifests_dir, "train.csv"), index=False)
    df_val[out_final_cols].to_csv(os.path.join(manifests_dir, "validation.csv"), index=False)
    df_test[out_final_cols].to_csv(os.path.join(manifests_dir, "internal_test.csv"), index=False)
    
    # 7. Final Split Report
    split_report = pd.crosstab(df_final_images['final_class'], df_final_images['split'])
    # Ensure all columns exist
    for col in ['train', 'val', 'test']:
        if col not in split_report.columns:
            split_report[col] = 0
    split_report['Total'] = split_report.sum(axis=1)
    split_report = split_report[['train', 'val', 'test', 'Total']]
    split_report.rename(columns={'train': 'Train', 'val': 'Validation', 'test': 'Test'}, inplace=True)
    split_report.to_csv(os.path.join(reports_dir, "final_split_report.csv"))
    
    # 8. Leakage Verification
    print("Verifying leakage constraints...")
    train_paths = set(df_train['original_path'])
    val_paths = set(df_val['original_path'])
    test_paths = set(df_test['original_path'])
    
    train_shas = set(df_train['sha256'])
    val_shas = set(df_val['sha256'])
    test_shas = set(df_test['sha256'])
    
    train_clusters = set(df_train['content_cluster_id'])
    val_clusters = set(df_val['content_cluster_id'])
    test_clusters = set(df_test['content_cluster_id'])
    
    sha_leak = False
    cluster_leak = False
    
    sha_leak = len(train_shas.intersection(val_shas)) > 0 or len(train_shas.intersection(test_shas)) > 0 or len(val_shas.intersection(test_shas)) > 0
    cluster_leak = len(train_clusters.intersection(val_clusters)) > 0 or len(train_clusters.intersection(test_clusters)) > 0 or len(val_clusters.intersection(test_clusters)) > 0
    
    val_classes = set(df_val['final_class'])
    test_classes = set(df_test['final_class'])
    classes_missing = len(val_classes) < 4 or len(test_classes) < 4
    
    with open(os.path.join(reports_dir, "final_leakage_check.txt"), "w", encoding='utf-8') as f:
        f.write("=== FINAL LEAKAGE VERIFICATION ===\n\n")
        f.write(f"A. SHA-256 Overlap Check: {'FAIL' if sha_leak else 'PASS'}\n")
        f.write(f"   Train ∩ Val: {len(train_shas.intersection(val_shas))}\n")
        f.write(f"   Train ∩ Test: {len(train_shas.intersection(test_shas))}\n")
        f.write(f"   Val ∩ Test: {len(val_shas.intersection(test_shas))}\n\n")
        
        f.write(f"B. Content-Cluster Overlap Check: {'FAIL' if cluster_leak else 'PASS'}\n")
        f.write(f"   Train ∩ Val: {len(train_clusters.intersection(val_clusters))}\n")
        f.write(f"   Train ∩ Test: {len(train_clusters.intersection(test_clusters))}\n")
        f.write(f"   Val ∩ Test: {len(val_clusters.intersection(test_clusters))}\n\n")
        
        f.write(f"C. Validation/Test Class Diversity: {'FAIL' if classes_missing else 'PASS'}\n")
        f.write(f"   Validation Classes: {len(val_classes)}/4\n")
        f.write(f"   Test Classes: {len(test_classes)}/4\n\n")
        
        if sha_leak or cluster_leak or classes_missing:
            f.write("OVERALL RESULT: FAIL (Leakage or imbalance detected)\n")
        else:
            f.write("OVERALL RESULT: PASS\n")
            
    # 9. Visualizations
    print("Generating visualizations...")
    sns.set_theme(style="whitegrid")
    
    # Class dist
    fig, ax = plt.subplots(figsize=(8, 5))
    class_counts = df_final_images['final_class'].value_counts()
    class_counts.plot(kind='bar', color='#4c72b0', ax=ax)
    ax.set_title("Final Eligible Images by Class", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Target Class", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, "final_class_distribution.png"), dpi=300)
    plt.close()
    
    # Split dist
    fig, ax = plt.subplots(figsize=(8, 5))
    split_plot = split_report[['Train', 'Validation', 'Test']]
    split_plot.plot(kind='bar', stacked=True, color=['#1f77b4', '#ff7f0e', '#2ca02c'], ax=ax)
    ax.set_title("Final Split Distribution", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    plt.xticks(rotation=0)
    plt.legend(title="Split")
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, "final_split_distribution.png"), dpi=300)
    plt.close()

    excluded_count = len(df_all[df_all['status'] == 'EXCLUDED'])
    print(f"\nFinal Statistics:")
    print(f"Total Original Images: {len(df_all)}")
    print(f"Canonical Unique Images: {len(eligible_canonical_images)}")
    print(f"Excluded Images (Ambiguous/Duplicates): {excluded_count}")
    print(f"Final Eligible Images: {len(df_final_images)}")
    print(f"Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
    
    if sha_leak or cluster_leak or classes_missing:
        print("\nDATASET NOT READY FOR TRAINING")
    else:
        print("\nGVLiD DATASET READY FOR TRAINING")

if __name__ == '__main__':
    main()
