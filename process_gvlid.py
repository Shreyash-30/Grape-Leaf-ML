import os
import json
import hashlib
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageStat
import imagehash
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import networkx as nx
from concurrent.futures import ThreadPoolExecutor

def process_single_file(item, dataset_dir, meta_by_filename, class_mapping):
    full_path, rel_path, file = item
    folder_name = rel_path.split(os.sep)[0].lower()
    folder_class = class_mapping.get(folder_name, folder_name.title())
    
    meta = meta_by_filename.get(file, {})
    meta_id = meta.get('Image_ID', '')
    meta_disease = meta.get('Disease_Type', '')
    meta_vineyard = meta.get('Location', {}).get('Vineyard', 'Unknown')
    meta_lat = meta.get('Location', {}).get('GPS', {}).get('Latitude', None)
    meta_lon = meta.get('Location', {}).get('GPS', {}).get('Longitude', None)
    meta_time = meta.get('Environmental_Conditions', {}).get('Time_of_Capture', '')
    meta_lighting = meta.get('Environmental_Conditions', {}).get('Lighting', '')
    meta_weather = meta.get('Environmental_Conditions', {}).get('Weather', '')
    meta_device = meta.get('Device_Specifications', {}).get('Device_Name', '')
    
    label_issue = None
    if meta_disease and meta_disease.strip() != folder_class:
        label_issue = {
            'image_path': rel_path,
            'folder_class': folder_class,
            'metadata_disease': meta_disease,
            'issue': 'Folder class and metadata Disease_Type mismatch'
        }
        
    assigned_class = folder_class
    file_size = os.path.getsize(full_path)
    ext = os.path.splitext(file)[1].lower()
    
    sha256_hash = hashlib.sha256()
    with open(full_path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            sha256_hash.update(chunk)
    sha256_str = sha256_hash.hexdigest()
    
    is_corrupt = False
    problem_type = None
    problem_details = None
    width, height, channels = 0, 0, 0
    phash_str, dhash_str, ahash_str = "", "", ""
    phash_int, dhash_int = 0, 0
    
    try:
        with Image.open(full_path) as img:
            img.verify()
        
        with Image.open(full_path) as img:
            width, height = img.size
            mode = img.mode
            
            if mode == 'RGB':
                channels = 3
            elif mode == 'RGBA':
                channels = 4
            elif mode == 'L':
                channels = 1
            else:
                channels = len(img.getbands())
            
            if width < 32 or height < 32:
                is_corrupt = True
                problem_type = "Extremely Small Image"
                problem_details = f"Dimensions {width}x{height} below minimum threshold"
            
            img_rgb = img.convert('RGB')
            stat = ImageStat.Stat(img_rgb)
            std_dev = np.mean(stat.stddev)
            if std_dev < 3.0:
                is_corrupt = True
                problem_type = "Blank / Near-blank Image"
                problem_details = f"Average channel std dev = {std_dev:.2f}"
            
            ph_obj = imagehash.phash(img_rgb)
            dh_obj = imagehash.dhash(img_rgb)
            ah_obj = imagehash.average_hash(img_rgb)
            
            phash_str = str(ph_obj)
            dhash_str = str(dh_obj)
            ahash_str = str(ah_obj)
            
            phash_int = int(phash_str, 16)
            dhash_int = int(dhash_str, 16)

    except Exception as e:
        is_corrupt = True
        problem_type = "Corrupted / Unreadable File"
        problem_details = str(e)
        
    invalid_record = None
    if is_corrupt:
        invalid_record = {
            'image_path': rel_path,
            'problem': problem_type,
            'details': problem_details
        }
        
    img_record = {
        'image_id': meta_id if meta_id else os.path.splitext(file)[0],
        'file_name': file,
        'file_path': rel_path,
        'full_path': full_path,
        'class': assigned_class,
        'width': width,
        'height': height,
        'channels': channels,
        'extension': ext,
        'file_size': file_size,
        'sha256': sha256_str,
        'phash': phash_str,
        'dhash': dhash_str,
        'ahash': ahash_str,
        'phash_int': phash_int,
        'dhash_int': dhash_int,
        'vineyard': meta_vineyard,
        'latitude': meta_lat,
        'longitude': meta_lon,
        'time_of_capture': meta_time,
        'lighting': meta_lighting,
        'weather': meta_weather,
        'device_name': meta_device,
        'is_valid': not is_corrupt
    }
    
    return img_record, invalid_record, label_issue

def main():
    start_time = time.time()
    print("=== STARTING GVLiD DATASET AUDIT AND PROCESSING ===")
    
    dataset_dir = os.path.abspath("datasets/GLVID")
    metadata_path = os.path.join(dataset_dir, "metadata.json")
    
    out_manifests_dir = os.path.abspath("dataset/manifests")
    out_reports_dir = os.path.abspath("dataset/reports")
    out_vis_dir = os.path.abspath("dataset/visualizations")
    
    os.makedirs(out_manifests_dir, exist_ok=True)
    os.makedirs(out_reports_dir, exist_ok=True)
    os.makedirs(out_vis_dir, exist_ok=True)
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata_list = json.load(f)
    
    meta_by_filename = {entry.get('image_filename', '').strip(): entry for entry in metadata_list if entry.get('image_filename')}
            
    class_mapping = {
        'black rot': 'Black Rot',
        'esca': 'ESCA',
        'leaf blight': 'Leaf Blight',
        'healthy': 'Healthy'
    }
    
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    all_files = []
    for root, dirs, files in os.walk(dataset_dir):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in valid_exts:
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, dataset_dir)
                all_files.append((full_path, rel_path, file))
                
    image_data = []
    invalid_records = []
    label_issues = []
    
    max_workers = min(32, (os.cpu_count() or 4) * 4)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_file, item, dataset_dir, meta_by_filename, class_mapping) for item in all_files]
        for f in futures:
            img_rec, inv_rec, lbl_iss = f.result()
            image_data.append(img_rec)
            if inv_rec:
                invalid_records.append(inv_rec)
            if lbl_iss:
                label_issues.append(lbl_iss)
                
    df_all = pd.DataFrame(image_data)
    
    # Save all_images.csv
    df_manifest = df_all.drop(columns=['full_path', 'phash', 'dhash', 'ahash', 'phash_int', 'dhash_int', 'is_valid'])
    df_manifest.to_csv(os.path.join(out_manifests_dir, "all_images.csv"), index=False)
    
    # Save invalid_images.csv
    df_invalid = pd.DataFrame(invalid_records)
    if df_invalid.empty:
        df_invalid = pd.DataFrame(columns=['image_path', 'problem', 'details'])
    df_invalid.to_csv(os.path.join(out_reports_dir, "invalid_images.csv"), index=False)
    
    # Save label_issues.csv
    df_labels = pd.DataFrame(label_issues)
    if df_labels.empty:
        df_labels = pd.DataFrame(columns=['image_path', 'folder_class', 'metadata_disease', 'issue'])
    df_labels.to_csv(os.path.join(out_reports_dir, "label_issues.csv"), index=False)

    # 4. EXACT DUPLICATES
    sha_groups = defaultdict(list)
    for idx, row in df_all.iterrows():
        sha_groups[row['sha256']].append(row)
        
    duplicate_records = []
    dup_group_counter = 1
    exact_dup_map = {}
    
    for sha, rows in sha_groups.items():
        if len(rows) > 1:
            grp_id = f"DUP_EXACT_{dup_group_counter:04d}"
            classes_in_group = set(r['class'] for r in rows)
            cross_class = len(classes_in_group) > 1
            for r in rows:
                exact_dup_map[r['file_path']] = grp_id
                duplicate_records.append({
                    'duplicate_group_id': grp_id,
                    'image_path': r['file_path'],
                    'sha256': sha,
                    'class': r['class'],
                    'vineyard': r['vineyard'],
                    'cross_class': cross_class
                })
            dup_group_counter += 1
            
    df_duplicates = pd.DataFrame(duplicate_records)
    if df_duplicates.empty:
        df_duplicates = pd.DataFrame(columns=['duplicate_group_id', 'image_path', 'sha256', 'class', 'vineyard', 'cross_class'])
    df_duplicates.to_csv(os.path.join(out_reports_dir, "duplicates.csv"), index=False)

    # 5. NEAR-DUPLICATES
    valid_df = df_all[df_all['is_valid']].copy().reset_index(drop=True)
    
    phash_ints = valid_df['phash_int'].values
    dhash_ints = valid_df['dhash_int'].values
    paths = valid_df['file_path'].values
    classes = valid_df['class'].values
    vineyards = valid_df['vineyard'].values
    
    THRESHOLD = 6
    near_dup_pairs = []
    n_valid = len(valid_df)
    
    for i in range(n_valid):
        ph_i = phash_ints[i]
        dh_i = dhash_ints[i]
        for j in range(i + 1, n_valid):
            dist_p = (ph_i ^ phash_ints[j]).bit_count()
            if dist_p <= THRESHOLD:
                dist_d = (dh_i ^ dhash_ints[j]).bit_count()
                near_dup_pairs.append({
                    'image1': paths[i],
                    'image2': paths[j],
                    'class1': classes[i],
                    'class2': classes[j],
                    'vineyard1': vineyards[i],
                    'vineyard2': vineyards[j],
                    'phash_distance': dist_p,
                    'dhash_distance': dist_d,
                    'threshold_used': f"pHash Hamming distance <= {THRESHOLD} (64-bit hash)"
                })

    df_near_dups = pd.DataFrame(near_dup_pairs)
    if df_near_dups.empty:
        df_near_dups = pd.DataFrame(columns=['image1', 'image2', 'class1', 'class2', 'vineyard1', 'vineyard2', 'phash_distance', 'dhash_distance', 'threshold_used'])
    df_near_dups.to_csv(os.path.join(out_reports_dir, "near_duplicates.csv"), index=False)

    # 6, 7 & 8. GROUP-AWARE STRATIFIED SPLIT ON IMAGE CONTENT CLUSTERS
    G_img = nx.Graph()
    for path in valid_df['file_path']:
        G_img.add_node(path)

    for sha, rows in sha_groups.items():
        if len(rows) > 1:
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    G_img.add_edge(rows[i]['file_path'], rows[j]['file_path'])

    for pair in near_dup_pairs:
        G_img.add_edge(pair['image1'], pair['image2'])

    clusters = list(nx.connected_components(G_img))

    cluster_info = []
    for cid, cnodes in enumerate(clusters):
        c_df = valid_df[valid_df['file_path'].isin(cnodes)]
        c_counts = c_df['class'].value_counts().to_dict()
        cluster_info.append({
            'cluster_id': cid,
            'nodes': list(cnodes),
            'size': len(cnodes),
            'class_counts': c_counts
        })

    # Stratified group packing into Train (70%), Val (15%), Internal Test (15%)
    np.random.seed(42)
    cluster_info.sort(key=lambda x: x['size'], reverse=True)

    class_totals = valid_df['class'].value_counts().to_dict()
    target_ratios = {'train': 0.70, 'val': 0.15, 'test': 0.15}
    split_counts = {cls: {'train': 0, 'val': 0, 'test': 0} for cls in class_totals}
    split_clusters = {'train': [], 'val': [], 'test': []}

    for c in cluster_info:
        best_split = None
        best_score = float('inf')
        for s in ['train', 'val', 'test']:
            score = 0.0
            for cls, tot in class_totals.items():
                cnt = c['class_counts'].get(cls, 0)
                curr = split_counts[cls][s]
                targ = tot * target_ratios[s]
                # Normalized squared error relative to target ratio
                diff = ((curr + cnt) - targ) / (targ + 1e-5)
                score += diff ** 2
            if score < best_score:
                best_score = score
                best_split = s
        split_clusters[best_split].append(c)
        for cls, cnt in c['class_counts'].items():
            split_counts[cls][best_split] += cnt

    split_assignment = {}
    for split, clist in split_clusters.items():
        for c in clist:
            for p in c['nodes']:
                split_assignment[p] = split

    valid_df['split'] = valid_df['file_path'].map(split_assignment)
    valid_df['split'] = valid_df['split'].replace({'test': 'internal_test'})

    train_df = valid_df[valid_df['split'] == 'train'].drop(columns=['full_path', 'phash', 'dhash', 'ahash', 'phash_int', 'dhash_int', 'is_valid'])
    val_df = valid_df[valid_df['split'] == 'val'].drop(columns=['full_path', 'phash', 'dhash', 'ahash', 'phash_int', 'dhash_int', 'is_valid'])
    test_df = valid_df[valid_df['split'] == 'internal_test'].drop(columns=['full_path', 'phash', 'dhash', 'ahash', 'phash_int', 'dhash_int', 'is_valid'])

    train_df.to_csv(os.path.join(out_manifests_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(out_manifests_dir, "validation.csv"), index=False)
    test_df.to_csv(os.path.join(out_manifests_dir, "internal_test.csv"), index=False)

    # Save Leakage Report
    train_paths = set(train_df['file_path'])
    val_paths = set(val_df['file_path'])
    test_paths = set(test_df['file_path'])
    
    # Check duplicate cluster leakage across splits
    cluster_leakage = 0
    for c in cluster_info:
        splits_for_cluster = set(valid_df[valid_df['file_path'].isin(c['nodes'])]['split'])
        if len(splits_for_cluster) > 1:
            cluster_leakage += 1

    with open(os.path.join(out_reports_dir, "leakage_report.txt"), 'w', encoding='utf-8') as f:
        f.write("=== DATA LEAKAGE ANALYSIS REPORT ===\n\n")
        f.write(f"Total Images Analyzed: {len(df_all)}\n")
        f.write(f"Valid Images: {len(valid_df)}\n")
        f.write(f"Invalid Images: {len(df_invalid)}\n\n")
        
        f.write("--- LEAKAGE RISKS IDENTIFIED & PREVENTED ---\n")
        f.write("1. Exact Duplicate Leakage:\n")
        f.write(f"   - Total exact duplicate entries: {len(duplicate_records)} across {dup_group_counter-1} duplicate groups.\n")
        f.write("   - Mitigation: Connected component content-grouping ensures ALL exact duplicates reside in the SAME split.\n\n")
        
        f.write("2. Near-Duplicate (Perceptual) Leakage:\n")
        f.write(f"   - Total near-duplicate pairs identified: {len(near_dup_pairs)} (pHash distance <= {THRESHOLD}).\n")
        f.write("   - Mitigation: Graph connected components merged near-duplicates into identical atomic clusters.\n\n")
        
        f.write("3. Metadata / Vineyard Leakage:\n")
        f.write("   - Analysis revealed exact duplicates span across multiple Vineyard IDs in metadata.json.\n")
        f.write("   - Grouping by Image Content Clusters prevents duplicate images from appearing in both train and evaluation sets.\n\n")
        
        f.write(f"Cluster Leakage Across Splits: {cluster_leakage} clusters\n")
        if cluster_leakage == 0:
            f.write("VERIFICATION RESULT: PASSED! Zero duplicate/near-duplicate leakage across Train, Validation, and Test.\n")
        else:
            f.write("VERIFICATION RESULT: FAILED! Overlapping clusters detected.\n")

    # Save Summary Dataset Report
    with open(os.path.join(out_reports_dir, "dataset_report.txt"), 'w', encoding='utf-8') as f:
        f.write("=== GVLiD DATASET AUDIT AND PREPROCESSING REPORT ===\n\n")
        f.write(f"Original Dataset Size: {len(df_all)} images\n")
        f.write(f"Valid Image Count: {len(valid_df)}\n")
        f.write(f"Invalid Image Count: {len(df_invalid)}\n\n")
        
        f.write("--- CLASS DISTRIBUTION ---\n")
        for cls, count in valid_df['class'].value_counts().items():
            f.write(f"  {cls}: {count} images ({count/len(valid_df):.2%})\n")
        f.write("\n")
        
        f.write("--- IMAGE RESOLUTION & CHANNELS ---\n")
        res_counts = valid_df.groupby(['width', 'height', 'channels']).size().reset_index(name='count')
        for _, r in res_counts.iterrows():
            f.write(f"  {r['width']}x{r['height']} ({r['channels']} channels): {r['count']} images\n")
        f.write("\n")
        
        f.write("--- DUPLICATE AUDIT ---\n")
        f.write(f"  Exact Duplicate Images: {len(duplicate_records)} images in {dup_group_counter-1} groups\n")
        f.write(f"  Near-Duplicate Image Pairs: {len(near_dup_pairs)} pairs\n\n")
        
        f.write("--- GROUP-AWARE SPLIT DISTRIBUTION ---\n")
        f.write(f"  Train Set: {len(train_df)} images ({len(train_df)/len(valid_df):.2%})\n")
        f.write(f"  Validation Set: {len(val_df)} images ({len(val_df)/len(valid_df):.2%})\n")
        f.write(f"  Internal Test Set: {len(test_df)} images ({len(test_df)/len(valid_df):.2%})\n\n")
        
        f.write("--- SPLIT BREAKDOWN BY CLASS ---\n")
        f.write(f"{'Class':<15} {'Train':<10} {'Val':<10} {'Test':<10} {'Total':<10}\n")
        for cls in sorted(class_totals.keys()):
            tr_c = (train_df['class'] == cls).sum()
            va_c = (val_df['class'] == cls).sum()
            te_c = (test_df['class'] == cls).sum()
            tot = tr_c + va_c + te_c
            f.write(f"{cls:<15} {tr_c:<10} {va_c:<10} {te_c:<10} {tot:<10}\n")

    # 10. VISUALIZATIONS
    sns.set_theme(style="whitegrid")
    
    # 1. Class Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    df_split_plot = valid_df.groupby(['class', 'split']).size().unstack(fill_value=0)
    cols = [c for c in ['train', 'val', 'internal_test'] if c in df_split_plot.columns]
    df_split_plot[cols].plot(kind='bar', stacked=True, ax=ax, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_title("GVLiD Class Distribution across Group-Aware Splits", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Target Class", fontsize=12, labelpad=10)
    ax.set_ylabel("Image Count", fontsize=12)
    plt.xticks(rotation=0)
    plt.legend(title="Split", labels=['Train', 'Validation', 'Internal Test'])
    plt.tight_layout()
    plt.savefig(os.path.join(out_vis_dir, "class_distribution.png"), dpi=300)
    plt.close()
    
    # 2. Image Resolution Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    valid_df['resolution'] = valid_df['width'].astype(str) + "x" + valid_df['height'].astype(str)
    res_counts = valid_df['resolution'].value_counts()
    res_counts.plot(kind='bar', ax=ax, color='#4c72b0')
    ax.set_title("Image Resolution Distribution in GVLiD", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Resolution (Width x Height)", fontsize=12, labelpad=10)
    ax.set_ylabel("Image Count", fontsize=12)
    plt.xticks(rotation=45)
    for p in ax.patches:
        ax.annotate(str(p.get_height()), (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(out_vis_dir, "resolution_distribution.png"), dpi=300)
    plt.close()
    
    # 3. Group Distribution
    fig, ax = plt.subplots(figsize=(12, 6))
    vy_split_counts = valid_df.groupby(['vineyard', 'split']).size().unstack(fill_value=0)
    vy_order = valid_df['vineyard'].value_counts().index
    vy_split_counts = vy_split_counts.reindex(vy_order)
    cols = [c for c in ['train', 'val', 'internal_test'] if c in vy_split_counts.columns]
    vy_split_counts[cols].plot(kind='bar', stacked=True, ax=ax, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_title("Vineyard Distribution across Group-Aware Splits", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Vineyard ID", fontsize=12, labelpad=10)
    ax.set_ylabel("Image Count", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title="Split Assignment")
    plt.tight_layout()
    plt.savefig(os.path.join(out_vis_dir, "group_distribution.png"), dpi=300)
    plt.close()
    
    print("=== GVLiD PREPROCESSING COMPLETE ===")

if __name__ == '__main__':
    main()
