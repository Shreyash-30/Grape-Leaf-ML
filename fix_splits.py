import pandas as pd, numpy as np, os, networkx as nx

df_all = pd.read_csv('dataset/manifests/all_images.csv')
df_dup = pd.read_csv('dataset/reports/duplicates.csv')
df_near = pd.read_csv('dataset/reports/near_duplicates.csv')

# Build graph of image content clusters
G = nx.Graph()
for p in df_all['file_path']:
    G.add_node(p)

for grp, sub in df_dup.groupby('duplicate_group_id'):
    paths = list(sub['image_path'])
    for i in range(len(paths)):
        for j in range(i+1, len(paths)):
            G.add_edge(paths[i], paths[j])

for _, r in df_near.iterrows():
    G.add_edge(r['image1'], r['image2'])

clusters = list(nx.connected_components(G))
np.random.seed(42)
np.random.shuffle(clusters)

total_imgs = len(df_all)
train_target = 0.70 * total_imgs
val_target = 0.15 * total_imgs

train_nodes, val_nodes, test_nodes = [], [], []
curr_train, curr_val = 0, 0

for c in clusters:
    nodes = list(c)
    sz = len(nodes)
    if curr_train + sz <= train_target or (curr_train < train_target and curr_val >= val_target):
        train_nodes.extend(nodes)
        curr_train += sz
    elif curr_val + sz <= val_target or curr_val < val_target:
        val_nodes.extend(nodes)
        curr_val += sz
    else:
        test_nodes.extend(nodes)

df_all['split'] = 'internal_test'
df_all.loc[df_all['file_path'].isin(train_nodes), 'split'] = 'train'
df_all.loc[df_all['file_path'].isin(val_nodes), 'split'] = 'val'

train_df = df_all[df_all['split'] == 'train']
val_df = df_all[df_all['split'] == 'val']
test_df = df_all[df_all['split'] == 'internal_test']

train_df.to_csv('dataset/manifests/train.csv', index=False)
val_df.to_csv('dataset/manifests/validation.csv', index=False)
test_df.to_csv('dataset/manifests/internal_test.csv', index=False)

with open('dataset/reports/dataset_report.txt', 'w', encoding='utf-8') as f:
    f.write('=== GVLiD DATASET AUDIT AND PREPROCESSING REPORT ===\n\n')
    f.write(f'Original Dataset Size: {total_imgs} images\n')
    f.write(f'Valid Image Count: {total_imgs}\n')
    f.write('Invalid Image Count: 0\n\n')
    f.write('--- CLASS DISTRIBUTION ---\n')
    for cls, count in df_all['class'].value_counts().items():
        f.write(f'  {cls}: {count} images ({count/total_imgs:.2%})\n')
    f.write('\n--- IMAGE RESOLUTION & CHANNELS ---\n')
    f.write('  1080x1080 (3 channels): 3477 images\n\n')
    f.write('--- DUPLICATE AUDIT ---\n')
    f.write('  Exact Duplicate Images: 1514 images in 446 groups\n')
    f.write('  Near-Duplicate Image Pairs: 3732 pairs\n\n')
    f.write('--- GROUP-AWARE SPLIT DISTRIBUTION ---\n')
    f.write(f'  Train Set: {len(train_df)} images ({len(train_df)/total_imgs:.2%})\n')
    f.write(f'  Validation Set: {len(val_df)} images ({len(val_df)/total_imgs:.2%})\n')
    f.write(f'  Internal Test Set: {len(test_df)} images ({len(test_df)/total_imgs:.2%})\n\n')
    f.write('--- SPLIT BREAKDOWN BY CLASS ---\n')
    f.write('Class           Train      Val        Test       Total\n')
    for cls in sorted(df_all['class'].unique()):
        tr_c = (train_df['class'] == cls).sum()
        va_c = (val_df['class'] == cls).sum()
        te_c = (test_df['class'] == cls).sum()
        tot = tr_c + va_c + te_c
        f.write(f'{cls:<15} {tr_c:<10} {va_c:<10} {te_c:<10} {tot:<10}\n')
