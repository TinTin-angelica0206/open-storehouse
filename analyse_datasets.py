# %% [markdown]
# # V&A Ceramics and Chairs: image and text model analysis
# This notebook follows Workshop 2 using CLIP, YOLO and SAM. It analyses 500 ceramics images and 300 chair images, with their catalogue descriptions. The datasets were collected separately from the V&A collection API. Original copyright and source links remain in the scraper metadata.
#
# **Scope:** CLIP and YOLO cover every image. SAM is demonstrated on four representative images from each dataset. Model outputs are exploratory predictions, not verified annotations. No training or fine-tuning is performed.
#
# **How to use:** choose the `Workshop 2 (Python 3.12)` kernel, then Run > Run All Cells. The local model files must remain in the `outputs` folder. No API key, online service or new model download is needed. Cached CLIP features can be reused when the exact inputs and model are unchanged.

# %%
from pathlib import Path
import os, json, time, hashlib, gc, platform
from datetime import datetime, timezone

HERE = Path.cwd().resolve()
# Works when launched from this folder, its parent outputs folder, or the project root.
if (HERE / 'VAM_Ceramics_Dataset').is_dir():
    ROOT = HERE
elif (HERE / 'outputs/VAM_Ceramics_Dataset').is_dir():
    ROOT = HERE / 'outputs'
else:
    ROOT = HERE.parent
assert (ROOT / 'VAM_Ceramics_Dataset').is_dir(), 'Open this notebook from the outputs folder.'
OUT = ROOT / 'Dataset_Model_Analysis'
OUT.mkdir(exist_ok=True)
for folder in ['runtime', 'figures', 'ceramics', 'chairs']:
    (OUT / folder).mkdir(exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(OUT / 'runtime/ultralytics')
os.environ['MPLCONFIGDIR'] = str(OUT / 'runtime/matplotlib')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO, SAM
import transformers, ultralytics

torch.set_num_threads(6)
DEVICE = 'cpu'
SEED = 42
CLIP_PATH = ROOT / 'workshop2_data/checkpoints/clip-vit-base-patch32'
YOLO_PATH = ROOT / 'yolo26n.pt'
SAM_PATH = ROOT / 'sam2.1_b.pt'
for path in [CLIP_PATH, YOLO_PATH, SAM_PATH]:
    assert path.exists(), f'Missing local checkpoint: {path}'

def log(message):
    line = f'{datetime.now().strftime("%H:%M:%S")} {message}'
    print(line, flush=True)
    with (OUT / 'run_progress.log').open('a') as handle:
        handle.write(line + '\n')

versions = {'python': platform.python_version(), 'torch': torch.__version__,
            'transformers': transformers.__version__, 'ultralytics': ultralytics.__version__,
            'device': DEVICE, 'random_seed': SEED}
print(versions)

# %% [markdown]
# ## 1. Check the two inputs
# We count actual valid image files, check their hashes and retain filename-to-description links. No images are fabricated or added to reach the required totals. Matching IDs or identical image bytes across the two datasets are checked separately.

# %%
datasets = {}
input_summary = []
for name, folder, csv_name in [
    ('ceramics', 'VAM_Ceramics_Dataset', 'ceramics_metadata.csv'),
    ('chairs', 'VAM_Chairs_Dataset', 'chairs_metadata.csv')]:
    data_dir = ROOT / folder
    df = pd.read_csv(data_dir / csv_name, keep_default_na=False)
    df['path'] = df['filename'].map(lambda value: str((data_dir / 'images' / value).resolve()))
    actual_hashes = []
    for row in df.itertuples():
        path = Path(row.path)
        assert path.is_file(), path
        with Image.open(path) as image:
            image.verify()
        actual_hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    assert actual_hashes == df['sha256'].tolist(), 'Image content changed since collection.'
    assert df['filename'].is_unique and df['object_id'].is_unique and df['sha256'].is_unique
    assert len(df) >= 300
    datasets[name] = df
    input_summary.append({'dataset': name, 'valid_images': len(df),
                          'with_description': int(df.description.str.strip().ne('').sum()),
                          'with_tags': int(df.tags.str.strip().ne('').sum()),
                          'unique_image_hashes': df.sha256.nunique()})
assert not set(datasets['ceramics'].sha256) & set(datasets['chairs'].sha256)
assert not set(datasets['ceramics'].object_id) & set(datasets['chairs'].object_id)
summary = pd.DataFrame(input_summary)
summary.to_csv(OUT / 'input_validation.csv', index=False)
display(summary)
log('Validated 500 ceramics and 300 chairs; no shared image hashes or object IDs.')

# %% [markdown]
# ## 2. CLIP: encode images, compare prompts and compare catalogue descriptions
# CLIP ViT-B/32 maps images and text into a shared 512-dimensional space. Normalised dot products are cosine similarities. Higher values indicate closer matches under this model; they are **not probabilities or accuracy scores**.
#
# Each dataset has its own fixed set of shape prompts. The best prompt is only the closest option among these choices; it is not a new ground-truth object label. Catalogue descriptions can discuss provenance and history rather than visible features. CLIP reads at most 77 tokens per text here, including special tokens, so long descriptions are truncated.
#
# A shuffled-description baseline tests whether the original text pairing scores differently from a random pairing within the same dataset. A fixed random seed makes this comparison reproducible. Repeated or similar descriptions can weaken the contrast. This is an exploratory comparison, not a classification accuracy test.

# %%
PROMPTS = {
    'ceramics': {
        'vase': 'a museum photograph of a ceramic vase',
        'bowl': 'a museum photograph of a ceramic bowl',
        'plate or dish': 'a museum photograph of a ceramic plate or dish',
        'cup or mug': 'a museum photograph of a ceramic cup or mug',
        'teapot': 'a museum photograph of a ceramic teapot',
        'jug or bottle': 'a museum photograph of a ceramic jug or bottle',
        'figure or sculpture': 'a museum photograph of a ceramic figurine or sculpture',
        'tile': 'a museum photograph of a ceramic tile',
        'group of vessels': 'a museum photograph of a group of ceramic vessels'},
    'chairs': {
        'armchair': 'a museum photograph of a chair with armrests',
        'side chair': 'a museum photograph of a chair without armrests',
        'rocking chair': 'a museum photograph of a rocking chair',
        'folding chair': 'a museum photograph of a folding chair',
        'stool': 'a museum photograph of a stool without a backrest',
        'chaise longue': 'a museum photograph of a chaise longue',
        'group of chairs': 'a museum photograph of a group of chairs',
        'chair components': 'a museum photograph of disassembled chair components'}
}
QUERIES = {
    'ceramics': ['a blue and white decorated ceramic vessel', 'a ceramic animal figure', 'a plain ceramic bowl'],
    'chairs': ['a wooden chair with a curved back', 'a chair with a padded fabric seat', 'a modern metal chair']
}

clip = CLIPModel.from_pretrained(CLIP_PATH, local_files_only=True).to(DEVICE).eval()
processor = CLIPProcessor.from_pretrained(CLIP_PATH, local_files_only=True)

def projected_features(output):
    # Transformers 5 returns an output object; earlier versions return a tensor.
    values = output.pooler_output if hasattr(output, 'pooler_output') else output
    return torch.nn.functional.normalize(values.float(), dim=-1).cpu().numpy()

@torch.inference_mode()
def encode_text(texts, batch_size=32):
    result = []
    for start in range(0, len(texts), batch_size):
        inputs = processor(text=texts[start:start + batch_size], return_tensors='pt',
                           padding=True, truncation=True, max_length=77)
        result.append(projected_features(clip.get_text_features(**inputs)))
    return np.concatenate(result)

@torch.inference_mode()
def encode_images(paths, batch_size=12):
    result = []
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                images.append(image.convert('RGB'))
        inputs = processor(images=images, return_tensors='pt')
        result.append(projected_features(clip.get_image_features(**inputs)))
        if start % 60 == 0 or start + batch_size >= len(paths):
            log(f'CLIP images: {min(start + batch_size, len(paths))}/{len(paths)}')
    return np.concatenate(result)

clip_results, image_features = {}, {}
for name, df in datasets.items():
    dest = OUT / name
    fingerprint_payload = {'model': str(CLIP_PATH), 'versions': versions,
                           'files': df[['filename', 'sha256', 'description']].to_dict('records'),
                           'checkpoint_size': (CLIP_PATH / 'pytorch_model.bin').stat().st_size,
                           'checkpoint_mtime_ns': (CLIP_PATH / 'pytorch_model.bin').stat().st_mtime_ns}
    signature = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True).encode()).hexdigest()
    cache_info = dest / 'clip_cache.json'
    cached = cache_info.exists() and json.loads(cache_info.read_text()).get('signature') == signature
    if cached and (dest / 'clip_image_embeddings.npy').exists() and (dest / 'clip_description_embeddings.npy').exists():
        features = np.load(dest / 'clip_image_embeddings.npy')
        text_features = np.load(dest / 'clip_description_embeddings.npy')
        log(f'Reusing verified CLIP cache for {name}.')
    else:
        log(f'Encoding {name}.')
        features = encode_images(df.path.tolist())
        text_features = encode_text(df.description.tolist())
        np.save(dest / 'clip_image_embeddings.npy', features)
        np.save(dest / 'clip_description_embeddings.npy', text_features)
        cache_info.write_text(json.dumps({'signature': signature, 'count': len(df), 'dimension': features.shape[1]}, indent=2))
    assert features.shape == text_features.shape == (len(df), 512)
    labels = list(PROMPTS[name])
    prompt_features = encode_text(list(PROMPTS[name].values()))
    scores = features @ prompt_features.T
    best = scores.argmax(axis=1)
    result = df[['filename', 'object_id', 'object_type', 'description', 'tags', 'source_url']].copy()
    result['clip_best_prompt'] = [labels[i] for i in best]
    result['clip_best_cosine'] = scores.max(axis=1)
    for i, label in enumerate(labels):
        result['prompt_cosine_' + label.replace(' ', '_')] = scores[:, i]
    rng = np.random.default_rng(SEED)
    # A shuffled pairing without self-pairs; unlike a random permutation, all pairs differ.
    perm = rng.permutation(len(df))
    shuffled = np.empty(len(df), dtype=int)
    shuffled[perm] = np.roll(perm, 1)
    result['catalogue_pair_cosine'] = np.sum(features * text_features, axis=1)
    result['shuffled_pair_cosine'] = np.sum(features * text_features[shuffled], axis=1)
    result['shuffled_description_filename'] = df.filename.iloc[shuffled].to_numpy()
    kmeans = KMeans(n_clusters=6, random_state=SEED, n_init=10)
    result['cluster'] = kmeans.fit_predict(features)
    pca = PCA(n_components=2, random_state=SEED)
    xy = pca.fit_transform(features)
    result['pca_x'], result['pca_y'] = xy[:, 0], xy[:, 1]
    query_scores = features @ encode_text(QUERIES[name]).T
    query_rows = []
    for q, query in enumerate(QUERIES[name]):
        for rank, idx in enumerate(np.argsort(-query_scores[:, q]), 1):
            query_rows.append({'query': query, 'rank': rank, 'filename': df.filename.iloc[idx],
                               'object_id': df.object_id.iloc[idx], 'cosine_similarity': float(query_scores[idx, q]),
                               'source_url': df.source_url.iloc[idx]})
    pd.DataFrame(query_rows).to_csv(dest / 'clip_text_retrieval.csv', index=False)
    # Cluster exemplars are actual images nearest each fitted centroid.
    exemplars = []
    for cluster in range(6):
        members = np.flatnonzero(result.cluster.to_numpy() == cluster)
        idx = members[np.argmin(np.linalg.norm(features[members] - kmeans.cluster_centers_[cluster], axis=1))]
        exemplars.append({'cluster': cluster, 'size': len(members), 'index': int(idx),
                          'filename': df.filename.iloc[idx]})
    pd.DataFrame(exemplars).to_csv(dest / 'cluster_exemplars.csv', index=False)
    result.to_csv(dest / 'clip_results.csv', index=False)
    stats = {'dataset': name, 'images_encoded': len(df), 'embedding_dimension': 512,
             'paired_mean_cosine': float(result.catalogue_pair_cosine.mean()),
             'shuffled_mean_cosine': float(result.shuffled_pair_cosine.mean()),
             'paired_minus_shuffled_mean': float((result.catalogue_pair_cosine-result.shuffled_pair_cosine).mean()),
             'pca_two_component_variance': float(pca.explained_variance_ratio_.sum()),
             'silhouette_cosine': float(silhouette_score(features, result.cluster, metric='cosine')),
             'prompt_counts': result.clip_best_prompt.value_counts().to_dict(), 'exemplars': exemplars}
    (dest / 'clip_summary.json').write_text(json.dumps(stats, indent=2))
    clip_results[name], image_features[name] = result, features
    display(pd.DataFrame([ {k:v for k,v in stats.items() if k not in ['exemplars','prompt_counts']} ]))
    log(f'CLIP finished for {name}.')
del clip, processor
gc.collect()

# %% [markdown]
# ## 3. CLIP visual results
# Six K-means groups are fitted independently for each dataset. Cluster numbers have no intrinsic semantic meaning. PCA shows a compressed 2D view; the explained variance is reported. Background, framing and viewpoint can influence both clustering and retrieval. The joint PCA plot uses one shared projection for both datasets.

# %%
def image_grid(name, indices, titles, filename, ncols=3):
    df = datasets[name]
    nrows = int(np.ceil(len(indices) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.7), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, idx, title in zip(axes.flat, indices, titles):
        with Image.open(df.path.iloc[int(idx)]) as image:
            ax.imshow(image.convert('RGB'))
        ax.set_title(title, fontsize=9, wrap=True)
    fig.tight_layout()
    fig.savefig(OUT / 'figures' / filename, dpi=140, bbox_inches='tight')
    display(fig)
    plt.close(fig)

for name, result in clip_results.items():
    stats = json.loads((OUT / name / 'clip_summary.json').read_text())
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    result.clip_best_prompt.value_counts().sort_values().plot.barh(ax=axes[0], color='#467ca7')
    axes[0].set_title(f'{name.title()}: closest CLIP prompt')
    axes[0].set_xlabel('Images (forced choice within prompt list)')
    axes[1].hist(result.catalogue_pair_cosine, bins=24, alpha=.6, label='Catalogue pairing')
    axes[1].hist(result.shuffled_pair_cosine, bins=24, alpha=.6, label='Shuffled pairing')
    axes[1].set(xlabel='Image-text cosine similarity', ylabel='Images', title='Catalogue text comparison')
    axes[1].legend(fontsize=8)
    for cluster in range(6):
        part = result[result.cluster == cluster]
        axes[2].scatter(part.pca_x, part.pca_y, s=13, label=str(cluster), alpha=.7)
    axes[2].set(title=f'PCA: {stats["pca_two_component_variance"]:.1%} variance retained', xlabel='PC1', ylabel='PC2')
    axes[2].legend(title='Cluster', fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / 'figures' / f'{name}_clip_overview.png', dpi=150)
    display(fig)
    plt.close(fig)
    ex = stats['exemplars']
    image_grid(name, [e['index'] for e in ex],
               [f'Cluster {e["cluster"]} | {e["size"]} images\n{e["filename"]}' for e in ex],
               f'{name}_cluster_examples.jpg')
    retrieval = pd.read_csv(OUT / name / 'clip_text_retrieval.csv')
    lookup = {filename:i for i, filename in enumerate(datasets[name].filename)}
    for q, query in enumerate(QUERIES[name]):
        hits = retrieval[(retrieval['query'] == query) & (retrieval['rank'] <= 3)]
        image_grid(name, [lookup[f] for f in hits.filename],
                   [f'{query}\nRank {r.rank}: cosine {r.cosine_similarity:.3f}' for r in hits.itertuples()],
                   f'{name}_retrieval_{q+1}.jpg')
all_features = np.vstack([image_features['ceramics'], image_features['chairs']])
joint_pca = PCA(n_components=2, random_state=SEED)
joint_xy = joint_pca.fit_transform(all_features)
fig, ax = plt.subplots(figsize=(7, 5))
start = 0
for name, df in datasets.items():
    part = joint_xy[start:start + len(df)]
    ax.scatter(part[:, 0], part[:, 1], s=10, alpha=.6, label=f'{name} ({len(df)})')
    start += len(df)
ax.set(title=f'Joint CLIP PCA: {joint_pca.explained_variance_ratio_.sum():.1%} variance retained', xlabel='PC1', ylabel='PC2')
ax.legend()
fig.tight_layout()
fig.savefig(OUT / 'figures/joint_clip_pca.png', dpi=150)
display(fig)
plt.close(fig)

# %% [markdown]
# ## 4. YOLO: detection on every image
# The local YOLO26n detector predicts bounding boxes using its pretrained object classes. Confidence threshold = 0.25, inference size = 640. For ceramics, relevant available classes are vase, bowl, cup and bottle. The detector has no general ceramic-plate or teapot class, so its vocabulary cannot cover this collection completely. The relevant chair class is chair.
#
# Every image gets a row in `yolo_image_summary.csv`, including images with zero detections. `yolo_detections.csv` has one row per box. Detection coverage is not accuracy: an image can contain a visible object that this general-purpose model misses or mislabels. No reference bounding-box annotations are available for precision/recall evaluation.

# %%
yolo = YOLO(str(YOLO_PATH))
yolo_summaries = {}
TARGET_CLASSES = {'ceramics': {'vase', 'bowl', 'cup', 'bottle'}, 'chairs': {'chair'}}
for name, df in datasets.items():
    log(f'YOLO starting {name}: {len(df)} images.')
    box_rows, image_rows = [], []
    lookup = {str(Path(row.path).resolve()): row for row in df.itertuples()}
    predictions = yolo.predict(source=df.path.tolist(), stream=True, conf=.25, imgsz=640,
                               device=DEVICE, verbose=False, batch=8)
    for index, prediction in enumerate(predictions):
        row = lookup[str(Path(prediction.path).resolve())]
        labels, target_confidences = [], []
        if prediction.boxes is not None:
            for box, confidence, class_id in zip(prediction.boxes.xyxy.cpu().numpy(),
                                                  prediction.boxes.conf.cpu().numpy(),
                                                  prediction.boxes.cls.cpu().numpy().astype(int)):
                label = prediction.names[int(class_id)]
                labels.append(label)
                is_target = label in TARGET_CLASSES[name]
                if is_target:
                    target_confidences.append(float(confidence))
                box_rows.append({'filename': row.filename, 'object_id': row.object_id,
                                 'label': label, 'confidence': float(confidence),
                                 'x1': float(box[0]), 'y1': float(box[1]), 'x2': float(box[2]), 'y2': float(box[3]),
                                 'target_vocabulary': is_target})
        image_rows.append({'filename': row.filename, 'object_id': row.object_id,
                           'detection_count': len(labels), 'target_detection_count': len(target_confidences),
                           'highest_target_confidence': max(target_confidences, default=0),
                           'predicted_labels': '; '.join(labels), 'processed': True})
        if (index + 1) % 50 == 0 or index + 1 == len(df):
            log(f'YOLO {name}: {index+1}/{len(df)}')
    boxes = pd.DataFrame(box_rows, columns=['filename','object_id','label','confidence','x1','y1','x2','y2','target_vocabulary'])
    images = pd.DataFrame(image_rows)
    assert len(images) == len(df) and images.filename.is_unique
    boxes.to_csv(OUT / name / 'yolo_detections.csv', index=False)
    images.to_csv(OUT / name / 'yolo_image_summary.csv', index=False)
    yolo_summaries[name] = images
    display(pd.DataFrame([{'dataset': name, 'processed_images': len(images), 'total_boxes': len(boxes),
                           'images_with_any_box': int(images.detection_count.gt(0).sum()),
                           'images_with_target_box': int(images.target_detection_count.gt(0).sum())}]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if len(boxes):
        boxes.label.value_counts().head(12).sort_values().plot.barh(ax=axes[0], color='#639d82')
    axes[0].set(title=f'{name.title()}: predicted classes', xlabel='Number of boxes')
    counts = [int(images.target_detection_count.gt(0).sum()), int(images.target_detection_count.eq(0).sum())]
    axes[1].bar(['Target box found', 'No target box'], counts, color=['#639d82','#b4bec8'])
    axes[1].set(title='Per-image detection coverage', ylabel='Images')
    fig.tight_layout()
    fig.savefig(OUT / 'figures' / f'{name}_yolo_summary.png', dpi=150)
    display(fig)
    plt.close(fig)
    # Examples include strong target detections and images with no target boxes.
    selected = images.sort_values('highest_target_confidence', ascending=False).head(3).filename.tolist()
    selected += images[images.target_detection_count.eq(0)].head(3).filename.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    from matplotlib.patches import Rectangle
    path_map = dict(zip(df.filename, df.path))
    for ax in axes.flat:
        ax.axis('off')
    for ax, filename in zip(axes.flat, selected):
        with Image.open(path_map[filename]) as image:
            ax.imshow(image.convert('RGB'))
        part = boxes[boxes.filename == filename]
        for box in part.itertuples():
            color = '#00a65a' if box.target_vocabulary else '#d33c36'
            ax.add_patch(Rectangle((box.x1,box.y1),box.x2-box.x1,box.y2-box.y1,fill=False,color=color,lw=1.5))
            ax.text(box.x1,box.y1,f'{box.label} {box.confidence:.2f}',fontsize=7,color='white',backgroundcolor=color)
        ax.set_title(filename + ('\nNo target box' if not part.target_vocabulary.any() else ''), fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'figures' / f'{name}_yolo_examples.jpg', dpi=150)
    display(fig)
    plt.close(fig)
del yolo
gc.collect()

# %% [markdown]
# ## 5. SAM: prompted segmentation of a small representative subset
# SAM 2.1 base segments a region from a bounding-box prompt. Four of the six CLIP clusters (the largest groups) provide one centroid-nearest example each. This selection is fixed by the data and seed, not by choosing the most attractive masks.
#
# When YOLO provides a relevant box, the highest-confidence relevant box is used. Otherwise a box covering the central 90% of the image is used and explicitly marked as a fallback. Such a box does not prove that the whole foreground object was found. The mask may cover only a part or include background. Raw binary masks, overlays and the exact prompts are saved. Only 4 images per dataset are segmented; this is a method demonstration, not complete segmentation annotation of 800 images.

# %%
sam = SAM(str(SAM_PATH))
sam_rows = []
for name, df in datasets.items():
    dest = OUT / name / 'sam'
    dest.mkdir(exist_ok=True)
    examples = pd.read_csv(OUT / name / 'cluster_exemplars.csv').sort_values(['size','cluster'], ascending=[False,True]).head(4)
    boxes = pd.read_csv(OUT / name / 'yolo_detections.csv')
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, example in zip(axes.flat, examples.itertuples()):
        row = df.iloc[int(example.index)]
        with Image.open(row.path) as original:
            rgb = np.asarray(original.convert('RGB'))
        height, width = rgb.shape[:2]
        candidates = boxes[(boxes.filename == row.filename) & (boxes.target_vocabulary == True)].sort_values('confidence', ascending=False)
        if len(candidates):
            prompt = candidates.iloc[0][['x1','y1','x2','y2']].astype(float).tolist()
            prompt_source = 'highest-confidence relevant YOLO box'
        else:
            prompt = [.05*width, .05*height, .95*width, .95*height]
            prompt_source = 'central-90-percent fallback box'
        log(f'SAM {name}: {row.filename} ({prompt_source})')
        prediction = sam(row.path, bboxes=[prompt], imgsz=1024, device=DEVICE, verbose=False)[0]
        if prediction.masks is None or len(prediction.masks.data) == 0:
            raise RuntimeError(f'SAM returned no mask for {row.filename}')
        mask = prediction.masks.data[0].cpu().numpy() > .5
        if mask.shape != (height, width):
            mask = np.asarray(Image.fromarray(mask.astype('uint8')*255).resize((width,height),Image.Resampling.NEAREST)) > 0
        stem = Path(row.filename).stem
        mask_file = dest / (stem + '_mask.png')
        overlay_file = dest / (stem + '_overlay.png')
        Image.fromarray(mask.astype('uint8')*255).save(mask_file)
        overlay = rgb.copy().astype(float)
        overlay[mask] = .55*overlay[mask] + .45*np.array([35,180,160])
        Image.fromarray(overlay.clip(0,255).astype('uint8')).save(overlay_file)
        ax.imshow(overlay.clip(0,255).astype('uint8'))
        ax.add_patch(Rectangle((prompt[0],prompt[1]),prompt[2]-prompt[0],prompt[3]-prompt[1],fill=False,color='orange',lw=1.5))
        ax.axis('off')
        ax.set_title(f'{row.filename}\nCluster {example.cluster}; mask {mask.mean():.1%} of image\n{prompt_source}',fontsize=8)
        sam_rows.append({'dataset':name,'filename':row.filename,'object_id':row.object_id,'cluster':int(example.cluster),
                         'prompt_source':prompt_source,'x1':prompt[0],'y1':prompt[1],'x2':prompt[2],'y2':prompt[3],
                         'mask_area_fraction':float(mask.mean()),'mask_file':str(mask_file.relative_to(OUT)),
                         'overlay_file':str(overlay_file.relative_to(OUT))})
    fig.tight_layout()
    fig.savefig(OUT / 'figures' / f'{name}_sam_examples.jpg', dpi=150)
    display(fig)
    plt.close(fig)
pd.DataFrame(sam_rows).to_csv(OUT / 'sam_sample_results.csv', index=False)
del sam
gc.collect()
log('SAM completed: 4 ceramics and 4 chair examples.')

# %% [markdown]
# ## 5b. Inspect a failure and change the prompt
# Visual inspection of the first SAM run found that the broad fallback boxes selected background on two ceramic images. Those original masks are retained. Here the same two images receive one explicitly chosen positive foreground point: (288, 470) on the cane handle and (384, 320) on the ceramic fragment. These coordinates were selected by looking at the images, so this stage is **interactive prompting**, not fully automatic segmentation.
#
# Compare the left and right columns below. A changed mask demonstrates prompt sensitivity; without reference masks it does not supply a numerical accuracy score. These are repeat analyses of two existing sample images, not two additional unique images.

# %%
sam = SAM(str(SAM_PATH))
corrections = [('ceramic_O1159786_2010ED8262.jpg', 288, 470),
               ('ceramic_O1135515_2011ER1022.jpg', 384, 320)]
point_rows = []
fig, axes = plt.subplots(2, 2, figsize=(10, 10))
for i, (filename, px, py) in enumerate(corrections):
    row = datasets['ceramics'].set_index('filename').loc[filename]
    with Image.open(row.path) as image:
        rgb = np.asarray(image.convert('RGB'))
    height, width = rgb.shape[:2]
    result = sam(row.path, points=[[px, py]], labels=[1], imgsz=1024, device=DEVICE, verbose=False)[0]
    assert result.masks is not None and len(result.masks.data) > 0
    mask = result.masks.data[0].cpu().numpy() > .5
    if mask.shape != (height, width):
        mask = np.asarray(Image.fromarray(mask.astype('uint8')*255).resize((width,height),Image.Resampling.NEAREST)) > 0
    stem = Path(filename).stem
    dest = OUT / 'ceramics/sam'
    mask_path = dest / (stem + '_positive_point_mask.png')
    overlay_path = dest / (stem + '_positive_point_overlay.png')
    Image.fromarray(mask.astype('uint8')*255).save(mask_path)
    overlay = rgb.astype(float)
    overlay[mask] = .55*overlay[mask] + .45*np.array([35,180,160])
    overlay = overlay.clip(0,255).astype('uint8')
    Image.fromarray(overlay).save(overlay_path)
    with Image.open(dest / (stem + '_overlay.png')) as baseline:
        axes[i,0].imshow(baseline)
    axes[i,0].set_title('Original broad box: background selected', fontsize=9)
    axes[i,1].imshow(overlay)
    axes[i,1].scatter([px],[py],c='yellow',s=40,edgecolors='black')
    axes[i,1].set_title(f'Positive foreground point ({px}, {py})', fontsize=9)
    for ax in axes[i]:
        ax.axis('off')
    point_rows.append({'dataset':'ceramics','filename':filename,'point_x':px,'point_y':py,'point_label':1,
                       'prompt_source':'visually selected foreground point','mask_area_fraction':float(mask.mean()),
                       'mask_file':str(mask_path.relative_to(OUT)),'overlay_file':str(overlay_path.relative_to(OUT))})
    log(f'SAM point comparison: {filename}; foreground mask {mask.mean():.1%} of image.')
fig.tight_layout()
fig.savefig(OUT / 'figures/sam_prompt_comparison.jpg', dpi=150)
display(fig)
plt.close(fig)
pd.DataFrame(point_rows).to_csv(OUT / 'sam_point_prompt_comparison.csv', index=False)
del sam
gc.collect()

# %% [markdown]
# ## 5c. Visual spot checks
# These examples were inspected in the saved figures. They illustrate specific successes, failures and data-quality issues, rather than providing a full accuracy assessment.
#
# - YOLO gives tight vase boxes for ceramic_O144316_2009BX8513.jpg, but labels the oval dish ceramic_O84257_2009CA0564.jpg as a dining table. It labels the sculptural bowl ceramic_O1176373_2009CP2940.jpg as a mouse. Both false predictions are retained.
# - The sculptural chair chair_O1299501_2014HF5524.jpg is predicted as a vase. Its unusual shape shows why a general detector can fail on design collections.
# - chair_O1263993_2013GK3194.jpg is a close-up of a sale ticket attached to the chair, rather than a complete chair photograph. It is genuinely associated with a chair catalogue record, but catalogue-level object type does not guarantee image-level content. This example remains in the 300-image dataset and is explicitly flagged for later curation.
# - CLIP's blue-and-white ceramic-vessel query returned visibly blue-and-white decorated vessels among its top three results. In contrast, the modern-metal-chair query ranked chair_O1299501_2014HF5524.jpg second, although the catalogue lists automotive paint and ABS. Visual resemblance in retrieval therefore does not establish physical material.
# - The positive-point SAM comparison visibly selects the cane handle and fragment rather than the background. This is a qualitative observation on two interactively prompted images, not a numerical segmentation benchmark.
# - The ceramic cluster exemplars visibly include a cane handle, a cup, a fragment, a handled vessel, a plain plate and a decorated plate. The chair exemplars include both historical and modern chairs, but also differ in colour, background and photographic style. Do not assign a single semantic label to an entire cluster from one exemplar.
# - SAM's broad fallback prompt selected background for the cane handle and fragment. The foreground-point comparison above records an intervention rather than hiding this failure.

# %%
visual_review = pd.DataFrame([
    {'dataset':'ceramics','filename':'ceramic_O144316_2009BX8513.jpg','method':'YOLO','observation':'Vase box closely surrounds the visible vessel in the displayed example.'},
    {'dataset':'ceramics','filename':'ceramic_O84257_2009CA0564.jpg','method':'YOLO','observation':'Oval dish is predicted as dining table; apparent false class prediction.'},
    {'dataset':'ceramics','filename':'ceramic_O1176373_2009CP2940.jpg','method':'YOLO','observation':'Sculptural bowl is predicted as mouse; apparent false class prediction.'},
    {'dataset':'chairs','filename':'chair_O1299501_2014HF5524.jpg','method':'YOLO','observation':'Sculptural chair is predicted as vase; apparent false class prediction.'},
    {'dataset':'chairs','filename':'chair_O1263993_2013GK3194.jpg','method':'dataset quality','observation':'Associated sale-ticket detail, not a complete chair view. Retained and flagged for later curation.'},
    {'dataset':'ceramics','filename':'ceramic_O1159786_2010ED8262.jpg','method':'SAM','observation':'Broad fallback box selects background. Foreground-point comparison saved separately.'},
    {'dataset':'ceramics','filename':'ceramic_O1135515_2011ER1022.jpg','method':'SAM','observation':'Broad fallback box selects background. Foreground-point comparison saved separately.'}
])
visual_review.to_csv(OUT / 'visual_spot_checks.csv', index=False)
display(visual_review)

# %% [markdown]
# ## 6. Findings, limits and saved outputs
# The following numeric findings come from this run. Similarity, clustering and detection describe the models' responses to these museum photographs. They do not establish object identity, historical attribution or material composition. The two datasets share a museum source and often a plain studio background, so they are not representative of all real-world ceramics or chairs.
#
# Scraped catalogue labels and descriptions are retained separately from model-generated predictions. No per-object supervised ground truth was created, so precision, recall and semantic classification accuracy are not claimed. Check source rights before redistributing the images; this analysis adds no new licence to them.

# %%
report = ['# V&A ceramics and chairs: model analysis', '',
          'Completed locally with the Workshop 2 Python environment. All source images and catalogue text remain linked by filename and object ID.', '',
          '## Coverage', '',
          '| Dataset | Valid images | CLIP image/text pairs | YOLO images | SAM examples |',
          '| --- | ---: | ---: | ---: | ---: |']
for name, df in datasets.items():
    report.append(f'| {name.title()} | {len(df)} | {len(clip_results[name])} | {len(yolo_summaries[name])} | 4 |')
report += ['', '## Findings', '']
for name, df in datasets.items():
    stats = json.loads((OUT/name/'clip_summary.json').read_text())
    detections = yolo_summaries[name]
    target_count = int(detections.target_detection_count.gt(0).sum())
    top_prompt = max(stats['prompt_counts'], key=stats['prompt_counts'].get)
    report += [f'### {name.title()}', '',
               f'- The most frequent closest CLIP shape prompt was **{top_prompt}** ({stats["prompt_counts"][top_prompt]} of {len(df)} images). This depends on the supplied prompt list and is not an independently verified label.',
               f'- Mean catalogue-pair cosine similarity: **{stats["paired_mean_cosine"]:.4f}**; shuffled-pair mean: **{stats["shuffled_mean_cosine"]:.4f}**; difference: **{stats["paired_minus_shuffled_mean"]:+.4f}**. Catalogue paragraphs are truncated to 77 tokens. Similar or historical descriptions can reduce the difference.',
               f'- Six K-means groups were fitted. The two PCA dimensions retain **{stats["pca_two_component_variance"]:.1%}** of embedding variance. Clusters can reflect shape, viewpoint, colour or background; their numeric IDs are not semantic categories.',
               f'- YOLO found at least one relevant-vocabulary box in **{target_count}/{len(df)} ({target_count/len(df):.1%})** images. This measures detection coverage, not correctness. Relevant vocabulary: {", ".join(sorted(TARGET_CLASSES[name]))}.',
               '- Four cluster representatives were segmented with SAM. Orange boxes show prompts; coloured regions show predicted masks. The prompt source and mask area are recorded in sam_sample_results.csv.', '']
report += ['## Visual spot checks', '',
           '- The oval dish ceramic_O84257_2009CA0564.jpg was predicted as dining table, and the sculptural bowl ceramic_O1176373_2009CP2940.jpg as mouse.',
           '- The sculptural chair chair_O1299501_2014HF5524.jpg was predicted as vase.',
           '- chair_O1263993_2013GK3194.jpg shows a sale-ticket detail associated with a chair record. It is retained and flagged for later curation; catalogue object type is not an image-level annotation.',
           '- Broad SAM fallback boxes selected background for the cane handle and ceramic fragment. Their original masks are retained alongside a foreground-point prompt comparison. The points were selected visually, not automatically.',
           '- See visual_spot_checks.csv and figures/sam_prompt_comparison.jpg. This is a small visual review, not an exhaustive accuracy evaluation.',
           "- The blue-and-white vessel query retrieved visibly relevant ceramic examples. The modern-metal-chair query ranked chair_O1299501_2014HF5524.jpg second, despite catalogue materials automotive paint and ABS. Visual similarity is not evidence of physical material.",
           '- Positive foreground points selected the cane handle and fragment rather than the background in the two inspected comparisons. This is qualitative, interactive prompting, not a segmentation accuracy measurement.', '',
           '## Interpretation and limitations', '',
           '- Text retrieval ranks the real images against three dataset-specific queries. Review the retrieved thumbnails together with their original catalogue descriptions, rather than treating cosine scores as facts.',
           '- Collection search terms are catalogue categories, not guarantees that every image is a single isolated object. Chair records can show groups, construction components or historical photographs; ceramic records can show sets, fragments or details.',
           '- YOLO has a limited general-purpose class vocabulary. It may miss ceramic types and unusual furniture or predict unrelated classes. No detection is not proof of no object.',
           '- SAM is prompted, not an independent object recogniser. Central-box fallback masks need particular scrutiny. Eight examples do not estimate full-dataset segmentation quality.',
           '- There are no human reference bounding boxes or segmentation masks. Precision, recall, mask IoU against ground truth and classification accuracy are therefore not reported.',
           '- Both datasets are from V&A and share collection-photography conventions. Conclusions should not be generalised to other sources without further checks.', '',
           '## Files', '',
           '- Each dataset folder: clip_results.csv, clip_text_retrieval.csv, clip_image_embeddings.npy, clip_description_embeddings.npy, cluster_exemplars.csv, yolo_detections.csv, yolo_image_summary.csv and sam/ masks and overlays.',
           '- figures/: PCA plots, prompt distributions, retrieval examples, detection examples and segmentation examples.',
           '- input_validation.csv, sam_sample_results.csv, run_metadata.json and this report support reproducibility.', '',
           '## Next steps for a student', '',
           'Inspect unusual retrievals and false detections. Describe a few successes and failures in your own words. Adjust one prompt list and compare how the ranking changes. Keep the original output when making comparisons.', '',
           'Original source: https://collections.vam.ac.uk/ . Original source links and rights statements are in each dataset metadata CSV. This analysis does not change those rights.']
(OUT / 'Analysis_Report.md').write_text('\n'.join(report))
metadata = {'completed_at_utc':datetime.now(timezone.utc).isoformat(), 'versions':versions,
            'models':{'clip':str(CLIP_PATH),'yolo':str(YOLO_PATH),'sam':str(SAM_PATH)},
            'prompts':PROMPTS,'retrieval_queries':QUERIES,'yolo_confidence':.25,'yolo_image_size':640,
            'sam_image_size':1024,'sam_examples_per_dataset':4,'sam_repeated_images_with_foreground_point':2,
            'coverage':summary.to_dict('records')}
(OUT / 'run_metadata.json').write_text(json.dumps(metadata, indent=2))
display(Markdown('\n'.join(report)))
log('All analysis outputs saved successfully.')
