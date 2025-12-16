import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from iVAT import VAT, iVAT
from scipy.spatial.distance import pdist, squareform
from itertools import combinations
from tqdm import tqdm
from sklearn.neighbors import KNeighborsClassifier as KNN

# SYNTHETIC DATA GENERATION

def generate_well_separated_centers(rng, n_clusters=7, dim=2, min_dist=5):
    centers = []

    while len(centers) < n_clusters:
        candidate = rng.uniform(-10, 10, size=(dim,))

        # Check distance from all existing centers
        if all(np.linalg.norm(candidate - c) >= min_dist for c in centers):
            centers.append(candidate)

    return np.array(centers)


def generate_synthetic_dataset_training(n_samples=1000, n_clusters=None, random_state=None, std_low = 0.1, std_hi= 0.5):
    """Generate synthetic dataset with k Gaussian clusters (2 ≤ k ≤ 10)"""
    rng = np.random.RandomState(random_state)
    
    # Random k between 2 and 10
    if n_clusters is None:
        n_clusters = rng.randint(2, 11)
    
    # Randomly distribute points among clusters
    samples_per_cluster = rng.multinomial(n_samples, [1/n_clusters] * n_clusters)
    
    # Ensure no cluster is too small (at least 10 points)
    while np.any(samples_per_cluster < 10):
        samples_per_cluster = rng.multinomial(n_samples, [1/n_clusters] * n_clusters)
    
    # Random centers and variances
    centers = generate_well_separated_centers(rng, n_clusters=n_clusters)
    cluster_stds = rng.uniform(std_low, std_hi, size=n_clusters)
    
    # Generate clusters
    X, y = [], []
    for i in range(n_clusters):
        cluster_X = rng.multivariate_normal(
            mean=centers[i],
            cov=np.eye(2) * cluster_stds[i]**2,
            size=samples_per_cluster[i]
        )
        X.append(cluster_X)
        y.extend([i] * samples_per_cluster[i])
    
    X = np.vstack(X)
    y = np.array(y)
    
    # Shuffle
    shuffle_idx = rng.permutation(len(y))
    return X[shuffle_idx], y[shuffle_idx]


# GREEN/RED CIRCLE COORDINATES GENERATION
def get_mst_edges(RV):
    """Extract k-1 longest MST edges from VAT using sequential distances"""
    N = len(RV)
    mst_edges = []
    
    # Sequential distances along VAT order = MST edges in growth order
    for i in range(N-1):
        edge_length = RV[i, i+1]  # Sequential distance in VAT order
        mst_edges.append((edge_length, i, i+1))  # (length, parent_pos, child_pos)
    
    return sorted(mst_edges, reverse=True)  # Sort by decreasing length


def hierarchical_cuts(mst_edges, k_true, N):
    """Simulate MST cutting process to get hierarchy"""
    hierarchy = []
    remaining_edges = mst_edges[:]
    
    # Start with full dataset
    current_groups = [(0, N-1)]
    
    for edge_idx in range(len(remaining_edges)):
        if len(hierarchy) >= 5*(k_true-1):  # Enough for hierarchy
            break
            
        edge_len, parent, child = remaining_edges[0]
        remaining_edges = remaining_edges[1:]
        
        # Find which group this edge splits
        for group_start, group_end in current_groups[:]:
            if parent >= group_start and child <= group_end:
                # Split this group
                current_groups.remove((group_start, group_end))
                current_groups.append((group_start, parent))
                current_groups.append((child, group_end))
                hierarchy.append((group_start, parent))
                hierarchy.append((child, group_end))
                break
    return hierarchy

def get_green_red_pixels(X, y, RiV, vat_order, min_cluster_size=20):
    """Generate green (diagonal) and red (hierarchy) pixel coordinates"""
    N = len(X)
    
    # Reorder ground truth labels according to VAT
    y_reordered = y[vat_order]
    
    # GREEN PIXELS: Major cluster boundaries 
    # Strategy: Find major transitions where clusters change
    # Use a sliding window to identify stable cluster regions
    
    green_pixels = [(0, 0)]  # Always include top-left corner
    
    # Method 1: Find major cluster boundaries using majority voting
    window_size = max(5, N // 100)  # Adaptive window size
    
    current_cluster = None
    cluster_start = 0
    
    for i in range(0, N, window_size):
        # Get majority cluster label in this window
        window_end = min(i + window_size, N)
        window_labels = y_reordered[i:window_end]
        
        if len(window_labels) == 0:
            continue
            
        # Get most common label in window
        majority_label = np.bincount(window_labels).argmax()
        
        # Check if cluster changed
        if current_cluster is None:
            current_cluster = majority_label
            cluster_start = i
        elif majority_label != current_cluster:
            # Major cluster boundary found
            # The boundary pixel is at the end of previous cluster
            boundary_idx = i - 1
            
            # Only add if cluster was large enough
            if (boundary_idx - cluster_start) >= min_cluster_size:
                green_pixels.append((boundary_idx, boundary_idx))
            
            current_cluster = majority_label
            cluster_start = i
    
    # Alternative Method 2: Use ground truth cluster statistics
    # Find where each cluster's main block starts/ends
    green_pixels_alt = []
    unique_clusters = np.unique(y_reordered)
    
    for cluster_id in unique_clusters:
        # Find all positions of this cluster
        positions = np.where(y_reordered == cluster_id)[0]
        
        if len(positions) < min_cluster_size:
            continue
        
        # Find the main contiguous block (largest gap-free segment)
        # Sort positions and find gaps
        positions_sorted = np.sort(positions)
        gaps = np.diff(positions_sorted)
        
        # Split at large gaps (gap > threshold)
        gap_threshold = max(5, len(positions) // 10)
        split_points = np.where(gaps > gap_threshold)[0]
        
        # Get the largest contiguous segment
        if len(split_points) == 0:
            # No gaps - whole cluster is contiguous
            main_start = positions_sorted[0]
            main_end = positions_sorted[-1]
        else:
            # Find largest segment between splits
            segments = np.split(positions_sorted, split_points + 1)
            largest_segment = max(segments, key=len)
            main_start = largest_segment[0]
            main_end = largest_segment[-1]
        
        # Mark the start of this cluster's main block
        if main_start > 0:  # Don't duplicate (0,0)
            green_pixels_alt.append((main_start, main_start))
    
    # Use the alternative method if it gives fewer, more reasonable pixels
    if len(green_pixels_alt) < len(green_pixels) and len(green_pixels_alt) > 0:
        green_pixels = [(0, 0)] + sorted(green_pixels_alt)
    
    # Remove duplicates and sort
    green_pixels = sorted(list(set(green_pixels)))
    
    # === RED PIXELS: Hierarchy from MST ===
    k = len(np.unique(y))
    mst_edges = get_mst_edges(RiV)
    hierarchy_intervals = hierarchical_cuts(mst_edges, k, N)
    
    # Convert to (row, col) coordinates - lower triangle only
    red_pixels = [(end, start) for start, end in hierarchy_intervals if end > start]
    
    # Remove pixels too close to diagonal
    diag_margin = 3
    red_pixels = [(i, j) for i, j in red_pixels if (i - j) > diag_margin]
    
    # Remove red pixels that are also green pixels
    red_pixels = [(i, j) for i, j in red_pixels if (i, j) not in green_pixels]
    
    print(f"Generated {len(green_pixels)} green pixels and {len(red_pixels)} red pixels")
    
    return green_pixels, red_pixels, hierarchy_intervals


# FEATURE EXTRACTION 
def extract_features(RiV, pixel_coords, p=9):
    """Extract F2 features (54-dim) for pixel coordinates"""
    N = RiV.shape[0]
    pad = (p-1) // 2
    RiV = RiV/ np.max(RiV)
    RiV_pad = np.pad(RiV, pad, mode='constant', constant_values=1.0)

    
    features = []
    for (x, y) in pixel_coords:
        # Extract p x p patch
        # patch = RiV_pad[x-p//2:x+p//2+1, y-p//2:y+p//2+1]/np.max(RiV_pad)
        x, y = x + pad, y + pad
        
        # Divide into 9 regions (3x3 grid)
        regions = []
        deltas = [(-(p//2), 0), (0,1), (1, (p//2)+1)]
        for dxi, dxj in deltas: 
            for dyi, dyj in deltas: 
                reg = RiV_pad[x+dxi:x+dxj, y+dyi:y+dyj]
                regions.append(reg)
        
        # F2 features: 9 means + 9 vars + 36 inter-group vars
        feat = []
        for region in regions:
            feat.extend([np.mean(region.flatten()), np.var(region.flatten())])
        
        # Inter-group variances (all pairs)
        for i, j in combinations(range(9), 2):
            reg1, reg2 = regions[i].flatten(), regions[j].flatten()
            mu1, mu2 = np.mean(reg1), np.mean(reg2)
            n1, n2 = reg1.shape[0], reg2.shape[0]
            N = n1 + n2 
            w1, w2 = n1/N, n2/N 
            mu0 = np.mean(np.concatenate([reg1, reg2]))
            intervar = w1*(mu1 - mu0)**2 + w2*(mu2 - mu0)**2
            feat.append(intervar)
        
        features.append(feat)
    
    return np.array(features)


# TRAINING DATA GENERATION
def generate_training_data(n_datasets=1000, n_points=1000, random_state=42):
    """Generate balanced training data for both stages"""
    np.random.seed(random_state)
    
    stage1_X, stage1_y = [], []
    stage2_X, stage2_y = [], []
    
    for dataset_idx in tqdm(range(n_datasets), desc="Generating training data"):
        # Random k between 2 and 10 (as per paper)
        k = np.random.randint(2, 11)
        
        # Generate synthetic dataset with 1000 points
        X, y = generate_synthetic_dataset_training(
            n_samples=n_points,
            n_clusters=k,
            random_state=dataset_idx
        )
        
        # Distance matrix and iVAT
        R = squareform(pdist(X))
        RiV, order = iVAT(R)
        
        # Get ground truth pixels
        green_pixels, red_pixels, _ = get_green_red_pixels(X, y, RiV, order)
        
        # === STAGE 1: Diagonal pixels ===
        diagonal_pixels = [(i, i) for i in range(len(RiV))]
        stage1_pos = green_pixels
        stage1_neg = [p for p in diagonal_pixels if p not in stage1_pos]
        
        # Randomly sample negatives for balance
        if len(stage1_neg) > len(stage1_pos):
            neg_indices = np.random.choice(
                len(stage1_neg), 
                size=len(stage1_pos), 
                replace=False
            )
            stage1_neg = [stage1_neg[i] for i in neg_indices]
        
        # Extract features
        if len(stage1_pos) > 0:
            stage1_X_pos = extract_features(RiV, stage1_pos)
            stage1_X_neg = extract_features(RiV, stage1_neg)
            stage1_X.extend(stage1_X_pos.tolist())
            stage1_X.extend(stage1_X_neg.tolist())
            stage1_y.extend([1]*len(stage1_pos) + [0]*len(stage1_neg))
        
        # === STAGE 2: Vertical lines below greens ===
        stage2_candidates = []
        for gx, gy in green_pixels:
            stage2_candidates.extend([(j, gy) for j in range(gx+1, len(RiV))])
        
        stage2_pos = [(x, y) for x, y in red_pixels if x > y]  # Lower triangle
        stage2_neg = [p for p in stage2_candidates if p not in stage2_pos]
        
        # Randomly sample negatives
        if len(stage2_pos) > 0 and len(stage2_neg) > 0:
            n_neg = min(len(stage2_pos), len(stage2_neg))
            if len(stage2_neg) > n_neg:
                neg_indices = np.random.choice(
                    len(stage2_neg), 
                    size=n_neg, 
                    replace=False
                )
                stage2_neg = [stage2_neg[i] for i in neg_indices]
            
            # Extract features
            stage2_X_pos = extract_features(RiV, stage2_pos)
            stage2_X_neg = extract_features(RiV, stage2_neg)
            stage2_X.extend(stage2_X_pos.tolist())
            stage2_X.extend(stage2_X_neg.tolist())
            stage2_y.extend([1]*len(stage2_pos) + [0]*len(stage2_neg))
    
    # Convert to numpy arrays
    stage1_data = (np.array(stage1_X), np.array(stage1_y))
    stage2_data = (np.array(stage2_X), np.array(stage2_y))
    
    print(f"Stage 1: {len(stage1_y)} samples ({sum(stage1_y)} positive)")
    print(f"Stage 2: {len(stage2_y)} samples ({sum(stage2_y)} positive)")
    
    return stage1_data, stage2_data



# =============================================================================
# ML-aVAT PIPELINE
# =============================================================================

def train_mlavat():
    """Train Stage 1 & 2 classifiers"""
    (X1, y1), (X2, y2) = generate_training_data()
    
    # clf1 = RandomForestClassifier(n_estimators=100, random_state=42)
    clf1 = KNN(n_neighbors=5)

    clf1.fit(X1, y1)
    
    # clf2 = RandomForestClassifier(n_estimators=100, random_state=42)
    clf2 = KNN(n_neighbors=5)

    clf2.fit(X2, y2)
    
    return clf1, clf2

def mlavat_predict(RiV, clf1, clf2, p=9):
    """Run full ML-aVAT pipeline on iVAT image"""
    N = RiV.shape[0]
    
    # Stage 1: Classify diagonal pixels
    diagonal_pixels = [(i, i) for i in range(N)]
    X1_test = extract_features(RiV, diagonal_pixels, p)
    # green_pred = (clf1.predict_proba(X1_test)[:, 1] > 0.3).astype(np.int16)
    green_pred = clf1.predict(X1_test)

    green_pixels = [(i, i) for i, pred in enumerate(green_pred) if pred == 1]
    
    # Stage 2: Classify vertical lines below greens
    stage2_candidates = []
    for gx, gy in green_pixels:
        stage2_candidates.extend([(j, gy) for j in range(gx+1, N)])
    
    X2_test = extract_features(RiV, stage2_candidates, p)
    print(X2_test.shape)
    red_pred = clf2.predict(X2_test)
    red_pixels = [stage2_candidates[i] for i, pred in enumerate(red_pred) if pred == 1]
    
    return green_pixels, red_pixels


# COMPLETE PIPELINE USAGE
def run_complete_pipeline():
    """Run entire ML-aVAT pipeline"""
    # Generate data
    print("1. Generating synthetic data...")
    X, y = generate_synthetic_dataset_training(random_state=42)
    
    # Distance matrix + iVAT
    print("2. Computing distance matrix + iVAT...")
    R = squareform(pdist(X))
    RiV, order = iVAT(R)
    
    # Ground truth pixels (for visualization)
    print("3. Computing ground truth green/red pixels...")
    green_gt, red_gt, _ = get_green_red_pixels(X, y, RiV, order)
    
    # Train ML-aVAT
    print("4. Training ML-aVAT classifiers...")
    clf1, clf2 = train_mlavat()
    
    # ML-aVAT prediction
    print("5. Running ML-aVAT prediction...")
    green_pred, red_pred = mlavat_predict(RiV, clf1, clf2)
    
    
    print(f"\nGround Truth: {len(green_gt)} green, {len(red_gt)} red pixels")
    print(f"ML-aVAT Pred: {len(green_pred)} green, {len(red_pred)} red pixels")
    
    return X, RiV, green_gt, red_gt, green_pred, red_pred, clf1, clf2

# RUN PIPELINE
if __name__ == "__main__":
    X, RiV, green_gt, red_gt, green_pred, red_pred, clf1, clf2 = run_complete_pipeline()
