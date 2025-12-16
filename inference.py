import pickle
import numpy as np
from datagen import *
from sklearn.cluster import DBSCAN
import matplotlib.patches as patches


class Inference: 
    """Given a iVAT image it will predict number of clusters"""
    def __init__(self, clf_path="models"):
        with open(f"{clf_path}/clf1.pkl", "rb") as f: 
            self.clf1 = pickle.load(f) 
            f.close()
    
    def run_pipeline(self, RiV: np.ndarray,  savepath: str = None, clf1_thres: float = 0.5):
        N = RiV.shape[0]
    
        # Stage 1: Classify diagonal pixels
        diagonal_pixels = [(i, i) for i in range(N)]
        X1_test = extract_features(RiV, diagonal_pixels)
        green_pred = (self.clf1.predict_proba(X1_test)[:, 1] > clf1_thres).astype(np.int16)
        green_pixels = [(i, i) for i, pred in enumerate(green_pred) if pred == 1]
        if (0,0) not in green_pixels:
            green_pixels.insert(0, (0,0))
        if (N-1, N-1) not in green_pixels: 
            green_pixels.append((N-1, N-1))
        green_pixels = np.array(green_pixels)

        # Trim closer points
        db = DBSCAN(eps=50, min_samples=1).fit(green_pixels)
        labels = db.labels_
        cluster_centers = []
        for label in set(labels):
            cluster = green_pixels[labels == label]
            center = cluster.mean(axis=0)
            center = center.astype(np.int16)
            cluster_centers.append(tuple(center))
        cluster_centers = np.array(cluster_centers) 

        # Find bounding boxes
        boxes = []
        for i in range(len(cluster_centers) - 1):
            (x1, y1) = cluster_centers[i]
            (x2, y2) = cluster_centers[i + 1]

            xmin = min(x1, x2)
            ymin = min(y1, y2)
            width  = abs(x2 - x1)
            height = abs(y2 - y1)

            if height < N*(0.05): # if box is too small, just reject the box 
                continue

            boxes.append((xmin, ymin, width, height))
        n_clusters = len(boxes) 

        # save the image
        if savepath: 
            fig, ax = plt.subplots()
            # Draw stored boxes
            for (xmin, ymin, w, h) in boxes:
                rect = patches.Rectangle(
                    (xmin, ymin),
                    w, h,
                    linewidth=1,
                    edgecolor='red',
                    facecolor='none'
                )
                ax.add_patch(rect)

            # Optional: plot centers for reference
            ax.scatter(cluster_centers[:, 0], cluster_centers[:, 1], c='green')
            ax.imshow(RiV/np.max(RiV), cmap='gray')

            ax.set_aspect('equal', adjustable='box')
            plt.axis('off')
            # ax.set_title("Deferred Drawing of Boxes")
            plt.savefig(savepath,  bbox_inches='tight', pad_inches=0)
            # plt.show()
        
        return n_clusters





