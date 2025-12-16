import numpy as np


def VAT(R):
    N, M = R.shape
    K = list(range(N)); J = K.copy()
    max_idx = np.unravel_index(np.argmax(R), R.shape)
    I = [max_idx[0]]; J.remove(I[0])
    min_vals = R[I[0], J]; min_idx = np.argmin(min_vals)
    I.append(J[min_idx]); J.remove(J[min_idx])
    C = [0, 0]; cut = np.zeros(N); cut[1] = min_vals[min_idx]
    for r in range(2, N-1):
        distances = R[np.ix_(I, J)]
        min_idx_flat = np.argmin(distances)
        i_idx, j_idx = np.unravel_index(min_idx_flat, distances.shape)
        I.append(J[j_idx]); J.remove(J[j_idx])
        C.append(i_idx); cut[r] = distances[i_idx, j_idx]
    distances = R[np.ix_(I, J)]
    min_idx = np.argmin(distances)
    I.append(J[0]); C.append(min_idx)
    cut[N-1] = distances.flatten()[min_idx]
    RV = R[np.ix_(I, I)]
    return RV, np.array(C), np.array(I), np.array(I), cut


def iVAT(R, VAT_flag=False):
    N = len(R)
    reordering_mat = np.zeros(N, dtype=int)
    reordering_mat[0] = 0
    RV, C, I, RI, cut = VAT(R)
    RiV = np.zeros((N, N))
    for r in range(1, N):
        c = list(range(r))
        RiV[r, c] = RV[r, C[r]]
        cnei = [x for x in c if x != C[r]]
        if cnei:
            RiV[r, cnei] = np.maximum(RiV[r, cnei], RiV[C[r], cnei])
        RiV[c, r] = RiV[r, c]
    return RiV, I
