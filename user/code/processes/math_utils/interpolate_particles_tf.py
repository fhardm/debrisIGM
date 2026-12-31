from math_utils.interpolate_bilinear_tf import interpolate_bilinear_tf


def interpolate_particles_2d_tf(U, V, W, SMB, THK, TOPG, indices):
    u = interpolate_bilinear_tf(U[..., None], indices)[:, :, 0]
    v = interpolate_bilinear_tf(V[..., None], indices)[:, :, 0]
    w = interpolate_bilinear_tf(W[..., None], indices)[:, :, 0]
    smb = interpolate_bilinear_tf(SMB[None, ..., None], indices)[0, :, 0]
    thk = interpolate_bilinear_tf(THK[None, ..., None], indices)[0, :, 0]
    topg = interpolate_bilinear_tf(TOPG[None, ..., None], indices)[0, :, 0]
    return u, v, w, smb, thk, topg
