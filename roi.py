"""Work on LPS-aligned NIfTI volumes. Arrays use z, y, x order."""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi


def largest(mask):
    labels, n = ndi.label(mask > 0, ndi.generate_binary_structure(3, 1))
    if not n:
        raise ValueError("Empty localization")
    return labels == 1 + np.bincount(labels.ravel())[1:].argmax()


def read_lps(path):
    img = sitk.ReadImage(str(path))
    if img.GetDimension() != 3 or img.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("A scalar 3D volume is required")
    img = sitk.DICOMOrient(img, "LPS")
    if not np.allclose(np.reshape(img.GetDirection(), (3, 3)), np.eye(3), atol=1e-5):
        raise ValueError("Oblique grid: align all paired images to LPS before use")
    return img


def pair(ct, path):
    image = read_lps(path)
    if image.GetSize() != ct.GetSize() or not np.allclose(
            image.GetOrigin() + image.GetSpacing() + image.GetDirection(),
            ct.GetOrigin() + ct.GetSpacing() + ct.GetDirection(), atol=1e-4, rtol=0):
        raise ValueError("CT and mask grids differ")
    return image


def prepare(row, pars, use_ossicle=False):
    """Resample just the physical support of the expanded bounding box."""
    ct = read_lps(row['ct'])
    nav = pair(ct, row['nav'])
    mask = largest(sitk.GetArrayViewFromImage(nav))
    q1, med, q3 = np.percentile(sitk.GetArrayViewFromImage(ct)[mask], [25, 50, 75])
    if not q3 > q1:
        raise ValueError("Invalid CT interquartile range")
    nav = sitk.GetImageFromArray(mask.astype('uint8'))
    nav.CopyInformation(ct)
    base = np.array(ct.GetSpacing())
    step = pars['spacing_mm']
    points = np.argwhere(mask)[:, ::-1]
    lo = np.maximum(0, np.floor(points.min(0) - pars['margin_mm'] / base)).astype(int)
    hi = np.minimum(np.array(ct.GetSize()) - 1,
                    np.ceil(points.max(0) + pars['margin_mm'] / base)).astype(int)
    shape = 1 + np.floor((hi - lo) * base / step).astype(int)
    grid = sitk.Image(shape.tolist(), sitk.sitkUInt8)
    grid.SetOrigin(ct.TransformIndexToPhysicalPoint(lo.tolist()))
    grid.SetSpacing([float(step)] * 3)

    def resample(img, label):
        method = sitk.sitkNearestNeighbor if label else sitk.sitkLinear
        obj = sitk.Resample(img, grid, sitk.Transform(), method, 0., sitk.sitkFloat32)
        arr = sitk.GetArrayFromImage(obj)
        if row['side'] == 'L':
            arr = arr[:, :, ::-1].copy()
        return arr
    vol = resample(ct, False)
    limit = pars['clip']
    vol = np.clip((vol - float(med)) / float(q3 - q1), -limit, limit) / limit
    loc = resample(nav, True) > 0
    if not loc.any() or not np.isfinite(vol).all():
        raise ValueError("Check spacing and intensity range")
    target = None
    if use_ossicle:
        target = resample(pair(ct, row['ossicle']), True) > 0
        if not target.any():
            raise ValueError("Training mask has no foreground on the resampled support")
    return vol.astype(np.float32), np.argwhere(loc).mean(0), target


def fit_bounds(train_items, pars):
    # Reflected x increases medially, y posteriorly, z superiorly.
    lows, highs = [], []
    for _, center, mask in train_items:
        if mask is None:
            continue
        coords = (np.argwhere(mask) - center) * pars['spacing_mm']
        lows.append(coords.min(0))
        highs.append(coords.max(0))
    if not lows:
        raise ValueError("Directional crop requires training type I/II masks")
    margin = pars['directional_margin_mm']
    return [(np.minimum(np.min(lows, 0), 0) - margin).tolist(),
            (np.maximum(np.max(highs, 0), 0) + margin).tolist()]


def crop(item, bounds, pars):
    vol, center, target = item
    if bounds is not None:
        low, high = center + np.array(bounds) / pars['spacing_mm']
        start = np.maximum(np.floor(low).astype(int), 0)
        end = np.minimum(np.ceil(high).astype(int) + 1, vol.shape)
        if np.any(start >= end):
            raise ValueError("Empty crop")
        sl = tuple(slice(a, b) for a, b in zip(start, end))
        vol = vol[sl]
        if target is not None:
            target = target[sl]
    hits = None
    if target is not None:
        if not target.any():
            raise ValueError("Directional crop missed the training mask")
        hits = [np.moveaxis(target, j, 0).reshape(vol.shape[j], -1).any(1) for j in range(3)]
    return vol, hits

