"""Hand-marked source frames for removing the original flatbed cargo."""

import cv2
import numpy as np

# left, top, right, bottom of cargo; rear cab x, near deck y, cabin-base y
_K = np.array(
    [
        (0, 296, 394, 421, 454, 386, 459, 421),
        (4, 359, 387, 475, 433, 429, 442, 406),
        (8, 410, 381, 519, 420, 471, 428, 399),
        (12, 455, 375, 556, 415, 508, 421, 397),
        (15, 485, 365, 580, 414, 529, 419, 383),
        (18, 509, 360, 601, 413, 548, 419, 363),
        (20, 525, 356, 613, 411, 558, 418, 359),
        (21, 532, 352, 619, 405, 567, 410, 357),
        (22, 538, 347, 625, 394, 579, 401, 354),
        (23, 545, 341, 631, 384, 585, 389, 356),
        (24, 551, 338, 635, 376, 588, 381, 356),
        (25, 556, 335, 641, 370, 595, 374, 359),
        (26, 561, 332, 644, 363, 602, 368, 360),
        (27, 567, 329, 649, 359, 608, 364, 365),
        (28, 573, 326, 654, 356, 615, 360, 367),
        (29, 579, 325, 658, 353, 620, 358, 371),
        (30, 584, 323, 662, 352, 628, 356, 374),
        (31, 589, 322, 665, 353, 633, 356, 374),
        (32, 593, 322, 669, 355, 636, 359, 375),
        (33, 598, 323, 673, 359, 639, 363, 376),
        (34, 602, 326, 677, 363, 642, 367, 376),
        (35, 607, 329, 681, 367, 647, 371, 375),
        (36, 612, 333, 685, 372, 652, 377, 371),
        (37, 616, 337, 688, 375, 655, 380, 369),
        (38, 621, 342, 690, 378, 659, 380, 367),
        (39, 624, 347, 693, 379, 662, 380, 365),
        (40, 629, 352, 697, 380, 665, 380, 365),
        (41, 633, 354, 700, 381, 668, 379, 365),
        (42, 637, 353, 703, 382, 671, 378, 365),
        (43, 642, 352, 704, 382, 674, 377, 364),
        (44, 646, 352, 684, 376, 676, 377, 364),
        (48, 659, 350, 696, 373, 691, 374, 363),
        (52, 673, 349, 708, 371, 701, 371, 361),
        (56, 685, 347, 720, 368, 712, 369, 359),
        (60, 697, 346, 730, 366, 722, 367, 358),
        (64, 708, 344, 740, 364, 733, 366, 356),
        (68, 717, 343, 749, 362, 742, 363, 355),
        (72, 727, 342, 756, 360, 751, 361, 354),
        (76, 737, 340, 765, 358, 759, 359, 352),
        (80, 745, 339, 771, 356, 767, 358, 351),
        (84, 752, 338, 779, 355, 773, 356, 350),
        (88, 759, 337, 785, 353, 781, 354, 349),
        (92, 765, 336, 790, 352, 786, 353, 348),
        (95, 771, 336, 795, 351, 791, 352, 347),
    ],
    float,
)

# Bounds of the carton as it clears the deck, including the later road slide.
_F = np.array(
    [
        (42, 659, 352, 703, 384),
        (43, 662, 353, 705, 390),
        (44, 666, 357, 707, 394),
        (45, 669, 363, 708, 399),
        (46, 671, 368, 710, 402),
        (47, 674, 373, 713, 405),
        (48, 678, 374, 718, 406),
        (50, 685, 373, 723, 404),
        (52, 689, 372, 728, 403),
        (56, 697, 371, 733, 401),
        (60, 706, 370, 741, 398),
        (64, 713, 369, 747, 397),
        (68, 719, 368, 752, 395),
        (72, 725, 367, 757, 393),
        (76, 731, 366, 763, 392),
        (80, 735, 365, 766, 391),
        (84, 739, 365, 770, 389),
        (88, 742, 364, 772, 388),
        (92, 745, 364, 775, 387),
        (95, 747, 363, 776, 386),
    ],
    float,
)


def _at(i, data):
    return [round(np.interp(i, data[:, 0], v)) for v in data.T[1:]]


def clean(i, frame, refs):
    """Remove source cargo in a copy of frame i (0..95).

    Keyed masks are specific to the unedited source. Its camera is fixed, so
    two separated frames expose the road and rails. No frame exposes the
    entire bed. Approximate its hidden surface with a shaded trapezoid, and
    warp the exposed rear chassis from frame 95 into the masked region.
    """
    if frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected 1280x720 BGR uint8 source")
    result = frame.copy()
    x, t, r, b, cab, near, far = _at(i, _K)
    z = np.interp(
        i,
        [0, 12, 18, 24, 36, 44, 60, 80, 95],
        [1, 0.80, 0.74, 0.68, 0.58, 0.53, 0.46, 0.39, 0.35],
    )
    left = x - 14
    top = t - 12
    right = r + 14
    bottom = b + 12
    if i >= 42:
        a, u, h, j = _at(i, _F)
        left = min(left, a - 16)
        right = max(right, h + 45)
        bottom = max(bottom, j + 24)
    yy, xx = np.mgrid[top:bottom, left:right]

    def ref(n):
        return refs[n][top:bottom, left:right]

    src = frame[top:bottom, left:right]
    bg = np.where((xx < 550)[..., None], ref(95), ref(0)).copy()
    mask = np.zeros(xx.shape, np.uint8)
    cv2.rectangle(
        mask, (x - left - 4, t - top - 4), (r - left + 4, b - top + 3), 255, -1
    )
    # Continue the moving cab and platform through the occluded area.
    w = 150 * z
    rear = x - np.interp(
        i, [0, 12, 18, 24, 30, 36, 41, 95], [78, 52, 38, 28, 20, 12, 6, 2]
    )

    front = far + 0.03 * (xx - cab)
    back = near + 0.05 * (xx - x)
    edge = near - 4 * z + (xx - rear) * (far - near + 4 * z) / (cab - rear)
    cabmask = (xx >= cab) & (yy <= front)
    stripes = np.clip(yy, 0, 719)
    column = np.clip(cab + np.rint(63 * z).astype(int), 0, 1279)
    cabcol = frame[stripes, column].copy()
    bad = (np.max(cabcol, axis=2) > 59) | (cabcol[..., 2] > cabcol[..., 0])
    cabcol[bad] = [35, 34, 24]
    bg[cabmask] = cabcol[cabmask]
    bed = (yy >= np.where(xx < cab, edge, front)) & (yy <= back) & (xx >= rear)
    if i >= 25 and i <= 35:
        bed = (
            (yy >= np.minimum(back - 5 * z, np.where(xx < cab, edge, front)))
            & (yy <= np.maximum(front + 2, back))
            & (xx >= rear)
        )
    grad = np.clip((xx - rear) / w, 0, 1)
    grad = grad**2
    bright = (1 - grad) * np.interp(
        i, [0, 19, 26, 33, 39, 46], [235, 235, 4, 0, 215, 197]
    ) + 29
    bright = np.clip(bright, 0, 239)
    color = np.stack([bright + 5, bright + 2, bright], axis=-1)
    bg[bed] = color[bed].astype(np.uint8)
    # Rear face uncovered where the second box falls off.
    if i >= 42:
        cv2.rectangle(
            mask, (a - left - 4, u - top - 4), (h - left + 4, j - top + 3), 255, -1
        )
        # Back bumper and wheels, sampled once the rear is visible.
        scale = z / 0.35
        rx = np.rint((xx - x) / scale + 771).astype(int)
        tyre_y = np.interp(
            i,
            [42, 48, 56, 64, 72, 80, 88, 95],
            [409, 403, 396, 390, 384, 379, 373, 369],
        )
        ry = np.rint((yy - near) * 17 / (tyre_y - near) + 352).astype(int)
        chassis = (ry >= 351) & (ry <= 379) & (rx >= 771) & (rx <= 815)
        chassis &= (ry < 363) | (rx >= 774)
        rx = np.where((ry >= 363) & (rx < 779), 779, rx)
        if i >= 51:
            sh = np.array(
                [
                    [a - 1, j - 7],
                    [h, j - 7],
                    [h + round(32 * scale), j + round(6 * scale)],
                    [h + round(22 * scale), j + round(9 * scale)],
                    [a + 6, j + round(5 * scale)],
                ]
            )
            cv2.fillConvexPoly(mask, (sh - [left, top]).astype(np.int32), 255)
        bg[chassis] = refs[95][ry[chassis], rx[chassis]]
    if i < 42:
        keep = (yy > np.maximum(b + 1, back)) | ((yy > back - 2) & (yy > b))
        mask[keep] = 0
    bg = cv2.GaussianBlur(bg, (5, 5), 0.95)
    alpha = cv2.GaussianBlur(mask, (7, 7), 1.25).astype("f")[..., None] / 255.0
    result[top:bottom, left:right] = np.rint(bg * alpha + src * (1 - alpha)).astype(
        "uint8"
    )
    return result
