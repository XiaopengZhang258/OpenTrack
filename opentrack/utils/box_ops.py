import numpy as np
import torch
from torchvision.ops.boxes import box_area


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_ltwh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [x0, y0, (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def box_ltwh_to_xyxy(x):
    l, t, w, h = x.unbind(-1)
    b = [l, t, (l + w), (t + h)]
    return torch.stack(b, dim=-1)


def box_cxcywh_to_ltwh(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [x_c - w / 2, y_c - h / 2,
         w, h]
    return torch.stack(b, dim=-1)


def box_ltwh_to_cxcywh(x):
    l, t, w, h = x.unbind(-1)
    b = [l + w / 2, t + h / 2,
         w, h]
    return torch.stack(b, dim=-1)



# modified from torchvision to also return the union
def box_iou(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    union = area1[:, None] + area2 - inter

    iou = inter / union
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format

    Returns a [N, M] pairwise matrix, where N = len(boxes1)
    and M = len(boxes2)
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    area = wh[:, :, 0] * wh[:, :, 1]

    return iou - (area - union) / area


def masks_to_boxes(masks):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    x_mask = (masks * x.unsqueeze(0))
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    y_mask = (masks * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    return torch.stack([x_min, y_min, x_max, y_max], 1)


def bbox_overlaps(bboxes1, bboxes2, mode='iou', aligned=True):
    """
    calculate the overlap between boxes.
    :param bboxes1: ndarray: shape (N, 4) of [l, t, w, h] format
    :param bboxes2: ndarray: shape (M, 4) of [l, t, w, h] format
    :param mode: 'iou' and other measurement
    :param aligned: if True, return shape should be (N,), elif False return shape should be(N, M)
    :return:
    """

    assert mode == 'iou', "Only 'iou' mode is supported in this implementation"
    assert bboxes1.shape[-1] == 4 and bboxes2.shape[-1] == 4

    # 将 [l, t, w, h] 转换为 [x1, y1, x2, y2] 标准格式
    b1_x1 = bboxes1[:, 0]
    b1_y1 = bboxes1[:, 1]
    b1_x2 = bboxes1[:, 0] + bboxes1[:, 2]  # l + w
    b1_y2 = bboxes1[:, 1] + bboxes1[:, 3]  # t + h

    b2_x1 = bboxes2[:, 0]
    b2_y1 = bboxes2[:, 1]
    b2_x2 = bboxes2[:, 0] + bboxes2[:, 2]  # l + w
    b2_y2 = bboxes2[:, 1] + bboxes2[:, 3]  # t + h

    # 计算面积
    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

    if aligned:
        assert bboxes1.shape[0] == bboxes2.shape[0], "Aligned mode requires equal number of boxes"

        inter_x1 = np.maximum(b1_x1, b2_x1)
        inter_y1 = np.maximum(b1_y1, b2_y1)
        inter_x2 = np.minimum(b1_x2, b2_x2)
        inter_y2 = np.minimum(b1_y2, b2_y2)

        inter_w = np.maximum(0, inter_x2 - inter_x1)
        inter_h = np.maximum(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        union_area = area1 + area2 - inter_area

        ious = inter_area / np.maximum(union_area, 1e-6)
        return ious

    else:
        N, M = bboxes1.shape[0], bboxes2.shape[0]
        ious = np.zeros((N, M), dtype=np.float32)

        for i in range(N):
            x1, y1, x2, y2 = b1_x1[i], b1_y1[i], b1_x2[i], b1_y2[i]
            a1 = area1[i]

            inter_x1 = np.maximum(x1, b2_x1)
            inter_y1 = np.maximum(y1, b2_y1)
            inter_x2 = np.minimum(x2, b2_x2)
            inter_y2 = np.minimum(y2, b2_y2)

            inter_w = np.maximum(0, inter_x2 - inter_x1)
            inter_h = np.maximum(0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h

            union_area = a1 + area2 - inter_area

            ious[i, :] = inter_area / np.maximum(union_area, 1e-6)

        return ious
