import numpy as np
import motmetrics as mm

from .box_ops import bbox_overlaps


def compute_sot_ope(boxes, annotations):
    """
    eval the single video sot metrics(include success).
    :param boxes: shape [N, 4] in (l, t, w, h) format.
    :param annotations: [N, 5] in (v, l, t, w, h) format.
    :return: Dict[str, list].
    """

    visibility_flags = (annotations[:, 1] == 1) & (annotations[:, -1] > 0) & (annotations[:, -2] > 0)
    valid_length = visibility_flags.sum()
    gt_bboxes = annotations[visibility_flags, 2:]
    pred_bboxes = boxes[visibility_flags]

    assert len(gt_bboxes) == len(pred_bboxes), ('Please filter out the invalid frames to ensure the number of '
                                                'predicted bboxes is consistent with gt.')
    assert np.all(gt_bboxes[:, 2:] > 0), "'w' and 'h' must be greater than 0! (in predicted bboxes)"
    assert np.all(pred_bboxes[:, 2:] > 0), "'w' and 'h' must be greater than 0! (in gt bboxes)"

    # eval success based on iou
    iou_th = np.arange(0, 1.05, 0.05)
    success = success_overlap(gt_bboxes, pred_bboxes, iou_th, valid_length)

    # eval precision
    gt_bboxes_center = np.array(
        (0.5 * gt_bboxes[:, 2] + gt_bboxes[:, 0],
         0.5 * gt_bboxes[:, 3] + gt_bboxes[:, 1])).T
    pred_bboxes_center = np.array(
        (0.5 * pred_bboxes[:, 2] + pred_bboxes[:, 0],
         0.5 * pred_bboxes[:, 3] + pred_bboxes[:, 1])).T
    pixel_offset_th = np.arange(0, 51, 1)
    precision = success_error(gt_bboxes_center, pred_bboxes_center, pixel_offset_th, valid_length)

    # eval normed precision
    gt_bboxes_wh = np.array((gt_bboxes[:, 2],
                             gt_bboxes[:, 3])).T
    norm_gt_bboxes_center = gt_bboxes_center / (gt_bboxes_wh + 1e-16)
    norm_pred_bboxes_center = pred_bboxes_center / (gt_bboxes_wh + 1e-16)
    norm_pixel_offset_th = pixel_offset_th / 100.
    norm_precision = success_error(norm_gt_bboxes_center, norm_pred_bboxes_center, norm_pixel_offset_th, valid_length)

    eval_results = dict(
        success=success.mean()* 100, norm_precision=norm_precision[20], precision=precision[20])
    return eval_results


def compute_state_accuracy(annotations, predict_vis_flags, predict_boxes):
    """
    State Accuracy from 'Anti-UAV: A Large-Scale Benchmark for Vision-Based UAV Tracking'
    """
    acc = 0.0
    publish = 0.0  # second item of sot_acc
    visibility_flags = annotations[:, 1]
    boxes = annotations[:, 2:]
    t = len(visibility_flags)-1
    t_visible = 0
    # ship the first frame
    for i in range(1, t):
        if visibility_flags[i] == 1 and not (boxes[i] == 0.0).all():
            t_visible += 1
            if predict_vis_flags[i] == 0:
                publish += 1
                continue
            else:
                acc += calculate_iou(boxes[i], predict_boxes[i])
        else:
            acc += 1 if predict_vis_flags[i] == 0 else 0
    acc = acc/t  # - 0.2 * np.power((publish/t_visible), 0.3)

    return acc


def calculate_iou(box_1, box_2):
    """
    Calculate the Intersection over Union (IoU) between the two boxes.
    :param box_1: np.ndarray [left, top, with, height]
    :param box_2: np.ndarray [left, top, with, height]
    :return: float
    """
    # Union + Intersection
    union_inter = np.prod(box_1[2:]) + np.prod(box_2[2:])

    # Intersection
    corners_1 = np.array([
        box_1[0], box_1[1], box_1[0] + box_1[2], box_1[1] + box_1[3]
    ])
    corners_2 = np.array([
        box_2[0], box_2[1], box_2[0] + box_2[2], box_2[1] + box_2[3]
    ])

    lt = np.maximum(corners_1[:2], corners_2[:2])
    rb = np.minimum(corners_1[2:], corners_2[2:])
    intersection = np.clip(rb-lt, a_min=0, a_max=np.inf)
    intersection = np.prod(intersection)

    iou = intersection / (union_inter - intersection)
    return iou


def compute_clear_mot(predict: np.ndarray, annotations: np.ndarray):
    acc = mm.MOTAccumulator(auto_id=True)
    max_frame = int(max(predict[:, 0].max(), annotations[:, 0].max()))
    for frame in range(1, max_frame + 1):
        gt_dets = annotations[annotations[:, 0] == frame, 1:6]
        t_dets = predict[predict[:, 0] == frame, 1:6]

        gt_ids = gt_dets[:, 0].astype(int).tolist() if len(gt_dets) > 0 else []
        t_ids = t_dets[:, 0].astype(int).tolist() if len(t_dets) > 0 else []
        if len(gt_ids) > 0 and len(t_ids) > 0:
            C = mm.distances.iou_matrix(gt_dets[:, 1:5], t_dets[:, 1:5], max_iou=0.5)
        else:
            C = np.empty((len(gt_ids), len(t_ids)))
        acc.update(gt_ids, t_ids, C)

    mh = mm.metrics.create()
    summary = mh.compute(acc,
                         metrics=mm.metrics.motchallenge_metrics,
                         name='acc')
    str_summary = mm.io.render_summary(summary,
                                       formatters=mh.formatters,
                                       namemap=mm.io.motchallenge_metric_names)
    return summary.iloc[0].to_dict(), str_summary


def success_overlap(gt_bboxes, pred_bboxes, iou_th, valid_length):
    """
    calculate the success in different iou threshold
    :param gt_bboxes: of shape (video_length, 4) in [l, t, w, h] format.
    :param pred_bboxes: the same as gt_bboxes.
    :param iou_th: iterable like np.arange(0, 1.05, 0.05).
    :param valid_length: the number of the frames that have object.
    :return: np.ndarray: the success in different iou_thresh
    """

    success = np.zeros(len(iou_th))
    iou = bbox_overlaps(gt_bboxes, pred_bboxes)

    for i in range(len(iou_th)):
        success[i] = np.sum(iou > iou_th[i]) / float(valid_length)
    return success


def success_error(gt_bboxes_center, pred_bboxes_center, pixel_offset_th,
                  valid_length):
    """
    Evaluation based on pixel offset.
    Args:
        gt_bboxes_center (ndarray): of shape (video_length, 2) in [cx, cy] format.
        pred_bboxes_center (ndarray): of shape (video_length, 2) in [cx, cy] format.
        pixel_offset_th (ndarray): Different threshold of pixel offset.
        valid_length (int): the number of the frames that have object.

    Returns:
        ndarray: The evaluation results at different threshold of pixel offset.
    """
    success = np.zeros(len(pixel_offset_th))
    dist = np.sqrt(np.sum((gt_bboxes_center - pred_bboxes_center)**2, axis=1))
    for i in range(len(pixel_offset_th)):
        success[i] = np.sum(dist <= pixel_offset_th[i]) / float(valid_length)
    return success

