import contextlib
import csv
import io
import itertools
import logging
import math
import os.path as osp
import warnings
from collections import OrderedDict

import mmcv
import numpy as np
import torch
from mmcv import print_log
from pycocotools.cocoeval import COCOeval
from terminaltables import AsciiTable

from .building_dual import get_offset_map
from .builder import DATASETS
from .coco import CocoDataset
from ..core import encode_mask_results


@DATASETS.register_module()
class BONAI(CocoDataset):
    CLASSES = ("building",)

    def __init__(
        self,
        ann_file,
        pipeline,
        classes=None,
        data_root=None,
        img_prefix="",
        seg_prefix=None,
        edge_prefix=None,
        side_face_prefix=None,
        offset_field_prefix=None,
        proposal_file=None,
        test_mode=False,
        filter_empty_gt=True,
        gt_footprint_csv_file=None,
        bbox_type="roof",
        mask_type="roof",
        offset_coordinate="rectangle",
        resolution=0.6,
        ignore_buildings=True,
    ):
        super().__init__(
            ann_file=ann_file,
            pipeline=pipeline,
            classes=classes,
            data_root=data_root,
            img_prefix=img_prefix,
            seg_prefix=seg_prefix,
            proposal_file=proposal_file,
            test_mode=test_mode,
            filter_empty_gt=filter_empty_gt,
        )
        self.ann_file = ann_file
        self.bbox_type = bbox_type
        self.mask_type = mask_type
        self.offset_coordinate = offset_coordinate
        self.resolution = resolution
        self.ignore_buildings = ignore_buildings
        self.gt_footprint_csv_file = gt_footprint_csv_file

        self.edge_prefix = edge_prefix
        self.side_face_prefix = side_face_prefix
        self.offset_field_prefix = offset_field_prefix

        if self.data_root is not None:
            if not (self.edge_prefix is None or osp.isabs(self.edge_prefix)):
                self.edge_prefix = osp.join(self.data_root, self.edge_prefix)
            if not (self.side_face_prefix is None or osp.isabs(self.side_face_prefix)):
                self.side_face_prefix = osp.join(self.data_root, self.side_face_prefix)
            if not (self.offset_field_prefix is None or osp.isabs(self.offset_field_prefix)):
                self.offset_field_prefix = osp.join(self.data_root, self.offset_field_prefix)

    def pre_pipeline(self, results):
        super(BONAI, self).pre_pipeline(results)
        results["edge_prefix"] = self.edge_prefix
        results["edge_fields"] = []

        results["side_face_prefix"] = self.side_face_prefix
        results["side_face_fields"] = []

        results["offset_field_prefix"] = self.offset_field_prefix
        results["offset_field_fields"] = []

    def get_properties(self, idx):
        img_id = self.data_infos[idx]["id"]
        ann_ids = self.coco.get_ann_ids(img_ids=[img_id])
        ann_info = self.coco.load_anns(ann_ids)

        return ann_info[0].keys()

    def _filter_imgs(self, min_size=32):
        """Filter images too small or without ground truths."""
        valid_inds = []
        ids_with_ann = set(_["image_id"] for _ in self.coco.anns.values())
        for i, img_info in enumerate(self.data_infos):
            img_id = img_info["id"]
            ann_ids = self.coco.getAnnIds(imgIds=[img_id])
            ann_info = self.coco.loadAnns(ann_ids)
            all_iscrowd = all([_["iscrowd"] for _ in ann_info])
            if self.filter_empty_gt and (self.img_ids[i] not in ids_with_ann or all_iscrowd):
                continue
            if min(img_info["width"], img_info["height"]) >= min_size:
                valid_inds.append(i)
        return valid_inds

    def _parse_ann_info(self, img_info, ann_info):
        """Parse bbox and mask annotation.

        Args:
            ann_info (list[dict]): Annotation info of an image.
            with_mask (bool): Whether to parse mask annotations.

        Returns:
            dict: A dict containing the following keys: bboxes, bboxes_ignore,
                labels, masks, seg_map. "masks" are raw annotations and not
                decoded into binary masks.
        """
        gt_bboxes = []
        gt_labels = []
        gt_bboxes_ignore = []
        gt_masks = []
        gt_roof_masks = []
        gt_footprint_masks = []
        gt_offsets = []
        gt_heights = []
        gt_angles = []
        gt_mean_angle = 0.0
        gt_roof_bboxes = []
        gt_footprint_bboxes = []
        gt_only_footprint_flag = 0

        for ann in ann_info:
            if ann.get("ignore", False):
                continue

            # bbox type may be roof, building and footprint, set it in the config file
            # if self.bbox_type == "roof":
            #     x1, y1, w, h = ann["roof_bbox"]
            # elif self.bbox_type == "building":
            #     x1, y1, w, h = ann["building_bbox"]
            # elif self.bbox_type == "footprint":
            #     x1, y1, w, h = ann["footprint_bbox"]
            # else:
            #     raise (TypeError(f"unsupported bbox_type={self.bbox_type}"))

            x1, y1, w, h = ann["bbox"]

            inter_w = max(0, min(x1 + w, img_info["width"]) - max(x1, 0))
            inter_h = max(0, min(y1 + h, img_info["height"]) - max(y1, 0))
            if inter_w * inter_h == 0:
                continue

            if ann["area"] <= 0 or w < 1 or h < 1:
                continue
            if ann["category_id"] not in self.cat_ids:
                continue
            bbox = [x1, y1, x1 + w, y1 + h]

            if ann.get("iscrowd", False) and self.ignore_buildings:
                gt_bboxes_ignore.append(bbox)
            else:
                gt_bboxes.append(bbox)
                gt_labels.append(self.cat2label[ann["category_id"]])
                # gt_roof_masks.append(ann["segmentation"])
                gt_roof_masks.append(ann["roof_mask"])
                if 'footprint_mask' in ann:
                    gt_footprint_masks.append([ann["footprint_mask"]])

                if "roof_bbox" in ann:
                    x1, y1, w, h = ann["roof_bbox"]
                    gt_roof_bboxes.append([x1, y1, x1 + w, y1 + h])

                if "footprint_bbox" in ann:
                    x1, y1, w, h = ann["footprint_bbox"]
                    gt_footprint_bboxes.append([x1, y1, x1 + w, y1 + h])

                gt_only_footprint_flag = ann.get("only_footprint", 0)
                if gt_only_footprint_flag == 0:
                    if self.mask_type == "roof":
                        # gt_masks.append(ann["segmentation"])
                        gt_masks.append(ann["roof_mask"])
                    elif self.mask_type == "footprint":
                        gt_masks.append([ann["footprint_mask"]])
                    else:
                        raise (TypeError(f"unsupported mask_type={self.mask_type}"))
                else:
                    gt_masks.append([ann["footprint_mask"]])

                # rectangle coordinate -> offset = (x, y)
                # polar coordinate -> offset = (length, theta)
                if "offset" in ann:
                    if self.offset_coordinate == "rectangle":
                        gt_offsets.append(ann["offset"])
                    elif self.offset_coordinate == "polar":
                        offset_x, offset_y = ann["offset"]
                        length = math.sqrt(offset_x**2 + offset_y**2)
                        angle = math.atan2(offset_y, offset_x)
                        gt_offsets.append([length, angle])
                    else:
                        raise (RuntimeError(f"unsupported coordinate={self.offset_coordinate}"))
                else:
                    gt_offsets.append([0, 0])

                if "building_height" in ann:
                    gt_heights.append([ann["building_height"]])
                else:
                    gt_heights.append([0.0])

                if "offset" in ann and "building_height" in ann:
                    offset_x, offset_y = ann["offset"]
                    height = ann["building_height"]
                    angle = math.atan2(
                        math.sqrt(offset_x**2 + offset_y**2) * self.resolution, height
                    )

                    gt_angles.append(angle)

        if gt_bboxes:
            gt_bboxes = np.array(gt_bboxes, dtype=np.float32)
            gt_roof_bboxes = np.array(gt_roof_bboxes, dtype=np.float32)
            gt_footprint_bboxes = np.array(gt_footprint_bboxes, dtype=np.float32)
            gt_labels = np.array(gt_labels, dtype=np.int64)
            gt_offsets = np.array(gt_offsets, dtype=np.float32)
            gt_heights = np.array(gt_heights, dtype=np.float32)
            gt_mean_angle = float(np.array(gt_angles, dtype=np.float32).mean())
            gt_only_footprint_flag = float(gt_only_footprint_flag)
        else:
            gt_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_roof_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_footprint_bboxes = np.zeros((0, 4), dtype=np.float32)
            gt_labels = np.array([], dtype=np.int64)
            gt_offsets = np.zeros((0, 2), dtype=np.float32)
            gt_heights = np.zeros((0, 1), dtype=np.float32)
            gt_mean_angle = 0.0001
            gt_only_footprint_flag = 0

        if gt_bboxes_ignore:
            gt_bboxes_ignore = np.array(gt_bboxes_ignore, dtype=np.float32)
        else:
            gt_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)

        seg_map = img_info["filename"].replace("jpg", "png")
        edge_map = img_info["filename"].replace("jpg", "png")
        side_face_map = img_info["filename"].replace("jpg", "png")
        offset_field = img_info["filename"].replace("png", "npy")

        ann = dict(
            bboxes=gt_bboxes,
            labels=gt_labels,
            bboxes_ignore=gt_bboxes_ignore,
            masks=gt_masks,
            roof_masks=gt_roof_masks,
            footprint_masks=gt_footprint_masks,
            seg_map=seg_map,
            offsets=gt_offsets,
            building_heights=gt_heights,
            angle=gt_mean_angle,
            edge_map=edge_map,
            side_face_map=side_face_map,
            roof_bboxes=gt_roof_bboxes,
            footprint_bboxes=gt_footprint_bboxes,
            offset_field=offset_field,
            only_footprint_flag=gt_only_footprint_flag,
        )

        return ann

    def _segm2json(self, results):
        bbox_json_results = []
        segm_json_results = []
        for idx in range(len(self)):
            img_id = self.img_ids[idx]
            if len(results[idx]) == 2:
                det, seg = results[idx]
            elif len(results[idx]) == 3:
                det, seg, offset = results[idx]
            elif len(results[idx]) == 4:
                det, seg, offset, building_height = results[idx]
            elif len(results[idx]) == 5:
                det, seg, offset, building_height, footprint_seg = results[idx]
            else:
                raise (RuntimeError("unsupported len(results[idx])=", len(results[idx])))
            for label in range(len(det)):
                # bbox results
                bboxes = det[label]
                for i in range(bboxes.shape[0]):
                    data = dict()
                    data["image_id"] = img_id
                    data["bbox"] = self.xyxy2xywh(bboxes[i])
                    data["score"] = float(bboxes[i][4])
                    data["category_id"] = self.cat_ids[label]
                    bbox_json_results.append(data)

                # segm results
                # some detectors use different scores for bbox and mask
                if isinstance(seg, tuple):
                    segms = seg[0][label]
                    mask_score = seg[1][label]
                else:
                    segms = seg[label]
                    mask_score = [bbox[4] for bbox in bboxes]
                for i in range(bboxes.shape[0]):
                    data = dict()
                    data["image_id"] = img_id
                    data["bbox"] = self.xyxy2xywh(bboxes[i])
                    data["score"] = float(mask_score[i])
                    data["category_id"] = self.cat_ids[label]
                    if isinstance(segms[i]["counts"], bytes):
                        segms[i]["counts"] = segms[i]["counts"].decode()
                    data["segmentation"] = segms[i]
                    segm_json_results.append(data)

        return bbox_json_results, segm_json_results

    def write_results2csv(self, results, meta_info=None):
        print("meta_info: ", meta_info)
        segmentation_eval_results = results[0]
        with open(meta_info["summary_file"], "w") as summary:
            csv_writer = csv.writer(summary, delimiter=",")
            csv_writer.writerow(["Meta Info"])
            csv_writer.writerow(["model", meta_info["model"]])
            csv_writer.writerow(["anno_file", meta_info["anno_file"]])
            csv_writer.writerow(["gt_roof_csv_file", meta_info["gt_roof_csv_file"]])
            csv_writer.writerow(["gt_footprint_csv_file", meta_info["gt_footprint_csv_file"]])
            csv_writer.writerow(["vis_dir", meta_info["vis_dir"]])
            csv_writer.writerow([""])
            for mask_type in ["roof", "footprint"]:
                csv_writer.writerow([mask_type])
                csv_writer.writerow([segmentation_eval_results[mask_type]])
                csv_writer.writerow(["F1 Score", segmentation_eval_results[mask_type]["F1_score"]])
                csv_writer.writerow(
                    ["Precision", segmentation_eval_results[mask_type]["Precision"]]
                )
                csv_writer.writerow(["Recall", segmentation_eval_results[mask_type]["Recall"]])
                csv_writer.writerow(["True Positive", segmentation_eval_results[mask_type]["TP"]])
                csv_writer.writerow(["False Positive", segmentation_eval_results[mask_type]["FP"]])
                csv_writer.writerow(["False Negative", segmentation_eval_results[mask_type]["FN"]])
                csv_writer.writerow([""])

            csv_writer.writerow([""])


    def evaluate(self,
                 results,
                 target=None,
                 metric=['bbox','segm'],
                 logger=None,
                 jsonfile_prefix=None,
                 classwise=False,
                 proposal_nums=(100, 300, 1000),
                 iou_thrs=None,
                 metric_items=None,
                 img=None):
        """Evaluation in COCO protocol.

        Args:
            results list[n_img] of tupel[4] of
                merged_bboxes_out: list[b] of array[n,5]
                roof_masks: list[1] of list[n_obj] of rle_dict{size,count,}
                offset_out:list[1] of offset1_array[n_obj=2000,2]
                footprint_masks_out: list[1] of list[n_obj] of rle_dict{size,count,}
            metric (str | list[str]): Metrics to be evaluated. Options are
                'bbox', 'segm', 'keypoints', 'proposal', 'proposal_fast'.
            target 若为None，则使用dataset中的self.coco作为真值。若不为None,则将这一参数输入作为真值，
                一般在1by1eval中使用这个参数传入单个图片的真值
            logger (logging.Logger | str | None): Logger used for printing
                related information during evaluation. Default: None.
            jsonfile_prefix (str | None): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.
            classwise (bool): Whether to evaluating the AP for each class.
            proposal_nums (Sequence[int]): Proposal number used for evaluating
                recalls, such as recall@100, recall@1000.
                Default: (100, 300, 1000).
            iou_thrs (Sequence[float], optional): IoU threshold used for
                evaluating recalls/mAPs. If set to a list, the average of all
                IoUs will also be computed. If not specified, [0.50, 0.55,
                0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95] will be used.
                Default: None.
            metric_items (list[str] | str, optional): Metric items that will
                be returned. If not specified, ``['AR@100', 'AR@300',
                'AR@1000', 'AR_s@1000', 'AR_m@1000', 'AR_l@1000' ]`` will be
                used when ``metric=='proposal'``, ``['mAP', 'mAP_50', 'mAP_75' ,
                'mAP_s', 'mAP_m', 'mAP_l']`` will be used when
                ``metric=='bbox' or metric=='segm'``.

        Returns:
            dict[str, float]: COCO style evaluation metric.
        """
        if target is None:
            assert len(results) == len(self), (
                'The length of results is not equal to the dataset len: {} != {}'.
                format(len(results), len(self)))

        mask_type = "footprint"
        offset_type='offset1'# offset1/offset2/para_offset/mean

        metrics = metric if isinstance(metric, list) else [metric]
        allowed_metrics = [
            'bbox', 'segm', 'keypoints', 'proposal', 'proposal_fast','angle','epe','height'
        ]
        for metric in metrics:
            if metric not in allowed_metrics:
                raise KeyError(f'metric {metric} is not supported')
        if iou_thrs is None:
            iou_thrs = np.linspace(
                .5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True)
        if metric_items is not None:
            if not isinstance(metric_items, list):
                metric_items = [metric_items]
        if 'angle' in metrics:
            gt_angles=np.array([ann[0]['angle']+np.pi for ann in self.coco.imgToAnns.values() if len(ann)>0])
            result_angles=np.array([result['angle'] for result in results])
            error = abs(result_angles - gt_angles[:len(result_angles)])
            error = error % (np.pi * 2)
            error[error > np.pi] = 2 * np.pi - error[error > np.pi]
            if len(metrics)==1:
                return {'angle_error':error.mean()}
        if mask_type == "roof":
            segm_key = "roof_mask"
            results = [(result[0], result[1], result[2]) for result in results]# todo
        elif mask_type == "footprint":
            segm_key="footprint_mask"
            results = [(result[0], result[3], result[2]) for result in results]
        else:
            raise TypeError(f"unsupported mask_type={self.mask_type}")
        # results:(list(n_imgs)[tuple(2/3:bbox,kpt(segm)) | list[1] of numpy.ndarray(n_obj，5)/(n_obj,7,3)/list ])
        if len(results[0][0][0])==0:
            return {}
        result_files, tmp_dir2 = self.format_results(results, jsonfile_prefix)
        target_files=None
        tmp_dir1=None
        if target is not None:
            if len(target['gt_bboxes'])==0:
                return {}
            target_t = []
            det = torch.concatenate([target['gt_bboxes'], torch.ones(target['gt_bboxes'].shape[0], 1)], dim=-1)
            if mask_type == "footprint":
                mask = target['gt_footprint_masks']
            target_t.append(([det.cpu().numpy()], encode_mask_results([mask])))
            target_files, tmp_dir1 = self.format_results(target_t, 'output/temp/json_temp_target')
        else:
            for id in self.coco.anns:
                self.coco.anns[id]['segmentation'] = self.coco.anns[id][segm_key]
                if not isinstance(self.coco.anns[id]['segmentation'][0],list):
                    self.coco.anns[id]['segmentation']=[self.coco.anns[id]['segmentation']]


        eval_results = OrderedDict()
        cocoGt = self.coco

        for metric in metrics:
            msg = f'Evaluating {metric}...'
            if logger is None:
                msg = '\n' + msg
            print_log(msg, logger=logger)

            if metric=='epe' or metric=='height':
                if target is not None:
                    offset_map_target = get_offset_map(mask= target['gt_footprint_masks'], offsets= target['gt_offsets1'])
                    offset_map_pred = get_offset_map(mask=results[0][1][0], offsets=results[0][2][0])
                    epe = np.sqrt(np.sum((offset_map_pred - offset_map_target) ** 2, axis=-1))
                    eval_results['epe']=np.average(epe)
                    height_ae=abs(np.linalg.norm(offset_map_target, axis=-1) - np.linalg.norm(offset_map_pred, axis=-1))
                    eval_results['height_mae']=height_ae.mean()
                elif len(self.coco.imgToAnns)==len(results):
                    img_anns = list(self.coco.imgToAnns.values())
                    epes = []
                    height_aes = []
                    for i in range(len(results)):
                        ann_img = img_anns[i]
                        offset_map_target = get_offset_map(mask=[ann['segmentation'] for ann in ann_img],
                                                           offsets=np.array([ann['offset'] for ann in ann_img]),
                                                           is_roof_mask=self.mask_type == 'roof')
                        result_img = results[i]
                        if result_img[1][0].shape[1] == 7:
                            offset_map_pred = get_offset_map(mask=result_img[2][0], keypoints=result_img[1][0],
                                                             is_roof_mask=self.mask_type == 'roof')
                        elif result_img[1][0].shape[1] == 2:
                            offset_map_pred = get_offset_map(mask=result_img[2][0], offsets=result_img[1][0],
                                                             is_roof_mask=self.mask_type == 'roof')
                        epes.append(np.sqrt(np.sum((offset_map_pred - offset_map_target) ** 2, axis=-1)))
                        height_aes.append(
                            abs(np.linalg.norm(offset_map_target, axis=-1) - np.linalg.norm(offset_map_pred, axis=-1)))
                    eval_results['epe'] = np.average(epes)
                    eval_results['height_ae'] = np.average(height_aes)
                continue
            if target_files is not None:
                cocoGt = self.coco.loadRes(target_files[metric])

            iou_type = 'bbox' if metric == 'proposal' else metric
            if metric not in result_files:
                raise KeyError(f'{metric} is not in results')
            try:
                predictions = mmcv.load(result_files[metric])
                if iou_type == 'segm':
                    # Refer to https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py#L331  # noqa
                    # When evaluating mask AP, if the results contain bbox,
                    # cocoapi will use the box area instead of the mask area
                    # for calculating the instance area. Though the overall AP
                    # is not affected, this leads to different
                    # small/medium/large mask AP results.
                    for x in predictions:
                        if 'bbox' in x:
                            x.pop('bbox')
                    warnings.simplefilter('once')
                    warnings.warn(
                        'The key "bbox" is deleted for more accurate mask AP '
                        'of small/medium/large instances since v2.12.0. This '
                        'does not change the overall mAP calculation.',
                        UserWarning)
                cocoDt = cocoGt.loadRes(predictions)
            except IndexError:
                print_log(
                    'The testing results of the whole dataset is empty.',
                    logger=logger,
                    level=logging.ERROR)
                break

            cocoEval = COCOeval(cocoGt, cocoDt, iou_type)
            cocoEval.params.catIds = self.cat_ids
            cocoEval.params.imgIds = self.img_ids
            cocoEval.params.maxDets=[100]
            if metric != 'keypoints':
                cocoEval.params.maxDets = list(proposal_nums)
            cocoEval.params.iouThrs = iou_thrs
            # mapping of cocoEval.stats
            coco_metric_names = {
                'mAP': 0,
                'mAP_50': 1,
                'mAP_75': 2,
                'mAP_m': 3,
                'mAP_l': 4,
                'AR': 5,
                'AR_50': 6,
                'AR_75': 7,
                'AR_m': 8,
                'AR_l': 9
            }
            if metric_items is not None:
                for metric_item in metric_items:
                    if metric_item not in coco_metric_names:
                        raise KeyError(
                            f'metric item {metric_item} is not supported')

            if metric == 'proposal':
                cocoEval.params.useCats = 0
                cocoEval.evaluate()
                cocoEval.accumulate()

                # Save coco summarize print information to logger
                redirect_string = io.StringIO()
                with contextlib.redirect_stdout(redirect_string):
                    cocoEval.summarize()
                print_log('\n' + redirect_string.getvalue(), logger=logger)

                if metric_items is None:
                    metric_items = [
                        'AR@100', 'AR@300', 'AR@1000', 'AR_s@1000',
                        'AR_m@1000', 'AR_l@1000'
                    ]

                for item in metric_items:
                    val = float(
                        f'{cocoEval.stats[coco_metric_names[item]]:.3f}')
                    eval_results[item] = val
            else:
                cocoEval.evaluate()
                cocoEval.accumulate()

                # Save coco summarize print information to logger
                redirect_string = io.StringIO()
                with contextlib.redirect_stdout(redirect_string):
                    # cocoEval.summarize()
                    # 查看cocoEval.stats就会调用cocoEval.summarize()。后续获取AR_50是通过读取
                    # cocoEval.state[6]来完成的，但是只有通过自己写的这个_summarizeKps获取的state才是state[6]存储AR_50，
                    # 自带的cocoEval.summarize()函数是AR_average,是多个iou门限得到AR的平均。
                    # 因此，要正确获取AR_50，就要避免查看cocoEval.stats导致的调用cocoEval.summarize()，在_summarizeKps之后debug查看都不行
                    cocoEval.stats = _summarizeKps(cocoEval, cocoEval.params.maxDets[0])
                print_log('\n' + redirect_string.getvalue(), logger=logger)

                if classwise:  # Compute per-category AP
                    # Compute per-category AP
                    # from https://github.com/facebookresearch/detectron2/
                    precisions = cocoEval.eval['precision']
                    # precision: (iou, recall, cls, area range, max dets)
                    assert len(self.cat_ids) == precisions.shape[2]

                    results_per_category = []
                    for idx, catId in enumerate(self.cat_ids):
                        # area range index 0: all area ranges
                        # max dets index -1: typically 100 per image
                        nm = self.coco.loadCats(catId)[0]
                        precision = precisions[:, :, idx, 0, -1]
                        precision = precision[precision > -1]
                        if precision.size:
                            ap = np.mean(precision)
                        else:
                            ap = float('nan')
                        results_per_category.append(
                            (f'{nm["name"]}', f'{float(ap):0.3f}'))

                    num_columns = min(6, len(results_per_category) * 2)
                    results_flatten = list(
                        itertools.chain(*results_per_category))
                    headers = ['category', 'AP'] * (num_columns // 2)
                    results_2d = itertools.zip_longest(*[
                        results_flatten[i::num_columns]
                        for i in range(num_columns)
                    ])
                    table_data = [headers]
                    table_data += [result for result in results_2d]
                    table = AsciiTable(table_data)
                    print_log('\n' + table.table, logger=logger)

                if metric_items is None:
                    metric_items = [
                        'mAP', 'mAP_50', 'mAP_75', 'mAP_m', 'mAP_l','AR_50'
                    ]

                for metric_item in metric_items:
                    key = f'{metric}_{metric_item}'
                    val = float(
                        f'{cocoEval.stats[coco_metric_names[metric_item]]:.3f}'
                    )
                    eval_results[key] = val
                ap = cocoEval.stats[:5]
                eval_results[f'{metric}_mAP_copypaste'] = (
                    f'{ap[0]:.3f} {ap[1]:.3f} {ap[2]:.3f} {ap[3]:.3f} '
                    f'{ap[4]:.3f}')
                p=cocoEval.stats[coco_metric_names['mAP_50']]
                r=cocoEval.stats[coco_metric_names['AR_50']]
                eval_results[f'{metric}_f1_score']=2*p*r/(p+r)
        if tmp_dir1 is not None:
            tmp_dir1.cleanup()
        if tmp_dir2 is not None:
            tmp_dir2.cleanup()
        return eval_results


def _summarize(cocoEval, ap=1, iouThr=None, areaRng='all', maxDets=20):
    p = cocoEval.params
    iStr = '{:<18} {} @[ IoU={:<9} | area={:>6s} | maxDets={:>3d} ] = {:0.3f}'  # noqa: E501
    titleStr = 'Average Precision' if ap == 1 else 'Average Recall'
    typeStr = '(AP)' if ap == 1 else '(AR)'
    iouStr = '{:0.2f}:{:0.2f}'.format(p.iouThrs[0], p.iouThrs[-1]) \
        if iouThr is None else '{:0.2f}'.format(iouThr)

    aind = [
        i for i, aRng in enumerate(p.areaRngLbl) if aRng == areaRng
    ]
    mind = [i for i, mDet in enumerate(p.maxDets) if mDet == maxDets]
    if ap == 1:
        # dimension of precision: [TxRxKxAxM]
        s = cocoEval.eval['precision']
        # IoU
        if iouThr is not None:
            t = np.where(iouThr == p.iouThrs)[0]
            s = s[t]
        s = s[:, :, :, aind, mind]
    else:
        # dimension of recall: [TxKxAxM]
        s = cocoEval.eval['recall']
        if iouThr is not None:
            t = np.where(iouThr == p.iouThrs)[0]
            s = s[t]
        s = s[:, :, aind, mind]
    if len(s[s > -1]) == 0:
        mean_s = -1
    else:
        mean_s = np.mean(s[s > -1])
    # print(
    #     iStr.format(titleStr, typeStr, iouStr, areaRng, maxDets,
    #                 mean_s))
    return mean_s


def _summarizeKps(cocoEval,maxDets=20):
    stats = np.zeros((10, ))
    stats[0] = _summarize(cocoEval,1, maxDets=maxDets)
    stats[1] = _summarize(cocoEval,1, maxDets=maxDets, iouThr=.5)
    stats[2] = _summarize(cocoEval,1, maxDets=maxDets, iouThr=.75)
    stats[3] = _summarize(cocoEval,1, maxDets=maxDets, areaRng='medium')
    stats[4] = _summarize(cocoEval,1, maxDets=maxDets, areaRng='large')
    stats[5] = _summarize(cocoEval,0, maxDets=maxDets)
    stats[6] = _summarize(cocoEval,0, maxDets=maxDets, iouThr=.5)
    stats[7] = _summarize(cocoEval,0, maxDets=maxDets, iouThr=.75)
    stats[8] = _summarize(cocoEval,0, maxDets=maxDets, areaRng='medium')
    stats[9] = _summarize(cocoEval,0, maxDets=maxDets, areaRng='large')
    return stats