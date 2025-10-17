import csv
import datetime
import math
import os.path as osp
import tempfile
import time

import numpy as np
import io
import itertools
import contextlib
import torch
import logging
from mmcv.utils import print_log
import mmcv
from terminaltables import AsciiTable
import pycocotools.mask as maskUtils
import warnings
from collections import OrderedDict

from .api_wrappers import COCO
from mmdet.core import encode_mask_results, BitmapMasks
from mmdet.datasets.api_wrappers import COCOeval

from .builder import DATASETS
from .coco import CocoDataset


@DATASETS.register_module()
class BuildingDual(CocoDataset):
    CLASSES = ("building",)

    def __init__(
        self,
        ann_file,
        pipeline,
        classes=None,
        data_root=None,
        # img1_prefix="",
        # img2_prefix="",
        img_prefix='',
        seg_prefix=None,
        edge_prefix=None,
        side_face_prefix=None,
        offset_field_prefix=None,
        proposal_file=None,
        test_mode=False,
        filter_empty_gt=True,
        gt_footprint_csv_file=None,
        bbox_type="roof",
        mask_type="footprint",
        offset_coordinate="rectangle",
        resolution=0.6,
        ignore_buildings=True,
    ):
        super().__init__(
            ann_file=ann_file,
            pipeline=pipeline,
            classes=classes,
            data_root=data_root,
            img_prefix=None,
            seg_prefix=seg_prefix,
            proposal_file=proposal_file,
            test_mode=test_mode,
            filter_empty_gt=filter_empty_gt,
        )
        # self.img1_prefix = img1_prefix
        # self.img2_prefix = img2_prefix
        self.img_prefix = img_prefix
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

    def load_annotations(self, ann_file):
        """Load annotation from COCO style annotation file.

        Args:
            ann_file (str): Path of annotation file.

        Returns:
            list[dict]: Annotation info from COCO api.
        """

        self.coco = COCO(ann_file)
        # The order of returned `cat_ids` will not
        # change with the order of the CLASSES
        self.cat_ids = self.coco.get_cat_ids(cat_names=self.CLASSES)

        self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
        self.img_ids = self.coco.get_img_ids()
        data_infos = []
        total_ann_ids = []
        for i in self.img_ids:
            info = self.coco.load_imgs([i])[0]
            # if not [info["file1_name"],info['file2_name']] in [['beijing_t1_L81_00831_784271[1024, 0].png','beijing_t2_L81_00831_784271[1024, 0].png'],
            #                                 ['haerbin_arg__L18_93536_223312__1024_1024.png','haerbin_google__L18_93536_223312__1024_1024.png'],
            #                                 ['shanghai_arg__L18_107128_219480__1024_1024.png','shanghai_ms__L18_107128_219480__1024_1024.png'],
            #                                 ['beijing_t1_L81_00831_784207[0, 1024].png','beijing_t2_L81_00831_784207[0, 1024].png'],
            #                                 ['shanghai_arg__L18_107176_219464__0_1024.png','shanghai_google__L18_107176_219464__0_1024.png'],
            #                                 ['shanghai_arg__L18_107048_219520__0_0.png','shanghai_ms__L18_107048_219520__0_0.png'],
            #                                 ['shanghai_arg__L18_107048_219520__1024_1024.png','shanghai_ms__L18_107048_219520__1024_1024.png'],
            #                                 ['shanghai_arg__L18_107096_219584__0_0.png','shanghai_ms__L18_107096_219584__0_0.png']]:
            #     continue
            data_infos.append(info)
            ann_ids = self.coco.get_ann_ids(img_ids=[i])
            total_ann_ids.extend(ann_ids)
        assert len(set(total_ann_ids)) == len(
            total_ann_ids
        ), f"Annotation ids in '{ann_file}' are not unique!"
        return data_infos

    def prepare_test_img(self, idx):
        """Get training data and annotations after pipeline.

        Args:
            idx (int): Index of data.

        Returns:
            dict: Training data and annotation after pipeline with new keys \
                introduced by pipeline.
        """

        img_info = self.data_infos[idx]
        ann_info = self.get_ann_info(idx)
        results = dict(img_info=img_info, ann_info=ann_info)
        if self.proposals is not None:
            results['proposals'] = self.proposals[idx]
        self.pre_pipeline(results)
        return self.pipeline(results)

    def pre_pipeline(self, results):
        super(BuildingDual, self).pre_pipeline(results)
        # results["img1_prefix"] = self.img1_prefix
        # results["img2_prefix"] = self.img2_prefix
        results["img_prefix"] = self.img_prefix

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
        gt_roof1_masks = []
        gt_roof2_masks = []
        gt_footprint_masks = []
        gt_offsets1 = []
        gt_offsets2 = []
        para_offsets=[]
        gt_heights = []
        gt_angles = []
        gt_mean_angle = 0.0
        gt_roof_bboxes = []
        gt_footprint_bboxes = []
        gt_only_footprint_flag = 0

        for ann in ann_info:
            if ann.get("ignore", False):
                continue
            x1, y1, w, h = ann["bbox"]

            inter_w = max(0, min(x1 + w, img_info["width"]) - max(x1, 0))
            inter_h = max(0, min(y1 + h, img_info["height"]) - max(y1, 0))
            if inter_w * inter_h == 0:
                continue

            # if ann["area"] <= 0 or w < 1 or h < 1:
            #     continue
            if ann["category_id"] not in self.cat_ids:
                continue
            bbox = [x1, y1, x1 + w, y1 + h]

            if ann.get("iscrowd", False) and self.ignore_buildings:
                gt_bboxes_ignore.append(bbox)
            else:
                gt_bboxes.append(bbox)
                gt_labels.append(self.cat2label[ann["category_id"]])
                gt_roof1_masks.append(ann["roof1_mask"])
                gt_roof2_masks.append(ann["roof2_mask"])
                gt_footprint_masks.append(ann["footprint_mask"])

                if "roof_bbox" in ann:
                    x1, y1, w, h = ann["roof_bbox"]
                    gt_roof_bboxes.append([x1, y1, x1 + w, y1 + h])

                if "footprint_bbox" in ann:
                    x1, y1, w, h = ann["footprint_bbox"]
                    gt_footprint_bboxes.append([x1, y1, x1 + w, y1 + h])


                # rectangle coordinate -> offset = (x, y)
                # polar coordinate -> offset = (length, theta)
                if "offset1" in ann:
                    if self.offset_coordinate == "rectangle":
                        gt_offsets1.append(ann["offset1"])
                        gt_offsets2.append(ann["offset2"])
                        para_offsets.append(ann["para_offset"])
                    elif self.offset_coordinate == "polar":
                        raise (RuntimeError(f"unsupported coordinate={self.offset_coordinate}"))
                        # offset_x, offset_y = ann["offset"]
                        # length = math.sqrt(offset_x**2 + offset_y**2)
                        # angle = math.atan2(offset_y, offset_x)
                        # gt_offsets.append([length, angle])
                    else:
                        raise (RuntimeError(f"unsupported coordinate={self.offset_coordinate}"))
                else:
                    gt_offsets1.append([0, 0])
                    gt_offsets2.append([0, 0])
                    para_offsets.append([0, 0])
                    para_offsets = np.zeros((0, 2), dtype=np.float32)
            gt_heights = np.zeros((0, 1), dtype=np.float32)
            gt_mean_angle = 0.0001
            gt_only_footprint_flag = 0

        if gt_bboxes_ignore:
            gt_bboxes_ignore = np.array(gt_bboxes_ignore, dtype=np.float32)
        else:
            gt_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)

        # seg_map = img_info["filename"].replace("jpg", "png")
        # edge_map = img_info["filename"].replace("jpg", "png")
        # side_face_map = img_info["filename"].replace("jpg", "png")
        # offset_field = img_info["filename"].replace("png", "npy")

        ann = dict(
            bboxes=gt_bboxes,
            labels=gt_labels,
            bboxes_ignore=gt_bboxes_ignore,
            roof1_masks=gt_roof1_masks,
            roof2_masks=gt_roof2_masks,
            footprint_masks=gt_footprint_masks,
            # seg_map=seg_map,
            offsets1=gt_offsets1,
            offsets2=gt_offsets2,
            para_offsets=para_offsets,
            building_heights=gt_heights,
            angle=gt_mean_angle,
            # edge_map=edge_map,
            # side_face_map=side_face_map,
            roof_bboxes=gt_roof_bboxes,
            footprint_bboxes=gt_footprint_bboxes,
            # offset_field=offset_field,
            only_footprint_flag=gt_only_footprint_flag,
        )

        return ann

    def _segm2json(self, results):
        bbox_json_results = []
        segm_json_results = []
        for idx in range(len(results)):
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
    def format_results(self, results, jsonfile_prefix=None, **kwargs):
        """Format the results to json (standard format for COCO evaluation).

        Args:
            results (list(n_imgs)[tuple(types_values) | [numpy.ndarray] ]): Testing results of the
                dataset.
            jsonfile_prefix (str | None): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.

        Returns:
            tuple: (result_files, tmp_dir), result_files is a dict containing \
                the json filepaths, tmp_dir is the temporal directory created \
                for saving json files when jsonfile_prefix is not specified.
        """
        assert isinstance(results, list), 'results must be a list'

        if jsonfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            jsonfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            tmp_dir = None
        result_files = self.results2json(results, jsonfile_prefix)
        return result_files, tmp_dir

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
            results list[n_img] of tupel[7] of
                merged_bboxes_out: list[b] of array[n,5]
                roof1_masks_out: list[1] of list[n_obj] of rle_dict{size,count,}
                roof2_masks_out: list[1]of list[n_obj] of rle_dict{size,count,}
                offset1s_out:list[1] of offset1_array[n_obj=2000,2]
                offset2s_out:list[1] of offset2_array[n_obj=2000,2]
                para_offsets_out:list[1] of para_offset_array[n_obj=2000,2]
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
        offset_type='merge'# offset1/offset2/para_offset/merge
        # if results[0][5][0] is None:
        #     print('no para offset output, use offse1 to calculate height')
        #     offset_type='offset1'

        metrics = metric if isinstance(metric, list) else [metric]
        allowed_metrics = [
            'bbox', 'segm'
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
            pass# todo
        elif mask_type == "footprint":
            segm_key="footprint_mask"
            assert len(results[0]) >=7  # see results order in func doc
            if offset_type=='merge':
                results = [(result[0], result[6], result[3],result[4],result[5]) for result in results]
            if offset_type=='offset1':
                results = [(result[0], result[6], result[3]) for result in results]
            elif offset_type == 'offset2':
                results = [(result[0], result[6], result[4]) for result in results]
        else:
            raise TypeError(f"unsupported mask_type={self.mask_type}")
        # results:(list(n_imgs)[tuple(2/3:bbox,kpt(segm)) | list[1] of numpy.ndarray(n_obj，5)/(n_obj,7,3)/list ])
        if len(results[0][0][0])==0:
            return {}
        result_files, tmp_dir2 = self.format_results(results, jsonfile_prefix)
        tmp_dir1=None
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
                'AP_50': 0,
                'AP_75': 1,
                'AR_50': 2,
                'AR_75': 3,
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
                _accumulate(cocoEval)

                # Save coco summarize print information to logger
                redirect_string = io.StringIO()
                with contextlib.redirect_stdout(redirect_string):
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
                        # 'mAP', 'mAP_50', 'mAP_75', 'mAP_m', 'mAP_l','AR_50'
                        'AP_50', 'AP_75', 'AR_50','AR_75'
                    ]

                for metric_item in metric_items:
                    key = f'{metric}_{metric_item}'
                    val = float(
                        f'{cocoEval.stats[coco_metric_names[metric_item]]:.3f}'
                    )
                    eval_results[key] = val
                ap = cocoEval.stats[:5]
                eval_results[f'{metric}_mAP_copypaste'] = (
                    f'{ap[0]:.3f} {ap[1]:.3f} {ap[2]:.3f} {ap[3]:.3f} ')
                p=cocoEval.stats[coco_metric_names['AP_50']]
                r=cocoEval.stats[coco_metric_names['AR_50']]
                eval_results[f'{metric}_f1_score']=2*p*r/(p+r)
        if tmp_dir1 is not None:
            tmp_dir1.cleanup()
        if tmp_dir2 is not None:
            tmp_dir2.cleanup()
        return eval_results


def get_offset_map(mask,offsets=None,is_roof_mask=False):
    """
    若offset不为None，则使用offsets，否则使用keypoints计算得到offsets
    Args:
        mask: list[n_obj] of rle or BitmapMasks[n_obj,w,h]
        offsets: array[n_obj,2] or list[3] of array[n_obj,2]
    Returns:
        offset_flow_map:list [1 or 3] of array[1024,1024,2]
    """
    if isinstance(mask,list) and isinstance(mask[0],dict):
        mask_array = maskUtils.decode(mask).transpose(2, 0, 1)
    elif isinstance(mask,BitmapMasks):
        mask_array=mask.masks
    shape=mask_array.shape[1:]
    if not isinstance(offsets,list):
        offsets=[offsets]
    else:
        assert len(offsets[0])==len(offsets[1])==len(offsets[2])
    dim_offset=1 if len(offsets[0].shape)==1 else offsets[0].shape[-1]
    offset_flow_map = np.zeros((len(offsets), *shape, dim_offset))
    for i,offset1 in enumerate(offsets[0]):
        mask=mask_array[i]
        if is_roof_mask:
            int_offset = np.round(-offset1).astype(int)# offset方向为footprint向roof，此处将roof平移到footprint要用反方向
            # int_offset = np.zeros_like(offset).astype(int)
            mask_t1 = np.zeros(shape)
            if int_offset[0] > 0:  # x dir
                mask_t1[:, int_offset[0]:] = mask[:, :-int_offset[0]]
            elif int_offset[0] < 0:
                mask_t1[:, :int_offset[0]] = mask[:, -int_offset[0]:]
            else:
                mask_t1 = mask
            mask_t2 = np.zeros(shape)
            if int_offset[1] > 0:  # y dir
                mask_t2[int_offset[1]:] = mask_t1[:-int_offset[1]]
            elif int_offset[1] < 0:
                mask_t2[:int_offset[1]] = mask_t1[-int_offset[1]:]
            else:
                mask_t2 = mask_t1
            for j,offset_type in enumerate(offsets):
                offset_flow_map[j,mask_t2.astype(bool)] = offset_type[i]
        else:
            for j,offset_type in enumerate(offsets):
                offset_flow_map[j,mask.astype(bool)] = offset_type[i]
    return offset_flow_map


def _accumulate(cocoEval, p=None):
    '''
    Accumulate per image evaluation results and store the result in
    self.eval

    :param p: input params for evaluation
    :return: None
    '''
    print('Accumulating evaluation results...')
    tic = time.time()
    if not cocoEval.evalImgs:
        print('Please run evaluate() first')
    # allows input customized parameters
    if p is None:
        p = cocoEval.params
    p.catIds = p.catIds if p.useCats == 1 else [-1]
    T = len(p.iouThrs)
    R = len(p.recThrs)
    K = len(p.catIds) if p.useCats else 1
    A = len(p.areaRng)
    M = len(p.maxDets)
    precision = -np.ones(
        (T, K, A, M))
    # -1 for the precision of absent categories
    recall = -np.ones((T, K, A, M))
    scores = -np.ones((T, K, A, M))

    # create dictionary for future indexing
    _pe = cocoEval._paramsEval
    catIds = _pe.catIds if _pe.useCats else [-1]
    setK = set(catIds)
    setA = set(map(tuple, _pe.areaRng))
    setM = set(_pe.maxDets)
    setI = set(_pe.imgIds)
    # get inds to evaluate
    k_list = [n for n, k in enumerate(p.catIds) if k in setK]
    m_list = [m for n, m in enumerate(p.maxDets) if m in setM]
    a_list = [
        n for n, a in enumerate(map(lambda x: tuple(x), p.areaRng))
        if a in setA
    ]
    i_list = [n for n, i in enumerate(p.imgIds) if i in setI]
    I0 = len(_pe.imgIds)
    A0 = len(_pe.areaRng)
    # retrieve E at each category, area range, and max number of detections
    for k, k0 in enumerate(k_list):
        Nk = k0 * A0 * I0
        for a, a0 in enumerate(a_list):
            Na = a0 * I0
            for m, maxDet in enumerate(m_list):
                E = [cocoEval.evalImgs[Nk + Na + i] for i in i_list]
                E = [e for e in E if e is not None]
                if len(E) == 0:
                    continue
                dtScores = np.concatenate(
                    [e['dtScores'][0:maxDet] for e in E])

                # different sorting method generates slightly different
                # results. mergesort is used to be consistent as Matlab
                # implementation.
                inds = np.argsort(-dtScores, kind='mergesort')
                dtScoresSorted = dtScores[inds]

                dtm = np.concatenate(
                    [e['dtMatches'][:, 0:maxDet] for e in E], axis=1)[:,
                                                                      inds]
                dtIg = np.concatenate(
                    [e['dtIgnore'][:, 0:maxDet] for e in E], axis=1)[:,
                                                                     inds]
                gtIg = np.concatenate([e['gtIgnore'] for e in E])
                npig = np.count_nonzero(gtIg == 0)
                if npig == 0:
                    continue
                tps = np.logical_and(dtm, np.logical_not(dtIg))
                fps = np.logical_and(np.logical_not(dtm),
                                     np.logical_not(dtIg))

                tp_sum = np.cumsum(tps, axis=1).astype(dtype=float)
                fp_sum = np.cumsum(fps, axis=1).astype(dtype=float)
                for t, (tp, fp) in enumerate(zip(tp_sum, fp_sum)):
                    tp = np.array(tp)
                    fp = np.array(fp)
                    nd = len(tp)
                    rc = tp / npig
                    pr = tp / (fp + tp + np.spacing(1))
                    q = np.zeros((R, ))
                    ss = np.zeros((R, ))

                    if nd:
                        recall[t, k, a, m] = rc[-1]
                        precision[t, k, a, m] = pr[-1]
                        scores[t, k, a, m] = dtScoresSorted[-1]
                    else:
                        recall[t, k, a, m] = 0
                        precision[t, k, a, m] = 0
                        scores[t, k, a, m] = 0
                    # #
                    # # numpy is slow without cython optimization for
                    # # accessing elements use python array gets significant
                    # # speed improvement
                    # pr = pr.tolist()
                    # q = q.tolist()
                    #
                    # for i in range(nd - 1, 0, -1):
                    #     if pr[i] > pr[i - 1]:
                    #         pr[i - 1] = pr[i]
                    #
                    # inds = np.searchsorted(rc, p.recThrs, side='left')
                    # try:
                    #     for ri, pi in enumerate(inds):
                    #         q[ri] = pr[pi]
                    #         ss[ri] = dtScoresSorted[pi]
                    # except:  # noqa: E722
                    #     pass
                    # precision[t, :, k, a, m] = np.array(q)
                    # scores[t, :, k, a, m] = np.array(ss)
    cocoEval.eval = {
        'params': p,
        'counts': [T, R, K, A, M],
        'date': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'precision': precision,
        'recall': recall,
        'scores': scores,
    }
    toc = time.time()
    print('DONE (t={:0.2f}s).'.format(toc - tic))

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
        # 其中：T是按照不同的iouThr来划分；R是不同的recall值（从0-1.0划分为101 recall)对应的precision 可以以0.0：0.01：1.0为横轴
        # eval['precision']的值为纵轴，绘制roc曲线，；K=1，猜测是类别；A是不同的尺寸划分，'all'是全部尺寸都参与；
        # M是使用maxDets,按照cocoEval.params.maxDets中规定的maxDets数量计算，默认是100，300，1000
        s = cocoEval.eval['precision']
        # IoU
        if iouThr is not None:
            t = np.where(iouThr == p.iouThrs)[0]
            s = s[t]
        s = s[:, :, aind, mind]
    else:
        # dimension of recall: [TxKxAxM]
        # recall没有R这个维度，就是全部输入目标都参与计算的最大recall（recall=tp/num_T）
        # recall并非对应与cocoEval.eval['precision']中的一个值，但是cocoEval.eval['precision']中的非0最小值满足：
        # 其recall大于recall向下保留到小数点后两位，并且参与这个precision计算的目标去掉一个，会导致recall降低到“recall向下保留到小数点后两位”以下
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


def _summarizeKps(cocoEval,maxDets=100):
    # stats = np.zeros((10, ))
    # stats[0] = _summarize(cocoEval,1, maxDets=maxDets)
    # stats[1] = _summarize(cocoEval,1, maxDets=maxDets, iouThr=.5)
    # stats[2] = _summarize(cocoEval,1, maxDets=maxDets, iouThr=.75)
    # stats[3] = _summarize(cocoEval,1, maxDets=maxDets, areaRng='medium')
    # stats[4] = _summarize(cocoEval,1, maxDets=maxDets, areaRng='large')
    # stats[5] = _summarize(cocoEval,0, maxDets=maxDets)
    # stats[6] = _summarize(cocoEval,0, maxDets=maxDets, iouThr=.5)
    # stats[7] = _summarize(cocoEval,0, maxDets=maxDets, iouThr=.75)
    # stats[8] = _summarize(cocoEval,0, maxDets=maxDets, areaRng='medium')
    # stats[9] = _summarize(cocoEval,0, maxDets=maxDets, areaRng='large')
    stats = np.zeros((4, ))
    stats[0] = _summarize(cocoEval, 1, maxDets=maxDets, iouThr=.5)
    stats[1] = _summarize(cocoEval, 1, maxDets=maxDets, iouThr=.75)
    stats[2] = _summarize(cocoEval, 0, maxDets=maxDets, iouThr=.5)
    stats[3] = _summarize(cocoEval, 0, maxDets=maxDets, iouThr=.75)
    return stats