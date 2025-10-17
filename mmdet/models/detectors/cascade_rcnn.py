# Copyright (c) OpenMMLab. All rights reserved.
import warnings

import mmcv
import numpy as np
import skimage
import torch
import matplotlib.pyplot as plt

from ..builder import DETECTORS
from .two_stage import TwoStageDetector
import torch.nn as nn
from ..builder import DETECTORS, build_backbone, build_head, build_neck
from ..utils import offset_roof_to_footprint


@DETECTORS.register_module()
class CascadeRCNN(TwoStageDetector):
    r"""Implementation of `Cascade R-CNN: Delving into High Quality Object
    Detection <https://arxiv.org/abs/1906.09756>`_"""

    def __init__(self,
                 backbone,
                 neck=None,
                 rpn_head=None,
                 roi_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(TwoStageDetector, self).__init__(init_cfg)
        if pretrained:
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            backbone.pretrained = pretrained
        self.backbone = build_backbone(backbone)

        if neck is not None:
            self.neck = build_neck(neck)

        if rpn_head is not None:
            rpn_train_cfg = train_cfg.rpn if train_cfg is not None else None
            rpn_head_ = rpn_head.copy()
            rpn_head_.update(train_cfg=rpn_train_cfg, test_cfg=test_cfg.rpn)
            self.rpn_head = build_head(rpn_head_)

        if roi_head is not None:
            # update train and test cfg here for now
            # TODO: refactor assigner & sampler
            rcnn_train_cfg = train_cfg.rcnn if train_cfg is not None else None
            roi_head.update(train_cfg=rcnn_train_cfg)
            roi_head.update(test_cfg=test_cfg.rcnn)
            # roi_head.pretrained = pretrained
            self.roi_head = build_head(roi_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    def simple_test(self, img, img_metas, proposals=None, rescale=False):
        """Test without augmentation.

        Returns:
            tuple[4]:(bbox(list[1] of array[n,5],
                    roof(list[1] of list[1] of list[n_obj] of array[w,h])
                    offset(list[1] of array(n,2),
                    footprint(list[1] of list[1] of list[n_obj] of array[w,h])
        """

        assert self.with_bbox, "Bbox head must be implemented."
        x = self.extract_feat(img)
        if proposals is None:
            proposal_list = self.rpn_head.simple_test_rpn(x, img_metas)
        else:
            proposal_list = proposals
        original_results = self.roi_head.simple_test(x, proposal_list, img_metas, rescale=rescale)
        results = [original_results['bbox'],[original_results['segm']],[original_results['offset'][0]],]
        # results = [original_results['bbox'],[original_results['offset'][0]],original_results['segm']]
        footprint_masks = offset_roof_to_footprint( [original_results['offset'][0]], [original_results['segm']],True)
        results.append(footprint_masks)
        return tuple(results)

    def show_result(
            self,
            img,
            result,
            score_thr=0.8,
            bbox_color="green",
            text_color="green",
            thickness=1,
            font_scale=0.5,
            win_name="",
            show=False,
            wait_time=0,
            out_file=None,
            annotation=None,
            mask_type='roof',
            **kwargs
    ):
        """

        Args:
            img:
            result:tuple[4]:(bbox(list[1] of list[1] of array[n,5],
                    offset(list[1] of array(n,2),
                    roof(list[1] of ist[n_obj] of array[w,h])
                    footprint(list[1] of list[n_obj] of array[w,h])
            score_thr:
            bbox_color:
            text_color:
            thickness:
            font_scale:
            win_name:
            show:
            wait_time:
            out_file:
            annotation:
            mask_type:
            **kwargs:
        """
        num_obj = 100
        img = mmcv.imread(img)
        img = img.copy()
        img = mmcv.bgr2rgb(img)
        offset_angle = None
        if len(result) == 4:# merge2v实验阶段使用的情况
            bbox_result,  segm_result, offsets,footprint_mask = result
            segm_result = segm_result[0]  # merge2v实验中，segm外有两层list
            footprint_mask = footprint_mask[0]  # merge2v实验中，segm外有两层list
            # mask_type='roof'
        elif len(result) == 3:# merge2v实验阶段使用的情况
            bbox_result, segm_result,offsets = result
            footprint_mask=[[]]
            segm_result=segm_result[0]# merge2v实验中，segm外有两层list
        elif len(result) == 8:  # origin of mls-brn
            bbox_result, \
            offsets, \
            segm_result, \
            height_results, \
            encoded_footprint_mask_results, \
            encoded_footprint_mask_fro_results, \
            offset_angle, \
            nadir_angle = result
            footprint_mask = encoded_footprint_mask_results
            offset_angle = offset_angle[0]
            # mask_type = 'footprint'
        if bbox_result is not None:
            if len(bbox_result[0]) == 0:
                inds = []
            else:
                bbox_result = np.vstack(bbox_result[0])
                if bbox_result.shape[1] == 5:
                    scores = bbox_result[:, -1]
                    bbox_result = bbox_result[:, 0:-1]
                else:
                    scores = np.ones(len(bbox_result))
                w, h = bbox_result[:, 2] - bbox_result[:, 0], bbox_result[:, 3] - bbox_result[:, 1]
                area = w * h
                # valid_inds = np.argsort(area, axis=0)[::-1].squeeze()
                inds = np.where(np.bitwise_and(scores > score_thr, np.sqrt(area) > 20))[0]

        # if segm_result is not None:  # non empty
        #     segm_result = mmcv.concat_list(segm_result)
        segm_result = segm_result[0]
        footprint_mask = footprint_mask[0]
        img_temp = img.copy()
        # for i in inds[:num_obj]:
        # # for i in inds[6:7]:
        #         if mask_type == 'roof':# red mask
        #             if segm_result is not None:
        #                 mask = segm_result[i] > 0.5
        #                 img_temp[:, :, 0][mask] = (img[:, :, 0][mask] * 0.5 + 255 * np.ones((img.shape[:2]))[mask] * 0.5).astype(
        #                     np.uint8)
        #         elif mask_type=='footprint':# blue mask
        #             # mask = segm_result[i] > 0.5
        #             # img_temp[:, :, 0][mask] = (
        #             #             img[:, :, 0][mask] * 0.5 + 255 * np.ones((img.shape[:2]))[mask] * 0.5).astype(
        #             #     np.uint8)
        #             mask = footprint_mask[i] > 0.5
        #             img_temp[:, :, 1][mask] = (
        #                         img[:, :, 1][mask] * 0.5 + 255 * np.ones((img.shape[:2]))[mask] * 0.5).astype(np.uint8)
        #             img_temp[:, :, 2][mask] = (
        #                         img[:, :, 2][mask] * 0.5 + 255 * np.ones((img.shape[:2]))[mask] * 0.5).astype(np.uint8)
        fig = plt.figure(figsize=(10, 8), dpi=150, frameon=False)
        canvas = fig.canvas
        plt.imshow(img_temp)

        if offset_angle is not None:
            if isinstance(offset_angle, torch.Tensor):
                offset_angle = offset_angle.cpu().numpy()
            # angle_result = -90 / 180 * math.pi
            img_shape = img.shape[:2]
            arrow_interval = 100
            arrow_len = 7
            # ref:https://juejin.cn/post/7034117434659471397
            x, y = np.meshgrid(np.arange(0, img_shape[0], arrow_interval), np.arange(0, img_shape[1], arrow_interval))
            u, v = (arrow_len * offset_angle[1],
                    -arrow_len * offset_angle[0])  # 由于绘制图像时还是图像上方y大，而quiver场显示是y的下方大，因此要对y方向的offset反向
            plt.quiver(x, y, u, v, color="pink", pivot="tail", units="inches")
            plt.scatter(x, y, color="b", s=0.05)
        ax = plt.gca()
        for i in inds[:num_obj]:
            if bbox_result is not None:
                bbox = bbox_result[i]
                ax.add_patch(
                    plt.Rectangle((bbox[0], bbox[1]), bbox[2] - bbox[0], bbox[3] - bbox[1], color="blue",
                                  fill=False,
                                  linewidth=1))
            if offsets is not None:
                offset = offsets[0][i]
                if mask_type == 'footprint':
                    contours = skimage.measure.find_contours(footprint_mask[i], 0.5)
                    if len(contours) > 0:
                        contours = contours[0][:, ::-1]
                        plt.plot(contours[:, 0], contours[:, 1], 'red')
                elif mask_type == 'roof':
                    contours = skimage.measure.find_contours(segm_result[i], 0.5)
                    if len(contours) > 0:
                        contours = contours[0][:, ::-1]
                        plt.plot(contours[:, 0], contours[:, 1], 'blue')
                if len(contours) > 0:
                    dot_offset = np.dot(contours, offset)
                    facade_point_id = np.argmin(dot_offset)
                    facade_point = contours[facade_point_id]
                else:
                    facade_point = [bbox[0], bbox[1]]
                #     offset_point = np.clip(offset_point, 0, 1024)
                if mask_type == 'footprint':
                    ax.arrow(facade_point[0], facade_point[1], offset[0], offset[1], width=3, color='red',
                             length_includes_head=True)
                elif mask_type == 'roof':
                    ax.arrow(facade_point[0] - offset[0], facade_point[1] - offset[1], offset[0], offset[1], width=3,
                             color='red', length_includes_head=True)
        if annotation is not None:
            annotation_ = annotation.replace(',', '\n')
            plt.text(0, 0.8, annotation_, transform=ax.transAxes, fontsize=15)
        if show:
            plt.show()
        elif out_file is not None:
            stream, _ = canvas.print_to_buffer()
            buffer = np.frombuffer(stream, dtype='uint8')
            img_rgba = buffer.reshape(1200, 1500, 4)
            rgb, alpha = np.split(img_rgba, [3], axis=2)
            img = rgb.astype('uint8')
            img = mmcv.rgb2bgr(img)
            mmcv.imwrite(img, out_file)


